"""Verify the dense-to-gather pass at both alignment outputs and the render gate."""
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from hybrid.alignment import rewrite_gather_alignment
from segmentation.gate import duration_gate

DURATIONS = "/encoder/Gather_output_0"
ASR = "/encoder/text_encoder/Transpose_2_output_0"
PROSODY = "/encoder/Transpose_output_0"
MAT = "/encoder/Cast_4_output_0"
OUTPUTS = ["/encoder/MatMul_output_0", "/encoder/MatMul_1_output_0"]


def fixture(waveform=False):
    """The exported interval-mask graph, with durations and encoder tensors as inputs."""
    def val(name, dims, dtype=T.FLOAT):
        return h.make_tensor_value_info(name, dtype, dims)

    def node(op, inputs, output, **attrs):
        return h.make_node(op, inputs, [output], name=output, **attrs)

    def encoder(op, inputs, output=None, **attrs):
        return node(op, inputs, "/encoder/" + (output or op) + "_output_0", **attrs)

    weights = [
        nh.from_array(np.array(value, dtype), name)
        for name, value, dtype in [
            ("zero", 0, np.int64), ("one", 1, np.int64), ("last", -1, np.int64),
            ("vzero", [0], np.int64), ("vlast", [-1], np.int64),
            ("axis1", [1], np.int64), ("start", [0.0], np.float32),
        ]
    ]
    inputs = [val(DURATIONS, ["L"], T.INT64), val(PROSODY, [1, 640, "L"]),
              val(ASR, [1, 512, "L"])]
    nodes = [
        encoder("CumSum", [DURATIONS, "zero"]),
        encoder("Gather", ["/encoder/CumSum_output_0", "last"], "Cast_1", axis=0),
        encoder("Range", ["zero", "/encoder/Cast_1_output_0", "one"]),
        encoder("Unsqueeze", ["/encoder/Range_output_0", "vzero"]),
        encoder("Cast", ["/encoder/Unsqueeze_output_0"], "Cast_3", to=T.FLOAT),
        encoder("Slice", ["/encoder/CumSum_output_0", "vzero", "vlast", "vzero", "axis1"], "Slice_1"),
        encoder("Cast", ["/encoder/Slice_1_output_0"], "Cast_2", to=T.FLOAT),
        encoder("Concat", ["start", "/encoder/Cast_2_output_0"], axis=0),
        encoder("Unsqueeze", ["/encoder/Concat_output_0", "axis1"], "Unsqueeze_1"),
        encoder("GreaterOrEqual", ["/encoder/Cast_3_output_0", "/encoder/Unsqueeze_1_output_0"]),
        encoder("Unsqueeze", ["/encoder/CumSum_output_0", "axis1"], "Unsqueeze_2"),
        encoder("Less", ["/encoder/Unsqueeze_output_0", "/encoder/Unsqueeze_2_output_0"]),
        encoder("And", ["/encoder/GreaterOrEqual_output_0", "/encoder/Less_output_0"]),
        encoder("Cast", ["/encoder/And_output_0"], "Cast_4", to=T.FLOAT),
        encoder("MatMul", [PROSODY, MAT]),
        encoder("MatMul", [ASR, MAT], "MatMul_1"),
    ]
    outputs = [val(OUTPUTS[0], [1, 640, "d"]), val(OUTPUTS[1], [1, 512, "d"])]
    if waveform:
        nodes.extend([
            node("ReduceSum", [OUTPUTS[0], "axis1"], "prosody_wave", keepdims=0),
            node("ReduceSum", [OUTPUTS[1], "axis1"], "asr_wave", keepdims=0),
            node("Add", ["prosody_wave", "asr_wave"], "waveform"),
        ])
        outputs = [val("waveform", [1, "d"])]
    graph = h.make_graph(nodes, "alignment", inputs, outputs, weights)
    return h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 20)])


def session(model):
    onnx.checker.check_model(model, full_check=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])


def features(durations):
    values = np.arange(1, len(durations) + 1, dtype=np.float32)
    return {
        DURATIONS: np.asarray(durations, dtype=np.int64),
        PROSODY: np.arange(640, dtype=np.float32)[None, :, None] + values,
        ASR: np.arange(512, dtype=np.float32)[None, :, None] - 2 * values,
    }


class AlignmentTests(unittest.TestCase):
    def test_both_expansions_repeat_each_token_only_over_its_interval(self):
        baseline = session(fixture())
        candidate = rewrite_gather_alignment(fixture())
        updated = session(candidate)
        candidate_ops = [n.op_type for n in candidate.graph.node]
        self.assertNotIn("MatMul", candidate_ops)
        self.assertNotIn("GreaterOrEqual", candidate_ops)
        for durations, token_ids in [
            ([2, 1, 3], [0, 0, 1, 2, 2, 2]),
            ([0, 2, 0, 0, 1, 0], [1, 1, 4]),
            ([0, 0], []),
        ]:
            with self.subTest(durations=durations):
                feed = features(durations)
                before, after = baseline.run(None, feed), updated.run(None, feed)
                for old, new, source in zip(before, after, [PROSODY, ASR]):
                    expected = feed[source][..., token_ids]
                    np.testing.assert_array_equal(old, expected)
                    np.testing.assert_array_equal(new, expected)

    def test_preserves_existing_duration_gate_and_rejects_over_limit_parent(self):
        baseline = session(duration_gate(fixture(waveform=True)))
        candidate = rewrite_gather_alignment(fixture(waveform=True))
        updated = session(duration_gate(candidate))
        self.assertEqual([o.name for o in updated.get_outputs()], ["waveform", "token_durations"])
        for durations, output_frames in [([65, 135], 200), ([65, 136], 0), ([0, 199], 0)]:
            with self.subTest(durations=durations):
                feed = features(durations)
                expected_wave, expected_dur = baseline.run(None, feed)
                actual_wave, actual_dur = updated.run(None, feed)
                self.assertEqual(actual_wave.shape, (1, output_frames))
                np.testing.assert_array_equal(actual_wave, expected_wave)
                np.testing.assert_array_equal(actual_dur, expected_dur)
                np.testing.assert_array_equal(actual_dur, durations)

    def test_unbounded_path_preserves_expansion_beyond_the_largest_bucket(self):
        baseline = session(fixture())
        updated = session(rewrite_gather_alignment(fixture()))
        feed = features([1, 200, 1])
        for expected, actual in zip(baseline.run(None, feed), updated.run(None, feed)):
            self.assertEqual(actual.shape[-1], 202)
            np.testing.assert_array_equal(actual, expected)

    def test_rejects_a_side_branch_capturing_the_dense_mask(self):
        model = fixture()
        # ONNX If branches may capture their input without listing it on the If node.
        def capture(name):
            return h.make_graph([h.make_node("Identity", [MAT], [name])], name, [],
                                [h.make_tensor_value_info(name, T.FLOAT, ["L", "d"])])
        model.graph.initializer.append(nh.from_array(np.asarray(True), "choose"))
        model.graph.node.append(h.make_node("If", ["choose"], ["public_mask"],
                                            then_branch=capture("yes"), else_branch=capture("no")))
        model.graph.output.append(h.make_tensor_value_info("public_mask", T.FLOAT, ["L", "d"]))
        onnx.checker.check_model(model, full_check=True)
        snapshot = model.SerializeToString()
        with self.assertRaises(ValueError):
            rewrite_gather_alignment(model)
        self.assertEqual(model.SerializeToString(), snapshot)

    def test_rejects_drift_in_the_dense_interval_direction(self):
        model = fixture()
        cast = next(n for n in model.graph.node if n.output[0] == "/encoder/Less_output_0")
        cast.op_type = "Greater"
        snapshot = model.SerializeToString()
        with self.assertRaises(ValueError):
            rewrite_gather_alignment(model)
        self.assertEqual(model.SerializeToString(), snapshot)

    def test_rejects_drift_in_the_feature_layout(self):
        model = fixture()
        asr = next(v for v in model.graph.input if v.name == ASR)
        # MatMul admits [C,L], but Gather must not silently choose its channel axis.
        del asr.type.tensor_type.shape.dim[0]
        snapshot = model.SerializeToString()
        with self.assertRaises(ValueError):
            rewrite_gather_alignment(model)
        self.assertEqual(model.SerializeToString(), snapshot)

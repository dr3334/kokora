"""Change only the physical precision of the existing D65 PCM release pair."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import onnx
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABIS = [[1, 512, 130], [1, 22, 7801], [1, 128], [1, 9103], [1, 1, 7800, 5]]


def tflite():
    src = ROOT / 'waveopt/release65/wave.tflite'
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(src.read_bytes()))
    assert len(model.subgraphs) == 1
    sub = model.subgraphs[0]
    inputs = [int(i) for i in sub.inputs]
    output, = [int(i) for i in sub.outputs]
    assert [list(sub.tensors[i].shape) for i in inputs + [output]] == ABIS
    assert all(t.type == s.TensorType.FLOAT32 for t in (sub.tensors[i] for i in inputs + [output]))

    code = s.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = s.BuiltinOperator.CAST
    code_index = len(model.operatorCodes)
    model.operatorCodes.append(code)

    def cast(tensor_index, from_io):
        original = sub.tensors[tensor_index]
        half = deepcopy(original)
        half.name = original.name + b'/physical_fp16'
        half.type = s.TensorType.FLOAT16
        fp16 = len(sub.tensors)
        sub.tensors.append(half)
        op = s.OperatorT()
        op.opcodeIndex = code_index
        src, dest = (fp16, tensor_index) if from_io else (tensor_index, fp16)
        op_types = (sub.tensors[src].type, sub.tensors[dest].type)
        options = s.CastOptionsT()
        options.inDataType, options.outDataType = op_types
        op.builtinOptionsType = s.BuiltinOptions.CastOptions
        op.builtinOptions = options
        op.inputs, op.outputs = np.asarray([src], dtype=np.int32), np.asarray([dest], dtype=np.int32)
        return fp16, op

    half_inputs, ingress = zip(*(cast(i, True) for i in inputs))
    half_output, egress = cast(output, False)
    core = len(sub.operators)
    sub.inputs = np.asarray(half_inputs, dtype=np.int32)
    sub.outputs = np.asarray([half_output], dtype=np.int32)
    sub.operators = [*ingress, *sub.operators, egress]
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b'TFL3')
    path = HERE / 'wave-fp16io.tflite'
    path.write_bytes(builder.Output())
    reread = s.Model.GetRootAsModel(path.read_bytes()).Subgraphs(0)
    ports = [reread.Tensors(i) for i in [*reread.InputsAsNumpy(), *reread.OutputsAsNumpy()]]
    assert [list(t.ShapeAsNumpy()) for t in ports] == ABIS
    assert all(t.Type() == s.TensorType.FLOAT16 for t in ports)
    assert reread.OperatorsLength() == core + 5
    print(json.dumps({'file': str(path), 'original_ops': core, 'added_casts': 5,
                      'inputs_bytes': [2 * int(np.prod(s)) for s in ABIS[:4]],
                      'output_bytes': 2 * int(np.prod(ABIS[4]))}))


def graph_candidate(mode):
    source = {'smart': 'hybrid/build/smart.onnx', 'bucket': 'waveopt/b65/bucket.onnx'}[mode]
    model = onnx.load(ROOT / source)
    count = 0

    def visit(graph):
        nonlocal count
        for i, node in enumerate(graph.node):
            if (node.domain == 'org.kokora.neuron' and node.op_type == 'NeuronRun4'
                    and any(a.name == 'archive' and a.s == b'generator_65.dla' for a in node.attribute)):
                assert list(node.output) == ['kokora_bucket_65/raw_output']
                shape = [list(next(a.ints for a in node.attribute if a.name == name))
                         for name in ('in_shape_0', 'in_shape_1', 'in_shape_2', 'in_shape_3', 'out_shape')]
                assert shape == ABIS
                cast_ins = []
                for port, name in enumerate(node.input):
                    converted = f'kokora_bucket_65/p5_fp16_in_{port}'
                    cast_ins.append(onnx.helper.make_node('Cast', [name], [converted], name=converted,
                                                         to=onnx.TensorProto.FLOAT16))
                for current in graph.node:
                    if current.op_type == 'Slice' and list(current.output) == ['kokora_bucket_65/sliced']:
                        original_slice = current
                        break
                else:
                    raise ValueError('D65 PCM crop missing')
                result, = list(original_slice.output)
                half_result = 'kokora_bucket_65/p5_fp16_slice'
                original_slice.output[0] = half_result
                cast_out = onnx.helper.make_node('Cast', [half_result], [result], name='kokora_bucket_65/p5_fp32_pcm',
                                                 to=onnx.TensorProto.FLOAT)
                node.op_type = 'NeuronRun4Fp16'
                node.input[:] = [op.output[0] for op in cast_ins]
                graph.node.extend([cast_out])
                for offset, cast in enumerate(cast_ins):
                    graph.node.insert(i + offset, cast)
                count += 1
                break
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    visit(attr.g)

    visit(model.graph)
    assert count == 1
    onnx.checker.check_model(model)
    path = HERE / f'{mode}-fp16io.onnx'
    onnx.save(model, path)
    print(json.dumps({'file': str(path), 'changed_bucket': 65, 'archive': 'generator_65.dla'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['tflite', 'smart', 'bucket'])
    args = p.parse_args()
    tflite() if args.mode == 'tflite' else graph_candidate(args.mode)

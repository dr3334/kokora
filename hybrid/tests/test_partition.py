import unittest
from onnx import TensorProto as T, helper as h, checker
from hybrid.partition import replace_region

class PartitionTests(unittest.TestCase):
    def test_preserves_live_side_branch_and_removes_private_weights(self):
        val = lambda name: h.make_tensor_value_info(name,T.FLOAT,[1])
        def node(op, args, out): return h.make_node(op,args,[out],name=out)
        graph = h.make_graph([node('Neg',['x'],'a'),node('Add',['a','w'],'b'),
                              node('Mul',['b','b'],'y'),node('Add',['y','a'],'out')],
                             'branch',[val('x')],[val('out')],[h.make_tensor('w',T.FLOAT,[1],[3.])])
        model = h.make_model(graph)
        replace_region(model, ['a'], 'y', [1], 'probe.dla', [[1]])
        checker.check_model(model)
        self.assertEqual([n.op_type for n in model.graph.node], ['Neg','NeuronRun','Add'])
        self.assertFalse(model.graph.initializer)
        self.assertEqual(list(model.graph.node[-1].input),['y','a'])

if __name__ == '__main__': unittest.main()

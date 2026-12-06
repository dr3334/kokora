"""Copy a known smart graph; only valid inputs normally routed to D65 use decode.3 + PCM."""
import argparse
from collections import Counter
from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T
from build_decoder import ROOT,LOW,ACOUSTIC,STFT,PREFIX,D,C

HERE=Path(__file__).parent
ARCHIVE='generator_65_decode3.dla'

def sub(node,att):
    return next(a.g for a in node.attribute if a.name==att)

def attr(node,name):
    return next(a for a in node.attribute if a.name==name)

def assemble(model,minimum=33):
    assert 1<=minimum<=D
    graph=model.graph
    gate=next(n for n in graph.node if n.name=='render_or_split')
    render=sub(gate,'then_branch')
    choice=next(n for n in render.node if n.name=='choose_late_backend')
    stock32=sub(choice,'then_branch').node[0]
    stock65=sub(stock32,'else_branch').node[0]
    assert stock32.name=='kokora_bucket_32/chosen' and stock65.name=='kokora_bucket_65/chosen'

    candidate=onnx.GraphProto()
    candidate.CopyFrom(sub(stock65,'then_branch'))
    candidate.name='decode3_d65_pcm'
    ops={n.name.rsplit('/',1)[-1]:n for n in candidate.node}
    port='kokora_bucket_65/'
    old_pad=ops['a_full']
    assert old_pad.op_type=='Pad' and old_pad.input[0]==ACOUSTIC
    old_pad.input[0]=LOW
    raw=ops['raw_output']
    assert raw.op_type=='NeuronRun4' and list(attr(raw,'in_shape_0').ints)==[1,512,2*D]
    attr(raw,'archive').s=ARCHIVE.encode()
    attr(raw,'in_shape_0').ints[:]=[1,C,D]

    tag='decode3_trial/'
    def value(label,v):
        name=tag+label
        graph.initializer.append(h.make_tensor(name,T.INT64,[],[v]))
        return name
    newmax=value('max_d',D)
    newmin=value('min_d',minimum)
    assert list(ops['a_extra'].input)==['kokora_late/cap65_bucket_max0',port+'a']
    ops['a_extra'].input[0]=newmax
    ops['a_extra'].input[1]=port+'d'
    # Do not export names used by the old branch into its enclosing scope.
    def rename(x):
        return tag+x[len(port):] if x.startswith(port) else x
    for n in candidate.node:
        n.name=rename(n.name)
        n.input[:]=map(rename,n.input)
        n.output[:]=map(rename,n.output)
    for v in [*candidate.output,*candidate.value_info]:
        v.name=rename(v.name)
    port=tag

    candidate_ops={
        n.name for n in render.node
        if n.name.startswith(PREFIX)
    }
    assert len(candidate_ops)==37
    move=candidate_ops | {n.name for n in render.node if n.name.startswith('kokora_bucket_')} | {choice.name}
    before,else_nodes=[],[]
    else_out=tag+'stock_pcm'
    for n in render.node:
        if n.name in move:
            if n.name==choice.name:
                assert n.output[0]==render.output[0].name
                n.output[0]=else_out
            else_nodes.append(n)
        else:
            before.append(n)
    local_values={x for n in else_nodes for x in n.output}
    assert not any(x in local_values for n in before for x in n.input)
    assert LOW not in local_values and STFT not in local_values and ACOUSTIC in local_values
    old_vi=list(render.value_info)
    fallback=h.make_graph(else_nodes,'decode3_stock_routes',[],[h.make_tensor_value_info(else_out,T.FLOAT,[1,None])],
                         value_info=[v for v in old_vi if v.name in local_values])
    axis='kokora_late/cap65_bucket_axis'
    k='kokora_late/cap65_bucket_factor'
    one='kokora_late/cap65_bucket_one'
    def op(op_type,inps,out):
        return h.make_node(op_type,inps,[out],name=out)
    shape_low=tag+'acoustic_shape'
    shape_stft=tag+'stft_shape'
    guard=[
        op('Shape',[LOW],shape_low),
        op('Gather',[shape_low,axis],port+'d'),
        op('Shape',[STFT],shape_stft),
        op('Gather',[shape_stft,axis],port+'b'),
        op('Mul',[port+'d',k],tag+'scaled'),
        op('Add',[tag+'scaled',one],port+'big'),
        op('Equal',[port+'big',port+'b'],tag+'aligned'),
        op('GreaterOrEqual',[port+'d',newmin],tag+'minimum'),
        op('LessOrEqual',[port+'d',newmax],tag+'maximum'),
        op('And',[tag+'minimum',tag+'maximum'],tag+'range'),
        op('And',[tag+'range',tag+'aligned'],tag+'use'),
        h.make_node('If',[tag+'use'],[render.output[0].name],name=tag+'choose',then_branch=candidate,else_branch=fallback),
    ]
    del render.node[:]
    render.node.extend(before+guard)
    del render.value_info[:]
    render.value_info.extend(v for v in old_vi if v.name not in local_values)
    onnx.checker.check_model(model)

    def walk(g):
        for n in g.node:
            yield n
            if n.op_type=='If':
                for a in n.attribute:
                    yield from walk(a.g)
    routing=Counter(attr(n,'archive').s.decode() for n in walk(model.graph) if n.domain=='org.kokora.neuron')
    assert routing=={'generator_32.dla':1,'generator_65.dla':1,'generator_128.dla':1,'generator_200.dla':1,ARCHIVE:1}
    print('D65 deployment routes:',dict(routing))
    return model

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=ROOT/'hybrid/build/smart.onnx')
    cli.add_argument('--dest',type=Path,default=HERE/'smart.onnx')
    cli.add_argument('--minimum',type=int,default=33)
    args=cli.parse_args()
    onnx.save(assemble(onnx.load(args.source),args.minimum),args.dest)


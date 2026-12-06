"""Adapt the three variable-size Kokoro edges to one masked NeuroPilot generator call."""
import numpy as np
from onnx import TensorProto as T, helper as h

def bucket_branch(inputs, add_const, minimum=1, capacity=65, archive="bucket.dla", half=False, pcm=False, packed=False):
    x0,x1,style=inputs
    p=f'kokora_bucket_{capacity}/'
    def const(n,a): return add_const(f'cap{capacity}_'+n,a)
    def n(op,ins,out,**attrs): return h.make_node(op,ins,[p+out],name=p+out,**attrs)
    def i64(name,value): return const("bucket_"+name,np.array(value,dtype=np.int64))
    axis2=i64("axis",2);two=i64("two",2); one=i64("one",1)
    max0=i64('max0',2*capacity); max1=i64('max1',120*capacity+1); t20=i64('twenty',20)
    outer=[]
    for name,src in [('a',x0),('b',x1)]:
        outer += [n('Shape',[src],name+'shape'),n('Gather',[p+name+'shape',axis2],name,axis=0)]
    outer += [n('Div',[p+'a',two],'d'),n('Mul',[p+'d',two],'even_a'),n('Equal',[p+'even_a',p+'a'],'even'),
              n('GreaterOrEqual',[p+'d',i64('min_d',minimum)],'ge'),
              n('LessOrEqual',[p+'a',max0],'le'),n('And',[p+'ge',p+'le'],'range'),
              n('Mul',[p+'d',i64('factor',120)],'times120'),n('Add',[p+'times120',one],'big'),
              n('Equal',[p+'big',p+'b'],'aligned'),n('And',[p+'aligned',p+'even'],'valid'),
              n('And',[p+'valid',p+'range'],'use')]
    # The graph's rank and channel counts are invariant; only time changes.
    axes0=i64('axes0',[0])
    inner=[]
    big=120*capacity+1;meta=2+20*capacity+big
    output_shape=[1,1,big-1,5] if pcm else [1,22,big]
    if packed:
        inner.append(n('NeuronRunBucketFp16' if half else 'NeuronRunBucket',inputs,'raw_output',
                       domain='org.kokora.neuron',archive=archive,capacity=capacity,out_shape=output_shape))
    else:
        zeros=i64('pads_prefix',[0]*5)
        for src,name,limit,valid in [(x0,'a',max0,p+'a'),(x1,'b',max1,p+'b')]:
            inner += [n('Sub',[limit,valid],name+'_extra'),n('Unsqueeze',[p+name+'_extra',axes0],name+'_right'),
                      n('Concat',[zeros,p+name+'_right'],name+'_pads',axis=0),
                      n('Pad',[src,p+name+'_pads'],name+'_full',mode='constant')]
        inner.append(n('Mul',[p+'d',t20],'small'))
        for name,valid,cap in [('small',p+'small',20*capacity),('big',p+'big',120*capacity+1)]:
            inner += [n('Less',[i64(name+'_range',np.arange(cap)),valid],name+'_bool'),
                      n('Cast',[p+name+'_bool'],name+'_mask',to=T.FLOAT),
                      n('Cast',[valid],name+'_f',to=T.FLOAT),
                      n('Div',[const('bucket_'+name+'_cap',np.array(float(cap),np.float32)),p+name+'_f'],name+'_scale'),
                      n('Unsqueeze',[p+name+'_scale',axes0],name+'_one')]
        inner += [n('Concat',[p+'small_one',p+'big_one',p+'small_mask',p+'big_mask'],'meta1d',axis=0),
                  n('Unsqueeze',[p+'meta1d',axes0],'info'),
                  ]
        ports=[p+'a_full',p+'b_full',style,p+'info']
        if half:
            converted=[]
            for i,src in enumerate(ports):
                dest=f"fp16_in_{i}"
                inner.append(n('Cast',[src],dest,to=T.FLOAT16))
                converted.append(p+dest)
            ports=converted
        inner.append(n('NeuronRun4Fp16' if half else 'NeuronRun4',ports,'raw_output',
                       domain='org.kokora.neuron',archive=archive,in_shape_0=[1,512,2*capacity],
                       in_shape_1=[1,22,big],in_shape_2=[1,128],in_shape_3=[1,meta],out_shape=output_shape))
    result=p+'raw_output'
    if pcm:
        inner += [n('Reshape',[result,i64('flat_pcm',[1,600*capacity])],'pcm'),
                  n('Mul',[p+'d',i64('samples_per_d',600)],'samples'),
                  n('Unsqueeze',[p+'samples',axes0],'ends'),
                  n('Slice',[p+'pcm',i64('start',[0]),p+'ends',i64('axis_vec',[1])],'sliced')]
    else:
        inner += [
                  n('Unsqueeze',[p+'b',axes0],'ends'),
                  n('Slice',[result,i64('start',[0]),p+'ends',i64('axis_vec',[2])],'sliced')]
    result=p+'sliced'
    if half:
        inner.append(n('Cast',[result],'result',to=T.FLOAT));result=p+'result'
    branch=h.make_graph(inner,'bucket_hw',[],[h.make_tensor_value_info(result,T.FLOAT,([1,None] if pcm else [1,22,None]))])
    return outer,p+'use',branch

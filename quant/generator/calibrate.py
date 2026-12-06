from pathlib import Path
import numpy as np
from ai_edge_litert._pywrap_tensorflow_lite_calibration_wrapper import CalibrationWrapper as W
import sys,time,json
here=Path(__file__).resolve().parent
source=here.parents[1]/"vocoder/bucket-fold/late.tflite"
prefix=""
if "--reciprocal" in sys.argv: source=here/"reciprocal.tflite";prefix="reciprocal-"
shapes=[[1,512,130],[1,22,7801],[1,128],[1,9103]]
model_bytes=source.read_bytes()  # native calibrator borrows its buffer through FeedTensor
cal=W(model_bytes,[],[]);cal.Prepare()
for d in sorted((here/"corpus").glob("train*")):
    t=time.monotonic()
    cal.FeedTensor([np.fromfile(d/f"in{i}.f32",np.float32).reshape(s) for i,s in enumerate(shapes)])
    print(d.name,"calibration seconds",round(time.monotonic()-t,2),flush=True)
(here/(prefix+"calibrated.tflite")).write_bytes(cal.Calibrate())
i8=np.dtype(np.int8).num;i32=np.dtype(np.int32).num;f32=np.dtype(np.float32).num
for name,io,allow in (("strict",i8,False),("auto",f32,True)):
    try:
        out=cal.QuantizeModel(io,io,allow,i8,i32,False,False)
        (here/(prefix+name+".tflite")).write_bytes(out)
        print(name,len(out),flush=True)
    except Exception as exc:
        print(name,type(exc).__name__,str(exc),flush=True)



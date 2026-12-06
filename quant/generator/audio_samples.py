"""Package aligned 24kHz mono samples from the Android end-to-end runs."""
import json,wave
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent;dest=h/"audio";dest.mkdir(exist_ok=True)
stats={}
for case in ("test0","test1","test2","test3"):
    for name in ("cpu","base","fc_noise","r2","strict"):
        src=h/"phone"/name/(case+".f32") if name!="strict" else h/"phone/strict_whole"/("strict_"+case+".f32")
        y=np.fromfile(src,"<f4");pcm=np.rint(np.clip(y,-1,1)*32767).astype("<i2")
        fname=f"{case}-{name}.wav"
        with wave.open(str(dest/fname),"wb") as w:w.setparams((1,2,24000,0,"NONE",""));w.writeframes(pcm.tobytes())
        stats[fname]={"samples":len(y),"peak_before_pcm":float(np.abs(y).max()),"clipped_samples":int(np.sum(np.abs(y)>1))}
(dest/"pcm.json").write_text(json.dumps(stats,indent=2))

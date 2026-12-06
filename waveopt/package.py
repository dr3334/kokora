"""Create a candidate Android graph. Uncovered durations keep the original CPU tail."""
from pathlib import Path
import sys,argparse
import onnx
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hybrid'))
from guard_vocoder import guard
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path)
    p.add_argument("--caps",type=int,nargs="+",default=[65]);args=p.parse_args()
    m=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    m=guard(m,ROOT/"vocoder/bucket-fold",False,1,args.caps,True,[200],args.caps)
    onnx.checker.check_model(m);onnx.save(m,args.output)

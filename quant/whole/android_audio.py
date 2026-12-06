"""Transcribe the waveforms pulled from the standalone Android CPU experiment."""
import json,wave,subprocess
import numpy as np
from data import HERE,CASES
from summarize import edits,words


def main():
    d=HERE/'android';report={}
    for model in ['fp32','official_q8','gen_linear']:
        y=np.fromfile(d/(model+'.f32'),'<f4')
        path=d/(model+'.wav')
        with wave.open(str(path),'wb') as f:
            f.setparams((1,2,24000,0,'NONE','not compressed'))
            f.writeframes(np.rint(np.clip(y,-1,1)*32767).astype('<i2').tobytes())
        wav=subprocess.check_output(['wsl','-d','Ubuntu-22.04','--exec','wslpath','-u',path.as_posix()],text=True).strip()
        p=subprocess.run(['wsl','-d','Ubuntu-22.04','--','/mnt/d/sensevoice/run-sensevoice.sh',wav],
                         check=True,capture_output=True,encoding='utf-8',errors='replace')
        text=p.stdout.strip()
        report[model]=dict(text=text, word_edits=edits(words(CASES['test_hello'][0]),words(text)))
    (d/'asr.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':main()

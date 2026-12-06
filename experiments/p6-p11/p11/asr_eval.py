"""Check whether seam changes drop or duplicate words; not a perceptual score."""
from argparse import ArgumentParser
from pathlib import Path, PurePosixPath
import json
import re
import subprocess

def words(text):
    return re.findall(r"[a-z]+",text.lower())

def edits(expected, got):
    row=list(range(len(got)+1))
    for i,x in enumerate(expected,1):
        nxt=[i]
        for j,y in enumerate(got,1):
            nxt.append(min(row[j]+1,nxt[j-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def as_wsl(p):
    assert p.drive.endswith(":"), p
    return str(PurePosixPath("/mnt",p.drive[0].lower(),*p.parts[1:]))

def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("evidence",type=Path)
    a=a.parse_args()
    h=a.evidence.resolve()
    expected=words(json.loads((h/"fixture.json").read_text(encoding="utf-8"))["text"])
    results={}
    for mode in ("batch","stream","short"):
        args=["wsl","-d","Ubuntu-22.04","--","bash","/mnt/d/sensevoice/run-sensevoice.sh",as_wsl(h/f"{mode}.wav")]
        run=subprocess.run(args,capture_output=True,check=False,timeout=45)
        (h/f"{mode}.asr.log").write_bytes(run.stderr)
        (h/f"{mode}.asr.txt").write_bytes(run.stdout)
        if run.returncode: raise RuntimeError(f"SenseVoice failed for {mode}")
        got=words(run.stdout.decode("utf-8"))
        n=edits(expected,got)
        results[mode]={"command":args,"expected":expected,"decoded":got,
                       "word_edits":n,"word_error_rate":n/len(expected)}
    (h/"asr.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print({k:(v["word_edits"],len(v["expected"])) for k,v in results.items()})

if __name__=="__main__":
    main()

"""Keep one Mandarin frontend and one Titan model alive for multiple different requests."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
import json
from pathlib import Path
import re
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from speak import delivered_samples, mandarin, tokens, write_wav
from stage import stage_path, titan, adb
from selection import STANDARD


def clauses(ids,marks):
    """Same punctuation boundaries and internal spaces as smart::render_text."""
    lo=0
    for end,mark in enumerate(marks,1):
        if mark<3 and end!=len(ids):
            continue
        a,b=lo,end
        while lo and a<b and ids[a]==16:
            a+=1
        while end<len(ids) and a<b and ids[b-1]==16:
            b-=1
        if a==b:
            a,b=lo,end
        yield ids[a:b],marks[a:b]
        lo=end


def read_line(process):
    raw=process.stdout.readline()
    if not raw:
        raise RuntimeError("Titan stopped before the end of the request; no WAV saved")
    return raw.rstrip(b"\r\n")


class Session:
    def __init__(self,process,phonemize,voices=STANDARD,limit=200,quick_start=False):
        self.process=process
        self.phonemize=phonemize
        self.voices=voices
        self.limit=limit
        self.quick_start=quick_start
        self.ready_ms=json.loads(read_line(process))["ready_ms"]
        self.index=0

    def say(self,text,voice,*,sink=None,steady=False):
        if voice not in self.voices:
            raise ValueError(f"Voice {voice} is not installed in this stage")
        with redirect_stdout(sys.stderr):
            ids,marks=tokens(text,self.phonemize)
        if not steady:
            return self._send(ids,marks,voice,sink)
        if self.limit!=240 or self.quick_start:
            raise ValueError("Steady reading needs narration plans and untrimmed clause boundaries")
        audio=bytearray()
        rows=[]
        for chunk,cuts in clauses(ids,marks):
            if rows:
                # Request the next clause with two seconds of programme left.
                # The host clock schedules playback, never measures inference.
                wait=start+len(audio)/48000-2-time.monotonic()
                if wait>0:
                    time.sleep(wait)
            row,data=self._send(chunk,cuts,voice,sink)
            if not rows:
                start=time.monotonic()
            rows.append(row)
            audio.extend(data)
        return dict(first_ms=rows[0]["first_ms"],samples=len(audio)//2,clauses=rows),audio

    def _send(self,ids,marks,voice,sink):
        payload=" ".join(map(str,ids*8+marks))
        self.process.stdin.write(f"{voice} 1 {payload}\n".encode("ascii"))
        self.process.stdin.flush()
        pcm=bytearray()
        while True:
            line=read_line(self.process)
            if not line.startswith(b":"):
                row=json.loads(line)
                break
            chunk=bytes.fromhex(line[1:].decode("ascii"))
            if sink is not None:
                sink(chunk)
            pcm.extend(chunk)
        end=samples=0
        for p in row["parts"]:
            if p["begin"]!=end or p["end"]<=end or not 1<=p["frames"]<=self.limit:
                raise ValueError("Invalid segment coverage")
            end=p["end"]
            samples+=600*p["frames"]
        if (row["i"]!=self.index or end!=len(ids) or row["samples"]!=samples
                or len(pcm)!=2*delivered_samples(row,self.quick_start)):
            raise ValueError("Incomplete or out-of-order response")
        self.index+=1
        return row,pcm


@contextmanager
def connect(stage=None,*,readings=None,first_clause=False,narrate=False,quick_start=False):
    if first_clause and narrate:
        raise ValueError("Choose one opening policy")
    dest=stage_path(stage or (HERE/"build/stage.txt").read_text().strip())
    titan()
    entries=adb("shell",f"cd {dest} && ls -1 voices && if test -r turbo/narrate.onnx; then echo narrate; fi").splitlines()
    available={f[:-4] for f in entries if re.fullmatch(r"z[fm]_[0-9]{3}\.bin",f)}
    if not available or (narrate and "narrate" not in entries):
        raise ValueError("No speaker banks or missing narration prefix in this stage")
    command=(f"cd {dest}/turbo && LD_LIBRARY_PATH=.. KOKORO_FIRST_CLAUSE={int(first_clause)} "
             f"KOKORO_NARRATE={int(narrate)} KOKORO_QUICK_START={int(quick_start)} "
             "taskset f0 ../stream talk ../voices - 1")
    with subprocess.Popen(["adb","shell","-T",command],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as process:
        # Load the Chinese segmentation dictionary while the device opens its
        # sessions, not lazily when the listener enters the first sentence.
        with redirect_stdout(sys.stderr):
            import jieba
            phonemize=mandarin(readings)
            jieba.initialize()
        yield Session(process,phonemize,available,240 if narrate else 200,quick_start)
    if process.returncode:
        raise RuntimeError(f"adb shell exited {process.returncode}")


def relay(chunk):
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path,help="New folder for one WAV per nonempty input line")
    p.add_argument("--voice",default="zf_001",help="ID of a voice installed with this stage")
    p.add_argument("--file",type=Path,help="UTF-8 file instead of stdin. Each line: text or voice<TAB>text")
    p.add_argument("--readings",type=Path,help="Optional phrase dictionary for this process")
    phrasing=p.add_mutually_exclusive_group()
    phrasing.add_argument("--first-clause",action="store_true")
    phrasing.add_argument("--narrate",action="store_true",help="Use punctuation-first six-second plans")
    phrasing.add_argument("--steady",action="store_true",help="Schedule narration clauses near playback rate")
    p.add_argument("--pcm-stdout",action="store_true",help="Also stream raw 24 kHz mono PCM16 to a pipe")
    p.add_argument("--quick-start",action="store_true",help="Skip near-silence before the first sound in each reply")
    p.add_argument("--stage")
    a=p.parse_args()
    if a.steady and a.quick_start:
        p.error("Steady reading keeps the full start of each clause")
    if a.pcm_stdout and sys.stdout.isatty():
        p.error("Use binary redirection or a pipe for PCM output")
    a.out.mkdir(parents=True,exist_ok=False)
    source=a.file.open(encoding="utf-8-sig") if a.file else nullcontext(sys.stdin)
    with source as lines, connect(a.stage,readings=a.readings,first_clause=a.first_clause,
                                  narrate=a.narrate or a.steady,quick_start=a.quick_start) as session:
        print(f"Titan 原生就绪 {session.ready_ms:.1f} ms。输入中文，每行一句；输入 /quit 结束。",file=sys.stderr)
        number=0
        for line in lines:
            text=line.strip()
            if not text:
                continue
            if text=="/quit":
                break
            voice=a.voice
            if "\t" in text:
                voice,text=text.split("\t",1)
            row,data=session.say(text,voice,sink=relay if a.pcm_stdout else None,steady=a.steady)
            number+=1
            output=a.out/f"{number:03d}-{voice}.wav"
            write_wav(output,data)
            if a.steady:
                print(f"{output}: {len(data)/48000:.3f}s, {len(row['clauses'])} clauses, "
                      "playback paced",file=sys.stderr,flush=True)
                continue
            lead=f"skipped {row['skipped_samples']/24:.0f} ms, raw " if a.quick_start else ""
            print(f"{output}: {len(data)/48000:.3f}s, native first PCM {row['first_ms']:.1f} ms, {lead}"
                  f"RTF {24*row['last_ms']/row['samples']:.4f}",file=sys.stderr,flush=True)


if __name__=="__main__":
    main()

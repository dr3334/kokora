"""Mandarin text -> Titan 1 v1.1-zh NP7 -> 24 kHz WAV, untrimmed by default."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

import numpy as np

from stage import FAST, STATE, ZH, adb, profile, stage_path, titan
from turbo.selection import STANDARD, accepted, bank

sys.path.insert(0, str(ZH / "fixtures"))
from prepare import chinese_cut_marks, mandarin_g2p


def mandarin(readings=None):
    g2p = mandarin_g2p()
    if readings:
        from turbo.readings import PhraseReadings
        g2p.frontend=PhraseReadings(g2p.frontend,Path(readings))
    return lambda s: g2p(s)[0]


def tokens(text, phonemize):
    phones = phonemize(text)
    vocab = json.loads((ZH/"fixtures/vocab.json").read_text(encoding="utf-8"))
    if not phones or set(phones) - vocab.keys():
        raise ValueError(f"Empty or unsupported phonemes: {phones}")
    ids = np.asarray([vocab[c] for c in phones], dtype="<i8")
    if np.any(ids == 0):
        raise ValueError("Reserved BOS/EOS in content")
    return ids,np.asarray(chinese_cut_marks(phones), dtype="u1")


def make_input(text, voice, folder, *, phonemize=None):
    ids,marks=tokens(text,phonemize or mandarin())
    ids.tofile(folder/"input_ids.bin")
    marks.tofile(folder/"cuts.bin")
    np.array([1.], dtype="<f4").tofile(folder/"speed.bin")
    (folder/"voice.bin").write_bytes(bank(voice).read_bytes())


def delivered_samples(row,quick_start):
    skip=row.get("skipped_samples",0)
    if quick_start and "skipped_samples" not in row:
        raise ValueError("Quick start requires the updated Turbo runner")
    if (type(skip) is not int or skip%120 or skip<0 or skip>650*24 or (skip and not quick_start)
            or skip>row["parts"][0]["frames"]*200):
        raise ValueError("Invalid quiet prefix")
    return row["samples"]-skip


def receive_pcm(folder,job,relay=None,*,first_clause=False,narrate=False,quick_start=False):
    """Use exec-out: even adb shell -T expands LF bytes on Windows."""
    cmd=(f"cd {folder} && LD_LIBRARY_PATH=.. KOKORO_FIRST_CLAUSE={int(first_clause)} "
         f"KOKORO_NARRATE={int(narrate)} KOKORO_QUICK_START={int(quick_start)} "
         f"taskset f0 ../stream live {job} - 1 "
         f"2>{job}/report && echo done >>{job}/report")
    data=bytearray()
    with subprocess.Popen(["adb","exec-out",cmd],stdout=subprocess.PIPE) as run:
        while chunk:=run.stdout.read1(16384):
            if relay is not None:
                relay.write(chunk)
                relay.flush()
            data.extend(chunk)
    # exec-out is binary-safe but does not forward the remote exit code.
    report=adb("shell",f"cat {job}/report")
    lines=report.splitlines()
    if run.returncode or len(lines)<2 or lines[-1]!="done":
        raise RuntimeError(report[-1000:] or "No native completion record")
    row=json.loads(lines[-2])
    if not row["samples"] or len(data)!=2*delivered_samples(row,quick_start):
        raise ValueError("Unexpected PCM length")
    return row,data


def write_wav(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file, wave.open(file,"wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text")
    p.add_argument("output", type=Path)
    p.add_argument("--voice",default="zm_010",help="Mandarin voice ID. Extra screened voices require --turbo")
    p.add_argument("--stage", help="Override the deployment saved by stage.py")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--guarded", action="store_true", help="Use non-SMP D160/D200 even for fast voices")
    mode.add_argument("--turbo", action="store_true", help="Use the independent shared-weight decoder stage")
    p.add_argument("--pcm-stdout",action="store_true",
                   help="With --turbo, also stream raw 24 kHz mono s16le bytes to a pipe")
    p.add_argument("--listen-copy",type=Path,
                   help="Also save a separate WAV with shorter pauses at segment boundaries")
    p.add_argument("--quick-start",action="store_true",
                   help="With --turbo, skip verified near-silence at the start of the WAV and stream")
    phrasing=p.add_mutually_exclusive_group()
    phrasing.add_argument("--first-clause",action="store_true",
                   help="With --turbo, split off a short opening clause in long texts (changes phrasing)")
    phrasing.add_argument("--narrate",action="store_true",
                          help="Use punctuation-first phrasing on a six-second Turbo stage")
    p.add_argument("--readings",type=Path,help="Optional phrase readings JSON for this invocation")
    a = p.parse_args()
    if a.output.exists() or a.output.suffix.lower() != ".wav":
        p.error("Specify a new .wav output file")
    if a.listen_copy and (a.listen_copy.exists() or a.listen_copy.suffix.lower()!=".wav"
                          or a.listen_copy.resolve()==a.output.resolve()):
        p.error("--listen-copy requires a separate new .wav path")
    if a.pcm_stdout and (not a.turbo or sys.stdout.isatty()):
        p.error("--pcm-stdout requires --turbo and a binary pipe or redirection")
    if (a.first_clause or a.narrate or a.quick_start) and not a.turbo:
        p.error("--first-clause, --narrate and --quick-start require --turbo")
    if a.voice not in STANDARD and not (a.turbo and a.voice in accepted()):
        p.error("Unknown or unverified voice for the selected stage")
    status=sys.stderr if a.pcm_stdout else sys.stdout
    state=FAST/"turbo/build/stage.txt" if a.turbo else STATE
    if not a.stage and not state.exists():
        installer="turbo/install.py" if a.turbo else "stage.py"
        p.error(f"First run {installer}, or supply --stage")
    dest = stage_path(a.stage or state.read_text().strip())
    titan()
    with TemporaryDirectory() as td:
        tmp = Path(td)
        with redirect_stdout(status):
            make_input(a.text, a.voice, tmp, phonemize=mandarin(a.readings))
        branch="turbo" if a.turbo else "guarded" if a.guarded else profile(a.voice)
        folder = f"{dest}/{branch}"
        if a.narrate and adb("shell",f"test -r {folder}/narrate.onnx && echo ready || echo missing")!="ready":
            p.error("This stage has no narration prefix. Select the six-second package.")
        job = adb("shell", f"cd {folder} && mktemp -d {dest}/say.XXXXXX")
        if not re.fullmatch(re.escape(dest)+r"/say\.[a-zA-Z0-9]{6}", job):
            raise ValueError("Unexpected request directory")
        try:
            adb("push", *tmp.glob("*.bin"), job+"/")
            if a.turbo:
                row,data=receive_pcm(folder,job,sys.stdout.buffer if a.pcm_stdout else None,
                                     first_clause=a.first_clause,narrate=a.narrate,quick_start=a.quick_start)
            else:
                result = adb("shell", f"cd {folder} && LD_LIBRARY_PATH=.. taskset f0 ../stream "
                             f"pipe {job} {job}/audio 1")
                row = json.loads(result)
                adb("pull", job+"/audio.pcm16", tmp/"audio.pcm16")
                data = (tmp/"audio.pcm16").read_bytes()
            if len(data) != 2*delivered_samples(row,a.quick_start):
                raise ValueError("Truncated PCM")
            write_wav(a.output,data)
            if a.listen_copy:
                from long800.listening import by_phones
                vocab=json.loads((ZH/"fixtures/vocab.json").read_text(encoding="utf-8"))
                # Use original offsets for the seam detector. The skipped
                # prefix is below its quiet gate; never emit the padding.
                missing=2*row.get("skipped_samples",0)
                original=bytes(missing)+data if missing else data
                edited=by_phones(row,vocab,np.fromfile(tmp/"input_ids.bin","<i8"),original)[missing:]
                write_wav(a.listen_copy,edited)
                print(f"{a.listen_copy}: listening copy, {len(edited)/48000:.3f}s",file=status)
            print(f"{a.output}: {a.voice}, {len(data)/48000:.3f}s, {len(row['parts'])} segments",file=status)
            if a.quick_start:
                print(f"Skipped {row['skipped_samples']/24:.0f} ms of quiet audio; RTF uses raw duration",file=status)
            if a.turbo:
                print(f"Titan 1 native cold: ready {row['ready_ms']:.1f} ms, "
                      f"first PCM {row['main_first_ms']:.1f} ms, "
                      f"RTF {24*row['main_last_ms']/row['samples']:.4f}",file=status)
        finally:
            # Only remove this request's own known files, never the model or other requests.
            names = ("input_ids.bin", "cuts.bin", "speed.bin", "voice.bin", "audio.f32", "audio.pcm16", "report")
            adb("shell", f"cd {job} && rm -f {' '.join(names)} && rmdir {job}")


if __name__ == "__main__":
    main()

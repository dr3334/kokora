"""Check the measured native CLI using an existing isolated Titan 1 fixture directory."""
import argparse
from pathlib import Path
import json
import re
import shlex
import subprocess


def check(remote, exe, log=None):
    if not re.fullmatch(r"/data/local/tmp/kokora\.[A-Za-z0-9.]+", remote):
        raise ValueError(remote)
    result = subprocess.check_output(
        ["adb", "shell", f"cd {shlex.quote(remote)} && KOKORA_TIMING=1 "
         f"KOKORA_VOICE=af_heart.bin LD_LIBRARY_PATH=. taskset f0 ./{shlex.quote(exe)} smart @jobs.tsv - 1 0 4"],
        encoding="utf-8",
    )
    if log is not None:
        log.write_text(result, encoding="utf-8")
    rows = [json.loads(line) for line in result.splitlines() if line.startswith("{")]
    assert len(rows) == 5, rows
    assert rows[0].get("env_ms", -1) >= 0, "Ort::Env timing missing"
    assert rows[0].get("main_to_session_ms", 0) >= rows[0]["init_ms"], rows[0]
    for i, (row, samples, archive) in enumerate(zip(rows[1:], (15600, 39000, 15600, 39000), (32, 65, 32, 65))):
        assert (row["samples"], row["npu_runs"]) == (samples, 1), row
        event, = row["neuron"]
        assert event["archive"] == f"generator_{archive}.dla", event
        assert event["model_created"] is (i < 2), event
        assert event["library_opened"] is (i == 0), event
        assert row["pcm_ready_ms"] >= row["ms"] > 0, row
        assert row["write_ms"] >= 0 and event["sync_ms"] > 0, row
        if i:
            assert row["voice_read_ms"] == 0, row
    print("PASS: two archives loaded once; runtime API/voice reused; request timing and samples valid")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("remote")
    p.add_argument("exe")
    p.add_argument("--log", type=Path)
    a = p.parse_args()
    check(a.remote, a.exe, a.log)

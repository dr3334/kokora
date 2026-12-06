"""Check the native runner's standard JSONL output for the shared bilingual sample."""

import argparse
import json
from pathlib import Path


def verify(path):
    if not path.is_file():
        raise AssertionError(f"Run the reference sample and save JSONL: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    kinds = [row["kind"] for row in rows]
    assert kinds[0] == "load" and kinds[-2:] == ["wav", "memory"]
    assert all(kind == "warmup" for kind in kinds[1:-2])
    assert rows[0]["provider"] == "cpu" and rows[0]["mode"] == "fast"
    assert rows[0]["threads"] == 1 and rows[0]["version"] == "2.1.15"
    for row in rows[1:-1]:
        assert row["samples"] == 160850 and row["steps"] == 32
        assert row["ms"] >= row["decode_ms"] > 0
        assert "MONDAY" in row["text"].upper() and "星期三" in row["text"]
        assert row["text"] == rows[-2]["text"]
    assert rows[-1]["peak_rss_kib"] > 0
    print("Smoke passed: WAV, 32 steps, bilingual text and memory JSONL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    verify(parser.parse_args().path)

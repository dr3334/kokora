"""Same duration gate, STFT rewrite and loudness as the Titan reference."""
from pathlib import Path
import json
import sys

import onnx

z = Path("experiments/kokoro-v1.1-zh")
sys.path[:0] = [str(Path(p).resolve()) for p in (z,"hybrid","cpuopt","segmentation")]
from gate import duration_gate
from rewrite import rewrite_parallel_stft
from match_istft_gain import corrected

def main():
    dest = z/"fast/turbo/build/five"
    model = onnx.load(z/"export/model.onnx")
    abi = json.loads((z/"release-abi.json").read_text())
    if abi["parallel_stft"]:
        rewrite_parallel_stft(model)
    onnx.save(duration_gate(model,duration=abi["duration"]),dest/"cpu.onnx")
    corrected(dest/"cpu.onnx",dest/"smart.onnx")

if __name__ == "__main__":
    main()

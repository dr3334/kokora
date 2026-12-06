#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
host="${NP7_HOST:-/mnt/d/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/host}"
export LD_LIBRARY_PATH="$host/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
base="${1:-$here/artifacts/albert_stable_l16}"
"$host/bin/ncc-tflite" --arch=mdla5.0 --relax-fp32 --show-exec-plan --show-memory-summary \
    -d "$base.dla" "$base.tflite" > "$base.compile.log" 2>&1

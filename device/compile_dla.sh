#!/bin/bash
set -eu
if (( $# < 2 )); then echo "usage: $0 model.tflite model.dla [ncc options]" >&2; exit 2; fi
input=$(realpath "$1"); output=$(realpath -m "$2"); shift 2
host=${NEURON_SDK_HOST:-/mnt/d/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/host}
export LD_LIBRARY_PATH="$host/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# NCC may write temporary files in its cwd. Isolate concurrent compilations.
tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
"$host/bin/ncc-tflite" --arch=mdla5.0 --show-exec-plan --show-memory-summary "$@" -d model.dla "$input"
mv model.dla "$output"

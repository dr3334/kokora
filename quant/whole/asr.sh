#!/usr/bin/env bash
# Open-vocabulary, no prompt/expected transcript; evaluate full 24-kHz files per case.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
bin="${SENSEVOICE_ROOT:-/mnt/d/sensevoice}"
for model in "$@"; do
    for f in "$here"/results/"$model"/test_*.wav; do
        "$bin/run-sensevoice.sh" "$f" > "${f%.wav}.asr.txt" 2> "${f%.wav}.asr.log"
    done
done

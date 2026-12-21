#!/bin/bash
set -eu
name=$1
phase=$2
slot=$3
while ! test -s "$job/active${CUDA_VISIBLE_DEVICES}_mem.json";do sleep 15;done
grep -q '"exit": 0' "$job/active${CUDA_VISIBLE_DEVICES}_mem.json"
for split in test train; do
    stem=$phase$split$slot
    if ! grep -q '__' "$job/$stem.json"; then continue; fi
    while [ "$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)" -lt 11500 ] || [ "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 18500 ]; do sleep 60; done
    export PROBE_STATS="$job/${name}_${split}_peak.json"
    "$py" "$dc/measure.py" "$mp" probe_b_motion.py "$split" "$stem"
done
echo PHASE_DONE "$name"


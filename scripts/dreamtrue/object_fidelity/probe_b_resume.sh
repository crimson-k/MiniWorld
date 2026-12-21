#!/bin/bash
set -eu
id=$1
slot=$2
while tmux has-session -t "=B4000probe_early$CUDA_VISIBLE_DEVICES" 2>/dev/null;do sleep 8;done
if grep -q "TypeError: ufunc 'isfinite'" "$job/early$CUDA_VISIBLE_DEVICES.log";then
 exec bash probe_b_run.sh "$id" early "$slot"
fi

#!/bin/bash
set -eu
g=$CUDA_VISIBLE_DEVICES
while ! test -s "$job/active${g}_mem.json";do sleep 30;done
grep -q '"exit": 0' "$job/active${g}_mem.json"
case "$g" in
    1|2|3|4) while tmux has-session -t "=B4000probe_early${g}" 2>/dev/null || tmux has-session -t "=B4000probe_retry${g}" 2>/dev/null;do sleep 20;done;;
esac
for split in test train; do
    while [ "$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)" -lt 14500 ] || [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 18500 ];do sleep 60;done
    echo "START GPU$g $split $(date -u)"
    export PROBE_STATS="$job/queue${g}_${split}_peak.json"
    "$py" "$dc/measure.py" "$mp" probe_b_queue.py "$split"
done
echo FULL_WORKER_DONE


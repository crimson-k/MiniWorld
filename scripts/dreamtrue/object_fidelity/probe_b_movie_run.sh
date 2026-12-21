#!/usr/bin/env bash
set -eu
cd "$src"
exec >>"$new/queue.log" 2>&1
cards=(6 3 0 5 2 7 1 4)
check() {
 while [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -lt "$2" ] || [ "$(df -Pm /dev/shm | tail -1 | awk '{print $4}')" -lt 4096 ] || [ "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "$3" ]; do sleep 45;done
}
jobrun() {
 local card=$1 tag=$2
 shift 2
 echo "$(date -u) start $tag"
 CUDA_VISIBLE_DEVICES=$card PROBE_STATS="$new/${tag}_mem.json" "$py" "$dc/measure.py" "$mp" "$@" >"$new/$tag.log" 2>&1
 echo "$(date -u) done $tag"
}
batch() {
 local split=$1 phase=$2 pids=() n=0 err=0
 check "${cards[0]}" 24500000 21500
 for gpu in "${cards[@]}"; do
  check "$gpu" 10240000 21500
  jobrun "$gpu" "${split}_${phase}_$gpu" probe_b_movie.py "$split" "$phase" "$n" &
  pids+=($!)
  n=$((n+1))
  sleep 7
 done
 for q in "${pids[@]}";do wait "$q" || err=1;done
 test "$err" = 0
}
verified() {
 "$mp" - "$@" <<'PY'
from pathlib import Path
import json,os,sys
p=Path(os.environ["new"])
for tag in sys.argv[1:]:
 a=json.loads((p/(tag+'_mem.json')).read_text())
 print(tag,a)
 assert a['exit']==0 and a['min_free_MiB'][0]>5100 and a['min_free_MiB'][1]>4096 and a['min_free_MiB'][2]>1500
PY
}
echo "$(date -u) start"
if [ "$1" = train ];then
 verified verify6 pilot{0,1,2,3,4,5,7} ridge_pilot
 batch train collect
fi
test "$(find "$new/seed42" -name '*.npz'|wc -l)" = 480
if [ ! -f "$new/screen.npz" ];then
 check 6 23000000 7200
 jobrun 6 scan probe_b_movie_score.py scan
fi
if [ "$1" != pair ];then
 batch test pilot
 verified test_pilot_{0,1,2,3,4,5,6,7}
 batch test collect
fi
test "$(find "$new/seed43" -name '*.npz'|wc -l)" = 60
check 6 23000000 7200
jobrun 6 paired probe_b_movie_score.py paired
echo "$(date -u) completed"


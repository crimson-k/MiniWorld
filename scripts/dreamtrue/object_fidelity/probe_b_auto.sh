#!/bin/bash
set -eu
tag=$1
for i in {1..90};do
   if "$mp" - "$tag" <<'PY'
from probe_b_split import *
d=json.loads((J/(sys.argv[1]+'_sets.json')).read_text())
a=[k for values in d.values() for k in values if not (K/(k+'.npz')).exists()]
print('remaining',len(a))
sys.exit(int(bool(a)))
PY
   then break;fi
   sleep 20
done
for kind in pilot fit;do
   while [ "$(awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo)" -lt 14500 ] || [ "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 7500 ];do sleep 45;done
   export PROBE_STATS="$job/${tag}_ridge_${kind}_peak.json"
   "$py" "$dc/measure.py" "$mp" probe_b_score.py "$tag" "$kind"
done
if test -e "$job/observe120_mem.json"; then "$mp" probe_b_conflicts.py "$tag"; fi
echo SCORE_READY


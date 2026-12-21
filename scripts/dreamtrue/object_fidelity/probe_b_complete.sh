#!/bin/bash
set -eu
tag=$1
# Begin fitting after all required trajectories have been written atomically.
"$mp" - "$tag" <<'PY'
from probe_b_split import *
import time
wanted=set(sum(json.loads((J/(sys.argv[1]+'_sets.json')).read_text()).values(),[]))
while not wanted.issubset(p.stem for p in K.glob('*.npz')): time.sleep(60)
PY
bash probe_b_auto.sh "$tag"
"$mp" probe_b_export.py "$tag"
sha256sum "$job/${tag}_probe.js"

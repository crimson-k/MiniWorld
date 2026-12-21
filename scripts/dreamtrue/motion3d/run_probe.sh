#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=4 bash run_probe.sh metrics|audit|backward
# No optimizer or model update. All runs use fresh disposable working space.
set -euo pipefail
export WA=/data1/fangxuebin/evaluation/WorldArena
export out="$WA/evaluation_runs/miniworld_robotwin6_mixed600_320x240/commands_v2_20261214"
export mw="/data1/fangxuebin/stage2-A/MiniWorld"
export src="$mw/scripts/dreamtrue/object_fidelity"
export dc="$mw/outputs/cache/dreamtrue_fk14_head_20261212_46a65ef4106d"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WA" MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export py=/home/fangxuebin/.conda/envs/WorldArena/bin/python
export PATH=/home/fangxuebin/.conda/envs/WorldArena/bin:$PATH
export edge="$out"/object_edges_4000_20261215
export data="$mw"/outputs/cache/robotwin6_20261212_commands_v2_46a65ef4106d
export mp=/home/fangxuebin/.conda/envs/miniworld-20261208/bin/python
export mem="$out"/causal_memory_20261216
export trbase=$mw/outputs/robotwin_320x240_6tasks_mixed600_20261212_dreamtrue_memento_dynamic16_full_droid0p5b
export C=$trbase/run_20261214_083419
export trial=$out/motion3d_20261216
export mroot=/data1/fangxuebin/models
export dtroot=$mroot/SpaTrackerV2
export f3=$mw/scripts/dreamtrue
export sp=/data1/fangxuebin/baseline/SpaTrackerV2
export PATH=/home/fangxuebin/.conda/envs/BWM/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$mw"
export MW_EVAL_MMAP=1 MW_RENDER_CACHE=/data2/fangxuebin/stage2-A/latent_cache/dreamtrue_fk14_head_20261212_46a65ef4106d
export code="$f3/motion3d"
dtmp=$(mktemp -d /tmp/mw6_3d_replay.XXXXXXXX)
export dtmp PYTHONUNBUFFERED=1
export PYTHONPATH=$dtmp:$code:$mw:$dtroot/packages:$sp:$WA
echo "Scratch for this probe $dtmp"
cp "$trial/audit2_episodes.json" "$dtmp/"
case "${1:-}" in
 metrics)
    cp "$trial"/points/*.npz "$dtmp/"
    "$mp" "$code/metrics3d.py"
    "$mp" "$code/metrics_active.py"
    ;;
 audit|backward)
    : "${CUDA_VISIBLE_DEVICES:?Provide one GPU after a resource check}"
    export PROBE_STATS="$dtmp/peak.json"
    "$mp" "$code/patcher.py"
    unit=bench_calibrated
    if [[ "$1" == audit ]]; then unit=audit_gt; fi
    "$py" "$dc/measure.py" "$mp" "$code/$unit.py"
    if [[ "$1" == audit ]]; then
       "$mp" "$code/metrics3d.py"
       "$mp" "$code/metrics_active.py"
    fi
    ;;
 *) echo 'Expected metrics, audit or backward' >&2; exit 2;;
esac

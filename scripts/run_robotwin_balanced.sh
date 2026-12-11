#!/usr/bin/env bash
# DROID_CKPT is the official MiniWorld-0.5B checkpoint.
# Touch OUTPUT_DIR/pause.request to save and stop after the next training update.
# Run this launcher again with the same OUTPUT_DIR to continue.
# Set EVAL_ONLY_STEP to evaluate an existing checkpoint without launching training.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
source configs/astra200.sh

: "${ACTION_INIT:?Select the confirmed RoboTwin action initialization (expand or fresh)}"
DROID_CKPT="${DROID_CKPT:-$repo/checkpoints/miniworld/MiniWorld_0_5b_droid.pt}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the training run directory}"
: "${EVAL_OUTPUT:?Set EVAL_OUTPUT to the WorldArena result directory}"
data="${DATA_ROOT:-/data1/fangxuebin/stage2-A/boundless-world-model/annotated_datasets/2026-12-07/converted_dataset_bwm_pick_place_5tasks_320x240_balanced_failure250}"
arena=/data1/fangxuebin/evaluation/WorldArena
holdout="${HOLDOUT_ROOT:-/data1/fangxuebin/evaluation/WorldArena/evaluation_run_320x240/stage2-A/datasets/pick_place_balanced20261207_revised_holdout50}"
score_python=/home/fangxuebin/.conda/envs/WorldArena/bin/python
score_path="$(dirname "$score_python"):$PATH"
export PATH="/home/fangxuebin/.conda/envs/BWM/bin:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
vae_gpu="${VAE_GPU:-}"
micro_batch="${MICRO_BATCH:-8}"
expected_train_episodes="${EXPECTED_TRAIN_EPISODES:-400}"
expected_eval_successes="${EXPECTED_EVAL_SUCCESSES:-25}"
serial_eval_pair="${EVAL_SERIAL_GPUS:-}"
data_args=()
joint_eval_args=()
if [[ -n "${JOINT_GUIDANCE_STRENGTH:-}" ]]; then
    : "$JOINT_GUIDANCE_START" "$JOINT_READOUT_PATH" "$JOINT_TARGET_ROOT"
    joint_eval_args=(--joint_guidance_strength "$JOINT_GUIDANCE_STRENGTH"
                     --joint_guidance_start "$JOINT_GUIDANCE_START"
                     --joint_readout_path "$JOINT_READOUT_PATH"
                     --joint_target_root "$JOINT_TARGET_ROOT")
fi
if [[ "${PAD_SHORT_ROBOTWIN:-0}" == 1 ]]; then
    data_args=(--pad_short_robotwin)
fi
if [[ -n "$serial_eval_pair" ]]; then
    [[ "$serial_eval_pair" =~ ^[0-9]+,[0-9]+$ ]] || {
        echo 'EVAL_SERIAL_GPUS must be two comma-separated GPU IDs.' >&2
        exit 2
    }
    IFS=, read -r serial_eval_a serial_eval_b <<<"$serial_eval_pair"
    [[ "$serial_eval_a" != "$serial_eval_b" ]]
fi
case "$micro_batch" in 1|2|4|8|16) ;; *) echo "MICRO_BATCH must divide 16." >&2; exit 2;; esac
common=(
    --dataset robotwin --action_stat_path "$data/stat.json"
    --vae_checkpoint "$VAE_CKPT" --wm_model "$MODEL" --resize_h 240 --resize_w 320
    --df_chunk_size "$CHUNK_SIZE" --df_ardiff_step "$EVAL_AR_STEP"
    --num_sampling_steps "$EVAL_STEPS" --cfg_scale "$EVAL_CFG"
)
mkdir -p "$OUTPUT_DIR" "$EVAL_OUTPUT"
if [[ -n "${EVAL_ONLY_STEP:-}" ]]; then
    [[ "$EVAL_ONLY_STEP" =~ ^[1-9][0-9]*$ ]] || { echo 'EVAL_ONLY_STEP must be a positive step.' >&2; exit 2; }
    steps=("$EVAL_ONLY_STEP")
    controller_root="$EVAL_OUTPUT"
else
    steps=(3000 4000)
    controller_root="$OUTPUT_DIR"
fi
exec 9>"$controller_root/.controller.lock"
flock -n 9 || { echo "This output directory is already active." >&2; exit 1; }
trap 'code=$?; printf "%s\n" "$code" > "$controller_root/exit_status.txt"' EXIT
printf '%s\n' running >"$controller_root/exit_status.txt"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf '%s\n' 'Waiting for one idle named GPU on 31139.'
    while true; do
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
              awk -F, -v vae="$vae_gpu" '$2<1024 && $3<10 && !found && (vae=="" || $1!=vae) {print $1; found=1}')
        if [[ -n "$gpu" ]]; then export CUDA_VISIBLE_DEVICES="$gpu"; break; fi
        sleep 30
    done
fi
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || { echo 'Select exactly one CUDA device.' >&2; exit 2; }
printf '%s\n' "Using GPU $CUDA_VISIBLE_DEVICES. Micro-batch $micro_batch, global batch 16."
train_devices="$CUDA_VISIBLE_DEVICES"
vae_args=()
if [[ -n "$vae_gpu" ]]; then
    [[ "$vae_gpu" =~ ^[0-9]+$ && "$vae_gpu" != "$CUDA_VISIBLE_DEVICES" ]] ||
        { echo 'Select a separate GPU for VAE encoding.' >&2; exit 2; }
    train_devices="$CUDA_VISIBLE_DEVICES,$vae_gpu"
    vae_args=(--vae_device_index 1)
    printf '%s\n' "Using GPU $vae_gpu for VAE encoding during training."
fi

eval_gpu_pair="${EVAL_3000_GPUS:-}"
if [[ -n "$eval_gpu_pair" ]]; then
    [[ "$eval_gpu_pair" =~ ^[0-9]+,[0-9]+$ ]] || {
        echo 'EVAL_3000_GPUS must be two comma-separated GPU IDs.' >&2
        exit 2
    }
    IFS=, read -r eval_gpu_a eval_gpu_b <<<"$eval_gpu_pair"
    if [[ "$eval_gpu_a" == "$eval_gpu_b" ||
          ",$train_devices," == *",$eval_gpu_a,"* ||
          ",$train_devices," == *",$eval_gpu_b,"* ]]; then
        echo 'The two evaluation GPUs must be distinct from the training GPUs.' >&2
        exit 2
    fi
fi

sample_checkpoint() {
    local gpu="$1" log="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m miniworld.sample "${common[@]}" \
        --data_root "$holdout" --dataset_metadata_path "$holdout/metadata_test.jsonl" \
        --checkpoint "$checkpoint" --sample_dir "$out/inference" --sample_num_videos 50 \
        --history_len 1 --stream_inflight_chunks "$EVAL_INFLIGHT_CHUNKS" \
        --stream_max_cache_chunks "$EVAL_CACHE_CHUNKS" --stream_sink_size 1 \
        --seed 42 --save_fps 30 "${joint_eval_args[@]}" "$@" >"$log" 2>&1
}

evaluate_checkpoint() {
    local step="$1" checkpoint="$2" eval_gpu_pair="$3"
    if [[ -n "$eval_gpu_pair" ]]; then
        export CUDA_VISIBLE_DEVICES="$eval_gpu_pair"
    fi
    out="$EVAL_OUTPUT/step-$step"
    mkdir -p "$out"
    if [[ -s "$out/psnr_gate.json" ]]; then return; fi
    if [[ -n "$eval_gpu_pair" ]]; then
        local first_gpu second_gpu first_pid second_pid failed=0
        IFS=, read -r first_gpu second_gpu <<<"$eval_gpu_pair"
        sample_checkpoint "$first_gpu" "$out/inference_gpu${first_gpu}.log" \
            --robotwin_shard_index 0 --robotwin_shard_count 2 &
        first_pid=$!
        sample_checkpoint "$second_gpu" "$out/inference_gpu${second_gpu}.log" \
            --robotwin_shard_index 1 --robotwin_shard_count 2 &
        second_pid=$!
        wait "$first_pid" || failed=1
        wait "$second_pid" || failed=1
        (( failed == 0 )) || return 1
    else
        sample_checkpoint "$CUDA_VISIBLE_DEVICES" "$out/inference.log"
    fi
    (
        cd "$arena"
        PATH="$score_path" "$score_python" -m video_quality.stack_and_evaluate \
            --gt-root "$holdout/videos" --generated-root "$out/inference/pred" \
            --output-dir "$out/full" --trim-gt-to-generated --metrics psnr --gpus "$CUDA_VISIBLE_DEVICES" \
            --processes-per-gpu 1 --jepa-python /home/fangxuebin/.conda/envs/WorldArena_JEPA/bin/python
    ) >"$out/psnr.log" 2>&1
    "$score_python" - "$out" "$holdout" "$expected_eval_successes" <<'PY'
import csv
import json
import sys
from pathlib import Path
out, holdout = map(Path, sys.argv[1:3])
expected_success = int(sys.argv[3])
metadata = [json.loads(line) for line in (holdout / "metadata_test.jsonl").read_text().splitlines()]
labels = {f"{r['task']}__episode{r['source_episode_index']}": r["task_success"] for r in metadata}
with (out / "full/results/results.csv").open() as f:
    scores = {r["sample_id"]: float(r["PSNR"]) for r in csv.DictReader(f) if r["sample_id"] != "AVERAGE"}
if scores.keys() != labels.keys() or len(scores) != 50:
    raise RuntimeError("The scored videos differ from the 50-trajectory BWM holdout.")
groups = {s: [v for k, v in scores.items() if labels[k] == s] for s in (True, False)}
assert len(groups[True]) == expected_success and len(groups[False]) == 50 - expected_success
mean = sum(scores.values()) / len(scores)
group_means = {label: sum(values) / len(values) if values else None for label, values in groups.items()}
report = dict(episodes=len(scores), mean_psnr=mean, success=group_means[True],
              failure=group_means[False], threshold=21, passed=mean >= 21)
(out / "psnr_gate.json").write_text(json.dumps(report, indent=2) + "\n")
PY
    if "$score_python" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$out/psnr_gate.json"; then
        (
            cd "$arena"
            PATH="$score_path" "$score_python" -m video_quality.stack_and_evaluate \
                --gt-root "$holdout/videos" --generated-root "$out/inference/pred" \
                --output-dir "$out/remaining" --trim-gt-to-generated \
                --metrics ssim,aesthetic_quality,image_quality,subject_consistency,jepa_similarity,trajectory_accuracy,depth_accuracy \
                --gpus "$CUDA_VISIBLE_DEVICES" --processes-per-gpu 1 --jepa-python /home/fangxuebin/.conda/envs/WorldArena_JEPA/bin/python
        ) >"$out/remaining.log" 2>&1
    fi
}

eval_3000_pid=
for step in "${steps[@]}"; do
    suffix="$(printf '%08d' "$step")"
    shopt -s nullglob
    checkpoints=("$OUTPUT_DIR"/epoch_*_step_"$suffix".pt)
    if (( ${#checkpoints[@]} == 0 )); then
        if [[ -n "${EVAL_ONLY_STEP:-}" ]]; then
            echo "No checkpoint at step $step in $OUTPUT_DIR." >&2
            exit 1
        fi
        saved=("$OUTPUT_DIR"/epoch_*_step_*.pt)
        if (( ${#saved[@]} == 0 )); then
            init=(--load_pretrained "$DROID_CKPT" --robotwin_action_init "$ACTION_INIT")
        else
            init=(--resume)
        fi
        CUDA_VISIBLE_DEVICES="$train_devices" "$PYTHON_BIN" -m miniworld.train "${common[@]}" "${init[@]}" "${vae_args[@]}" "${data_args[@]}" \
            --data_root "$data" --dataset_metadata_path "$data/metadata_train.jsonl" \
            --expected_train_episodes "$expected_train_episodes" --latent_frames "$LATENT_FRAMES" \
            --batch_size "$micro_batch" --gradient_accumulation_steps "$((16 / micro_batch))" \
            --num_workers "${TRAIN_NUM_WORKERS:-8}" --prefetch_factor "${TRAIN_PREFETCH_FACTOR:-2}" \
            --lr "$LEARNING_RATE" --weight_decay "$WEIGHT_DECAY" --grad_clip "$GRAD_CLIP" \
            --mixed_precision bf16 --use_muon --no-ema --strict_pretrained \
            --save_every_epoch 0 --max_epochs 4000 --max_train_steps "$step" \
            --pause_file "$OUTPUT_DIR/pause.request" \
            --no-wandb --output_dir "$OUTPUT_DIR" >>"$OUTPUT_DIR/train.log" 2>&1
        checkpoints=("$OUTPUT_DIR"/epoch_*_step_"$suffix".pt)
    fi
    (( ${#checkpoints[@]} == 1 )) || { echo "Expected one checkpoint for step $step." >&2; exit 1; }
    if [[ "$step" == 3000 && -n "$eval_gpu_pair" ]]; then
        printf '%s\n' "Evaluating step 3000 on GPUs $eval_gpu_pair while training continues."
        ( evaluate_checkpoint "$step" "${checkpoints[0]}" "$eval_gpu_pair" ) &
        eval_3000_pid=$!
    else
        ( evaluate_checkpoint "$step" "${checkpoints[0]}" "$serial_eval_pair" )
    fi
done
if [[ -n "$eval_3000_pid" ]]; then
    wait "$eval_3000_pid"
fi

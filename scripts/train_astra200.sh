#!/usr/bin/env bash
# DATA_ROOT=/path/to/astra200 MAX_TRAIN_STEPS=... bash scripts/train_astra200.sh
# Set RESUME=1 to continue checkpoints in OUTPUT_DIR. Limits are cumulative.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source configs/astra200.sh

: "${DATA_ROOT:?Set DATA_ROOT to the Astra-200 LeRobot-v2 training split}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/astra200_0.5B}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-$REPO_DIR/checkpoints/miniworld/MiniWorld_0_5b_droid.pt}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-0}"
MAX_EPOCHS="${MAX_EPOCHS:-0}"
if [[ ! "$MAX_TRAIN_STEPS" =~ ^(0|[1-9][0-9]*)$ || ! "$MAX_EPOCHS" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "MAX_TRAIN_STEPS and MAX_EPOCHS must be nonnegative integers." >&2
  exit 2
fi
if (( MAX_TRAIN_STEPS == 0 && MAX_EPOCHS == 0 )); then
  echo "Set MAX_TRAIN_STEPS or MAX_EPOCHS for this run." >&2
  exit 2
fi
# Every completed epoch has at least one update with the checked dataset size.
# When only a step limit is given, allow enough epochs to reach it.
if (( MAX_EPOCHS == 0 )); then
  MAX_EPOCHS="$MAX_TRAIN_STEPS"
fi

[[ -r "$DATA_ROOT/meta/episodes.jsonl" ]] || { echo "Missing $DATA_ROOT/meta/episodes.jsonl" >&2; exit 2; }
[[ -r "$VAE_CKPT" ]] || { echo "Missing Wan2.2 VAE checkpoint $VAE_CKPT" >&2; exit 2; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#devices[@]} != TRAIN_GPUS )); then
  echo "Select exactly $TRAIN_GPUS GPUs for a global batch of $((TRAIN_GPUS * PER_GPU_BATCH))." >&2
  exit 2
fi

if [[ "${RESUME:-0}" == 1 ]]; then
  if ! compgen -G "$OUTPUT_DIR/epoch_*_step_*.pt" >/dev/null; then
    echo "No checkpoint to resume in $OUTPUT_DIR." >&2
    exit 2
  fi
  init_args=(--resume)
else
  [[ -r "$PRETRAIN_CKPT" ]] || { echo "Missing official MiniWorld-0.5B DROID checkpoint $PRETRAIN_CKPT" >&2; exit 2; }
  if [[ -e "$OUTPUT_DIR/last.pt" ]] || compgen -G "$OUTPUT_DIR/epoch_*_step_*.pt" >/dev/null; then
    echo "Checkpoints already exist in $OUTPUT_DIR. Set RESUME=1 or use a new OUTPUT_DIR." >&2
    exit 2
  fi
  init_args=(--load_pretrained "$PRETRAIN_CKPT")
fi

"$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$TRAIN_GPUS" \
  -m miniworld.train "${COMMON_ARGS[@]}" \
  --data_root "$DATA_ROOT" \
  --latent_frames "$LATENT_FRAMES" \
  --expected_train_episodes "$TRAIN_EPISODES" \
  --batch_size "$PER_GPU_BATCH" \
  --lr "$LEARNING_RATE" --weight_decay "$WEIGHT_DECAY" --grad_clip "$GRAD_CLIP" \
  --mixed_precision bf16 --use_muon --no-ema --strict_pretrained \
  --max_epochs "$MAX_EPOCHS" --max_train_steps "$MAX_TRAIN_STEPS" \
  --output_dir "$OUTPUT_DIR" "${init_args[@]}"

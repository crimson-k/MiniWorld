#!/usr/bin/env bash
# EVAL_DATA_ROOT=/path/to/astra200_holdout CKPT=/path/to/last.pt bash scripts/sample_astra200.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source configs/astra200.sh

: "${EVAL_DATA_ROOT:?Set EVAL_DATA_ROOT to the Astra-200 LeRobot-v2 evaluation split}"
CKPT="${CKPT:-${OUTPUT_DIR:-$REPO_DIR/outputs/astra200_0.5B}/last.pt}"
SAMPLE_DIR="${SAMPLE_DIR:-$REPO_DIR/samples/astra200_0.5B}"
[[ -r "$EVAL_DATA_ROOT/meta/episodes.jsonl" ]] || { echo "Missing $EVAL_DATA_ROOT/meta/episodes.jsonl" >&2; exit 2; }
[[ -r "$CKPT" ]] || { echo "Missing Astra-200 checkpoint $CKPT" >&2; exit 2; }
[[ -r "$VAE_CKPT" ]] || { echo "Missing Wan2.2 VAE checkpoint $VAE_CKPT" >&2; exit 2; }

CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON_BIN" -m miniworld.sample "${COMMON_ARGS[@]}" \
  --data_root "$EVAL_DATA_ROOT" \
  --checkpoint "$CKPT" --sample_dir "$SAMPLE_DIR" \
  --total_len "$LATENT_FRAMES" --history_len 1 \
  --stream_inflight_chunks "$EVAL_INFLIGHT_CHUNKS" \
  --stream_max_cache_chunks "$EVAL_CACHE_CHUNKS" --stream_sink_size 1 \
  --sample_num_videos "${SAMPLE_NUM_VIDEOS:-50}" \
  --save_fps "${SAVE_FPS:-8}"

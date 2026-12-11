# Shared Astra-200 single-stage training and stream-sampling options.
# The reported 9,803 cumulative updates and elapsed time are run history.
MODEL=0.5B
TRAIN_EPISODES=200
LATENT_FRAMES=32                         # 1 + 4 * (LATENT_FRAMES - 1) = 125 RGB frames
CHUNK_SIZE=2
TRAIN_GPUS=2
PER_GPU_BATCH=8
LEARNING_RATE=4e-5
WEIGHT_DECAY=0
GRAD_CLIP=1.0
EVAL_STEPS=24
EVAL_CFG=1.0
EVAL_INFLIGHT_CHUNKS=4
EVAL_CACHE_CHUNKS=12
EVAL_AR_STEP=6                          # 4 in-flight chunks * 6 covers all 24 updates

PYTHON_BIN="${PYTHON_BIN:-python}"
VAE_CKPT="${VAE_CKPT:-/data1/common_model/modelscope/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth}"
COMMON_ARGS=(
  --dataset droid
  --action_camera_views "${ACTION_CAMERA_VIEWS:-exterior_image_1_left}"
  --action_keys "${ACTION_KEYS:-cartesian_position,gripper_position}"
  --no-action_require_success
  --wm_model "$MODEL"
  --vae_checkpoint "$VAE_CKPT"
  --resize_h 240 --resize_w 320
  --df_chunk_size "$CHUNK_SIZE"
  --df_ardiff_step "$EVAL_AR_STEP"
  --num_sampling_steps "$EVAL_STEPS"
  --cfg_scale "$EVAL_CFG"
)

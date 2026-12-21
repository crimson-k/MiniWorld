"""MiniWorld training entry point for action- and pose-conditioned datasets."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from einops import rearrange
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler

from miniworld.conditioning.actions import ConditioningConfig, adapt_droid_actions, build_cond_seq_for_batch
from miniworld.data.droid import LeRobotActionDataset
from miniworld.data.re10k import RealEstate10KDataset
from miniworld.retrieve_clean_latent import DenoiserConfig, build_denoiser_from_mode
from miniworld.vae.prefetch import prefetch_latents
from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, print0, vae_decode, vae_encode


def setup_distributed() -> Dict[str, int | bool]:
    """Initialize torch.distributed from torchrun environment variables."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
    return {"world_size": world_size, "rank": rank, "local_rank": local_rank, "distributed": distributed}


def cleanup_distributed(distributed: bool) -> None:
    """Destroy torch.distributed state when active."""
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Return whether this rank should write logs/checkpoints."""
    return int(os.environ.get("RANK", "0")) == 0


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """Return the checkpoint with the largest global step, if any."""
    import re

    root = Path(output_dir)
    if not root.exists():
        return None
    best_path, best_step = None, -1
    pattern = re.compile(r"epoch_(\d+)_step_(\d+)\.pt$")
    for path in root.iterdir():
        match = pattern.match(path.name)
        if match and int(match.group(2)) > best_step:
            best_path, best_step = path, int(match.group(2))
    return os.fspath(best_path) if best_path is not None else None


def update_ema(model: torch.nn.Module, ema_model: torch.nn.Module, decay: float) -> None:
    """Update EMA parameters in-place."""
    with torch.no_grad():
        model_state = model.state_dict()
        for key, value in ema_model.state_dict().items():
            if key in model_state and torch.is_floating_point(value):
                value.copy_(value * decay + model_state[key] * (1.0 - decay))
            elif key in model_state:
                value.copy_(model_state[key])


def build_dataset(args: argparse.Namespace, *, randomize: bool, color_aug: bool):
    """Build the configured training dataset."""
    num_raw_frames = 4 * (int(args.latent_frames) - 1) + 1
    if args.dataset == "robotwin":
        from miniworld.data.robotwin import RoboTwinDataset
        return RoboTwinDataset(args.data_root, args.dataset_metadata_path, args.action_stat_path,
                               (args.resize_h, args.resize_w), num_frames=num_raw_frames,
                               randomize=randomize, color_aug=color_aug,
                               pad_short=args.pad_short_robotwin, joint_target_root=args.joint_target_root)
    if args.dataset == "droid":
        return LeRobotActionDataset(
            root=args.data_root,
            num_frames=num_raw_frames,
            frame_interval=args.frame_interval if randomize else 1,
            resize_hw=(args.resize_h, args.resize_w),
            camera_views=args.action_camera_views.split(","),
            action_keys=args.action_keys.split(","),
            action_norm="q01q99",
            randomize=randomize,
            color_aug=color_aug,
            require_success=getattr(args, "action_require_success", True),
        )
    return RealEstate10KDataset(
        dataset_paths=[args.data_root],
        num_frames=num_raw_frames,
        frame_interval=args.frame_interval if randomize else 1,
        resize_hw=(args.resize_h, args.resize_w),
        randomize=randomize,
        color_aug=color_aug,
        filter_cache_dir=args.dataset_filter_cache_dir,
        return_pose=True,
        pose_dir=args.pose_dir,
    )


def resolve_conditioning(args: argparse.Namespace, dataset) -> None:
    """Populate conditioning dimensions on args."""
    if args.dataset in ("droid", "robotwin"):
        args.use_action_cond = True
        args.use_pose_cond = False
        args.cond_dim = 4 * int(dataset.d_action)
        args.cond_per_token = False
        if args.dreamtrue:
            print0("[Cond] Head render only, numerical action encoder disabled")
        else:
            print0(f"[Cond] DROID action dim={dataset.d_action}, cond_dim={args.cond_dim}")
    else:
        args.use_action_cond = False
        args.use_pose_cond = True
        args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
        args.cond_per_token = True
        print0(f"[Cond] RE10K pose cond_dim={args.cond_dim}, poses_per_latent=4")


def build_denoiser(args: argparse.Namespace):
    """Create the MiniWorld denoiser from CLI args."""
    cfg_kwargs = vars(args).copy()
    cfg_kwargs.update(
        latent_size=(args.resize_h // args.spatial_downsample, args.resize_w // args.spatial_downsample),
    )
    cfg = DenoiserConfig(**cfg_kwargs)
    return build_denoiser_from_mode(cfg)


def load_pretrained(
    path: str,
    model: torch.nn.Module,
    ema_model: Optional[torch.nn.Module],
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    strict: bool = False,
    robotwin_action_init: Optional[str] = None,
    resume_position: Optional[dict[str, int]] = None,
    expected_digest: Optional[str] = None,
) -> tuple[int, int]:
    """Load a MiniWorld checkpoint, allowing shape changes between curriculum stages."""
    ckpt = torch.load(path, map_location="cpu", mmap=True) if os.getenv("MW_TRAIN_MMAP")=="1" else torch.load(path, map_location="cpu")
    if expected_digest is not None and ckpt.get("meta", {}).get("action_digest") != expected_digest:
        raise ValueError("Checkpoint was trained with different actions, statistics or trajectories")
    if hasattr(getattr(model, "net", None), "vace"):
        from miniworld.dreamtrue import RENDER_CONDITION
        if hasattr(model.net, "object_memory"):
            from miniworld.object_memory import VERSION
            if ckpt["meta"].get("object_memory") != VERSION:
                raise ValueError("Expected a matching object memory checkpoint")
        if ckpt.get("meta", {}).get("render_condition") != RENDER_CONDITION:
            raise ValueError("Stage I resume requires a render-only checkpoint")
    model_state = model.state_dict()
    raw_model = ckpt.get("model", ckpt.get("ema_model", ckpt))
    if robotwin_action_init is not None:
        raw_model = adapt_droid_actions(raw_model, model_state, robotwin_action_init)
    filtered = {k: v for k, v in raw_model.items() if k in model_state and model_state[k].shape == v.shape}
    if strict:
        rope_tables = {"net.feat_rope.freqs_cos", "net.feat_rope.freqs_sin"}
        missing = set(model_state) - filtered.keys() - rope_tables
        unexpected = raw_model.keys() - model_state.keys()
        if missing or unexpected:
            raise ValueError(f"Incompatible checkpoint {path}. Missing or mismatched: {sorted(missing)}. "
                             f"Unexpected: {sorted(unexpected)}.")
    info = model.load_state_dict(filtered, strict=False)
    print0(f"[Checkpoint] loaded model from {path}: {info}")

    if ema_model is not None:
        ema_state = ema_model.state_dict()
        raw_ema = ckpt.get("ema_model", raw_model)
        filtered_ema = {k: v for k, v in raw_ema.items() if k in ema_state and ema_state[k].shape == v.shape}
        ema_model.load_state_dict(filtered_ema, strict=False)
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            if "batches_seen" in ckpt:
                raise
            print0("[Checkpoint] skipped optimizer state because parameter groups changed")
    if resume_position is not None:
        resume_position["batches_seen"] = int(ckpt.get("batches_seen", 0))
        if "samples_seen" in ckpt:
            resume_position["samples_seen"] = int(ckpt["samples_seen"])
        if "shuffle_seed" in ckpt:
            resume_position["shuffle_seed"] = int(ckpt["shuffle_seed"])
    return int(ckpt.get("epoch", 0)), int(ckpt.get("global_step", 0))


def save_checkpoint(
    *,
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: Optional[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    batches_seen: int = 0,
    shuffle_seed: Optional[int] = None,
) -> Optional[Path]:
    """Save training state and the next batch position when pause is enabled."""
    if not is_main_process():
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "meta": {
            "wm_model": args.wm_model,
            "robotwin_input": args.robotwin_input,
            "action_digest": getattr(args, "action_digest", None),
            "trained_num_frames": args.latent_frames,
            "df_chunk_size": args.df_chunk_size,
            "latent_frames": args.latent_frames,
            "use_pose_cond": bool(args.use_pose_cond),
            "use_action_cond": bool(args.use_action_cond),
            "cond_dim": int(args.cond_dim),
            "cond_per_token": bool(args.cond_per_token),
            "timestep_baseshift": float(args.timestep_baseshift),
            # Resolved shift, i.e. baseshift already scaled by the token count.
            "timestep_shift": float(getattr(model, "timestep_shift", -1.0)),
        },
    }
    if ema_model is not None:
        payload["ema_model"] = ema_model.state_dict()
    if args.dreamtrue:
        from miniworld.dreamtrue import RENDER_CONDITION
        payload["meta"].update(dreamtrue=args.dreamtrue, render_condition=RENDER_CONDITION,
                               use_action_cond=False, vace_layers=list(model.net.vace.layers),
                               dreamtrue_init="step3000" if args.dreamtrue_base else "pretrained")
    if args.canonical_dir:
        from miniworld.canonical_memory import VERSION
        payload["meta"].update(canonical_memory=VERSION, canonical_parents=args.canonical_parents,
                               canonical_losses=[args.canonical_recon,args.canonical_corr])
    if args.surface_dir:
        from miniworld.surface_condition import VERSION
        payload["meta"].update(surface_version=VERSION, surface_weight=args.surface_weight,
                               surface_parents=args.surface_parents)
    if args.object_recon_weight is not None:
        from miniworld.object_memory import VERSION
        payload["meta"].update(object_memory=VERSION, object_recon_weight=args.object_recon_weight)
    if args.joint_loss_weight:
        payload["meta"].update(joint_loss_weight=args.joint_loss_weight,
                               joint_readout_path=args.joint_readout_path,
                               joint_target_root=args.joint_target_root)
    if args.local_appearance:
        payload["meta"].update(local_appearance=True, appearance_weight=args.edge_weight, appearance_alignment="latent_shift1")
    elif args.edge_weight:
        payload["meta"].update(edge_weight=args.edge_weight,edge_alignment="sobel_shift16_v1")
    if getattr(args, "shared_window_seed", None) is not None:
        payload["meta"]["shared_window_seed"] = args.shared_window_seed
    if shuffle_seed is not None:
        payload.update(batches_seen=int(batches_seen), samples_seen=int(batches_seen)*args.batch_size,
                       shuffle_seed=int(shuffle_seed))
    epoch_path = output_dir / f"epoch_{epoch:04d}_step_{global_step:08d}.pt"
    for path in (epoch_path, output_dir / "last.pt"):
        partial = path.with_suffix(".pt.partial")
        torch.save(payload, partial)
        partial.replace(path)
    print0(f"[Checkpoint] saved {epoch_path}")
    return epoch_path


def init_wandb(args: argparse.Namespace, global_batch_size: int) -> Optional[Any]:
    """Start a Weights & Biases run on the main rank.

    Returns ``None`` when logging is disabled, the package is missing, or the
    run cannot be created, so training never fails because of telemetry.
    """
    if not args.wandb or not is_main_process():
        return None
    try:
        import wandb
    except ImportError:
        print0("[W&B] wandb is not installed, skipping logging (pip install wandb)")
        return None

    # ``args.batch_size`` is per-rank because it goes straight to the DataLoader;
    # record the effective DDP batch size instead.
    config = vars(args).copy()
    config["batch_size"] = global_batch_size
    config["global_batch_size"] = global_batch_size
    try:
        return wandb.init(project=args.wandb_project, name=args.wandb_name, config=config)
    except Exception as exc:  # noqa: BLE001 - never let logging break training
        print0(f"[W&B] init failed ({exc}), continuing without logging")
        return None


def resolve_stream_chunks(latent_frames: int, chunk_size: int) -> tuple[int, int]:
    window_chunks = max(1, int(latent_frames) // max(1, int(chunk_size)))
    inflight_chunks = max(1, window_chunks // 4)
    return window_chunks - inflight_chunks, inflight_chunks


def capture_fixed_inputs(
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    video_for_vae: torch.Tensor,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Freeze one clip and its initial noise so rollouts stay comparable.

    Cloned because the training tensors are overwritten every step; the noise
    uses its own generator to leave the global RNG stream untouched.
    """
    fixed_latents = latents[:1].detach().clone()
    generator = torch.Generator(device=fixed_latents.device).manual_seed(seed)
    return {
        "latents": fixed_latents,
        "cond_seq": cond_seq[:1].detach().clone(),
        "video": video_for_vae[:1].detach().clone(),
        "noise": torch.randn(
            fixed_latents.shape,
            generator=generator,
            device=fixed_latents.device,
            dtype=fixed_latents.dtype,
        ),
    }


def side_by_side_uint8(gt: torch.Tensor, pred: torch.Tensor):
    """Lay out two ``(C, T, H, W)`` clips in ``[-1, 1]`` side by side.

    Returns the ``(T, C, H, 2W)`` uint8 array ``wandb.Video`` expects.
    """
    frames = min(gt.shape[1], pred.shape[1])
    pair = torch.cat([gt[:, :frames], pred[:, :frames]], dim=3).permute(1, 0, 2, 3)
    return ((pair.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()


def log_train_videos(
    *,
    wandb_run: Any,
    preview_model: torch.nn.Module,
    vae: Any,
    args: argparse.Namespace,
    fixed: Dict[str, torch.Tensor],
    x_pred: torch.Tensor,
    video_for_vae: torch.Tensor,
    t_noise: torch.Tensor,
    global_step: int,
    dtype: torch.dtype,
) -> None:
    """Log a one-step denoising video and a rollout from fixed inputs."""
    import wandb

    max_cache_chunks, inflight_chunks = resolve_stream_chunks(args.latent_frames, args.df_chunk_size)
    autocast = torch.autocast(
        device_type="cuda",
        dtype=dtype,
        enabled=args.mixed_precision == "bf16" and torch.cuda.is_available(),
    )
    with torch.no_grad(), autocast:
        recon = side_by_side_uint8(video_for_vae[0], vae_decode(vae, x_pred[:1].float())[0])
        preview_model.eval()
        _, generated_rgb = preview_model.generate_eval_latents_streaming(
            fixed["latents"],
            fixed["cond_seq"],
            total_len=args.latent_frames,
            # Image-to-video from the first frame, as in miniworld.sample.
            history_len=1,
            max_cache_chunks=max_cache_chunks,
            inflight_chunks=inflight_chunks,
            sink_frames=1 if max_cache_chunks > 0 else 0,
            noise=fixed["noise"],
            stream_decoder=StreamingVAEDecoder(vae),
        )
        generated = side_by_side_uint8(fixed["video"][0], generated_rgb[0])

    wandb_run.log(
        {
            "train/recon_video": wandb.Video(
                recon, fps=args.video_log_fps, format="mp4", caption=f"t={float(t_noise[0]):.4f}"
            ),
            "train/gen_video": wandb.Video(
                generated, fps=args.video_log_fps, format="mp4", caption=f"step={global_step}"
            ),
        },
        step=global_step,
    )


def build_optimizer(args: argparse.Namespace, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Build AdamW or optional Muon optimizer."""
    if args.use_muon:
        from miniworld.muon import MuonWithAuxAdam, get_muon_param_groups

        return MuonWithAuxAdam(get_muon_param_groups(model, weight_decay=args.weight_decay, lr=args.lr))
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def parse_args() -> argparse.Namespace:
    """Parse public MiniWorld training arguments."""
    parser = argparse.ArgumentParser("Train MiniWorld")
    parser.add_argument("--dataset", choices=["droid", "re10k", "robotwin"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pose_dir", default=None)
    parser.add_argument("--dataset_filter_cache_dir", default=None)
    parser.add_argument("--dataset_metadata_path", default=None)
    parser.add_argument("--action_stat_path", default=None)
    parser.add_argument("--pad_short_robotwin", action="store_true",
                        help="Pad short RoboTwin training clips with their final frame and action.")
    parser.add_argument("--resize_h", type=int, default=240)
    parser.add_argument("--resize_w", type=int, default=320)
    parser.add_argument("--frame_interval", type=int, default=1)

    parser.add_argument("--action_camera_views", default="exterior_image_1_left")
    parser.add_argument("--action_keys", default="cartesian_position,gripper_position")
    parser.add_argument("--action_require_success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expected_train_episodes", type=int, default=None,
                        help="Fail if this many trajectories are not available after filtering.")
    parser.add_argument("--pose_enc_freq", type=int, default=15)

    parser.add_argument("--wm_model", choices=["B", "L", "0.5B", "1B", "3B"], default="1B")
    parser.add_argument("--wm_mlp_ratio", type=float, default=4.0)
    parser.add_argument("--wm_use_qknorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_use_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_compact_time_conditioning", action="store_true")
    parser.add_argument("--wm_checkpoint_stride", type=int, default=1)
    parser.add_argument("--wm_compile_blocks", action="store_true")
    parser.add_argument("--wm_chunk_flash_attention", action="store_true",
                        help="Use FlashAttention on each causally visible chunk prefix (CUDA BF16 training).")
    parser.add_argument("--vae_channels_last", action="store_true")
    parser.add_argument("--vae_device_index", type=int, help="CUDA index for asynchronous frozen-VAE encoding")
    parser.add_argument("--vae_encode_chunk_frames", type=int, default=4)
    parser.add_argument("--vae_bf16_channels_last", action="store_true")
    parser.add_argument("--wm_adaln_mode", dest="adaln_mode", choices=["adaln_lora", "fully_shared", "per_block"], default="adaln_lora")
    parser.add_argument("--wm_cond_dropout_prob", dest="cond_dropout_prob", type=float, default=0.1)

    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--latent_channels", type=int, default=48)
    parser.add_argument("--spatial_downsample", type=int, default=16)

    parser.add_argument("--latent_frames", type=int, default=32)
    parser.add_argument(
        "--history_len",
        type=int,
        default=1,
        help="Kept for CLI/API compatibility; DF training samples clean context via Mode A/B.",
    )
    parser.add_argument("--df_chunk_size", type=int, default=2)
    parser.add_argument("--df_ardiff_step", type=int, default=10)
    parser.add_argument("--num_sampling_steps", type=int, default=50, help="Denoising steps for logged rollouts.")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Guidance scale for logged rollouts.")
    parser.add_argument(
        "--timestep_baseshift",
        type=float,
        default=2.667,
        help="SD3-style timestep shift at 600 tokens/chunk (240x320, chunk_size=2); "
             "scaled by sqrt(chunk_size*H_lat*W_lat/600). Higher leans training "
             "towards noisier timesteps.",
    )
    parser.add_argument(
        "--timestep_shift",
        type=float,
        default=-1.0,
        help="Absolute timestep shift; overrides --timestep_baseshift when > 0.",
    )

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--mixed_precision", choices=["no", "bf16"], default="bf16")
    parser.add_argument("--use_muon", action="store_true")

    parser.add_argument("--output_dir", default="outputs/miniworld")
    parser.add_argument("--save_every_epoch", type=int, default=1)
    parser.add_argument("--load_pretrained", default=None)
    parser.add_argument("--robotwin_action_init", choices=["expand", "fresh"], default=None)
    parser.add_argument("--strict_pretrained", action="store_true",
                        help="Reject incompatible weights except resized temporal RoPE tables.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause_file", type=Path, help="Save and exit after the next optimizer update when this file appears.")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=0)
    parser.add_argument("--dreamtrue", choices=("full", "lora"))
    parser.add_argument("--dreamtrue_frames", type=Path)
    parser.add_argument("--canonical_dir", type=Path)
    parser.add_argument("--canonical_recon", type=float)
    parser.add_argument("--canonical_corr", type=float)
    parser.add_argument("--surface_dir", type=Path)
    parser.add_argument("--surface_weight", type=float)
    parser.add_argument("--surface_probe", action="store_true")
    parser.add_argument("--dreamtrue_base", type=Path)
    parser.add_argument("--object_recon_weight", type=float)
    parser.add_argument("--edge_weight", type=float, default=0.)
    parser.add_argument("--edge_probe", action="store_true")
    parser.add_argument("--local_appearance", action="store_true")
    parser.add_argument("--paired_seed", type=int)
    parser.add_argument("--calibrate_object_recon", action="store_true")
    parser.add_argument("--joint_loss_weight", type=float, default=0.0)
    parser.add_argument("--joint_readout_path")
    parser.add_argument("--joint_target_root")

    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log metrics to Weights & Biases. Falls back to stdout-only when "
             "wandb is missing or a run cannot be started.",
    )
    parser.add_argument("--wandb_project", default="miniworld")
    parser.add_argument("--wandb_name", default=None, help="Run name; defaults to the last two output_dir components.")
    parser.add_argument(
        "--image_log_every",
        type=int,
        default=1000,
        help="Steps between logging denoising and generation videos to W&B. "
             "0 disables; each event costs one rollout on rank 0.",
    )
    parser.add_argument("--video_log_fps", type=int, default=8, help="Frame rate of the videos logged to W&B.")
    args = parser.parse_args()
    if args.vae_encode_chunk_frames < 4 or args.vae_encode_chunk_frames % 4:
        parser.error("--vae_encode_chunk_frames must be a positive multiple of four")
    if args.wm_checkpoint_stride < 1:
        parser.error("--wm_checkpoint_stride must be positive")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient_accumulation_steps must be positive")
    if args.dataset == "robotwin" and not (args.dataset_metadata_path and args.action_stat_path):
        parser.error("RoboTwin requires --dataset_metadata_path and --action_stat_path")
    # Short training clips repeat the last RGB frame, action and joint projection together.
    if args.joint_loss_weight != 0.0 or args.joint_readout_path or args.joint_target_root:
        if (not 0 < args.joint_loss_weight < float("inf") or args.dataset != "robotwin"
                or (args.resize_w, args.resize_h) != (320, 240)
                or not (args.joint_readout_path and args.joint_target_root)):
            parser.error("Joint supervision needs a positive weight and matched RoboTwin projections at 320x240")
    if args.robotwin_action_init and (args.dataset != "robotwin" or not args.load_pretrained or args.ema):
        parser.error("RoboTwin action initialization requires --dataset robotwin, --load_pretrained and --no-ema")
    if args.wandb_name is None:
        # Curriculum stages share a parent dir, so the leaf alone ("stage1_lf6")
        # collides across datasets and model scales.
        out_dir = Path(args.output_dir).resolve()
        args.wandb_name = f"{out_dir.parent.name}_{out_dir.name}" if out_dir.parent.name else out_dir.name
    return args


def main() -> None:
    """Run MiniWorld training."""
    args = parse_args()
    edges = bool(args.edge_weight or args.edge_probe)
    if args.paired_seed is not None:
        import random
        import numpy as np
        random.seed(args.paired_seed)
        np.random.seed(args.paired_seed)
        torch.manual_seed(args.paired_seed)
    run_dir = Path(args.output_dir)
    launch = run_dir / "launch.json"
    if args.dataset == "robotwin" and launch.is_file():
        launch_settings = json.loads(launch.read_text())
        # A running stage controller may still pass the original VAE argument.
        if args.resume and launch_settings.get("vae_relocated_from") == args.vae_checkpoint:
            saved_args = launch_settings["args"]
            args.vae_checkpoint = saved_args[saved_args.index("--vae_checkpoint") + 1]
            print0(f"[Resume] relocated VAE: {args.vae_checkpoint}")
        profile = launch_settings.get("training_speed_profile")
        prefix = ""
        if profile is None and args.resume:
            profile = launch_settings.get("resume_speed_profile")
            prefix = "resume_"
        if profile in ("chunk_flash_fp32_vae", "chunk_flash_bf16_vae", "chunk_flash_bf16_vae_compiled"):
            effective_batch = args.batch_size * args.gradient_accumulation_steps
            if effective_batch != 16 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
                raise ValueError("The benchmarked speed profile requires a single GPU and global batch 16")
            compiled = profile == "chunk_flash_bf16_vae_compiled"
            args.batch_size = int(launch_settings[f"{prefix}micro_batch"]) if compiled else 4
            stride = int(launch_settings[f"{prefix}checkpoint_stride"]) if compiled else 4
            if args.batch_size not in (2, 4, 8, 16) or stride < 0:
                raise ValueError("Invalid microbatch or checkpoint stride for MiniWorld training")
            args.gradient_accumulation_steps = effective_batch // args.batch_size
            args.wm_checkpoint_stride = max(stride, 1)
            args.wm_use_checkpoint = stride > 0
            args.wm_compile_blocks = compiled
            args.vae_encode_chunk_frames = 8 if compiled else 4
            args.wm_compact_time_conditioning = True
            args.wm_chunk_flash_attention = True
            args.vae_channels_last = True
            args.vae_bf16_channels_last = profile != "chunk_flash_fp32_vae"
            vae_precision = "BF16" if args.vae_bf16_channels_last else "FP32"
            print0(f"[Speed] chunk FlashAttention, microbatch {args.batch_size} x "
                   f"{args.gradient_accumulation_steps}, checkpoint stride {stride}, "
                   f"{vae_precision} VAE groups of {args.vae_encode_chunk_frames} frames, compiled blocks={compiled}")
    if args.pause_file is None and (run_dir / ".pause_enabled").is_file():
        # Let an existing controller opt in when it starts the next trainer.
        args.pause_file = run_dir / "pause.request"
    if args.pause_file is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("--pause_file is only supported for single-device training")
    dist_info = setup_distributed()
    device = torch.device(f"cuda:{dist_info['local_rank']}" if torch.cuda.is_available() else "cpu")
    if args.wm_chunk_flash_attention and (device.type != "cuda" or args.mixed_precision != "bf16"):
        raise ValueError("--wm_chunk_flash_attention requires CUDA BF16 training")
    vae_device_index = getattr(args, "vae_device_index", None)
    vae_device = device
    if vae_device_index is not None:
        if (device.type != "cuda" or dist_info["distributed"] or vae_device_index == device.index
                or not 0 <= vae_device_index < torch.cuda.device_count()):
            raise ValueError("--vae_device_index requires one DiT GPU and a separate visible CUDA GPU")
        if args.wandb and args.image_log_every > 0:
            raise ValueError("Disable training video previews with --vae_device_index")
        vae_device = torch.device("cuda", vae_device_index)
        print0(f"[Speed] asynchronous VAE on {vae_device}, DiT on {device}")
    vae_channels_last = args.vae_channels_last or args.vae_bf16_channels_last
    # Use the same convolution selection as the shared frozen VAE producer.
    # Per-process timing can otherwise select different BF16 reductions for misses.
    torch.backends.cudnn.benchmark = not (args.dreamtrue and bool(os.environ.get('MW_RENDER_CACHE')))
    wandb_run = None
    prepared_batches = None

    try:
        dataset = build_dataset(args, randomize=True, color_aug=True)
        if edges:
            if (not args.object_recon_weight or args.joint_loss_weight or vae_device!=device
                  or args.edge_weight<0 or not args.resume or args.calibrate_object_recon):
                raise ValueError("Edge trial requires single-device C continuation with fixed recon")
            from miniworld.object_edges import edge_loss, EdgeProbe
            dataset.edge_supervision=True
        use_memory = args.object_recon_weight is not None or args.calibrate_object_recon
        if use_memory:
            if args.dreamtrue != "full" or args.dreamtrue_base or (args.object_recon_weight is not None and args.object_recon_weight <= 0):
                raise ValueError("Appearance memory requires full DreamTrue from pretrain")
            from miniworld.object_memory import attach_memory, reconstruction_loss, GradientProbe
            dataset.object_memory = True
        if args.dreamtrue:
            if (args.dataset != "robotwin" or args.joint_target_root or args.joint_loss_weight
                    or not args.dreamtrue_frames or args.ema or dist_info['distributed'] or args.wandb):
                raise ValueError("DreamTrue requires action renders, a single trainer and no joint supervision.")
            if args.load_pretrained and (args.dreamtrue_base or args.resume):
                raise ValueError("Select one initialization source for DreamTrue")
            if not args.dreamtrue_base and not args.resume and not args.load_pretrained:
                raise ValueError("Missing pretrained or step-3000 base weights")
            if not dataset.commands:
                raise ValueError("DreamTrue requires FK renders from commanded joints")
            dataset.render_root = args.dreamtrue_frames
            for row in dataset.episodes:
                if not (dataset.render_root / (row['task']+'__'+str(row['episode_index'])+'.npy')).is_file():
                    raise FileNotFoundError(row['video'])
        surface = args.surface_dir is not None
        if surface:
            if args.dreamtrue != "full" or args.dreamtrue_base or use_memory or edges:
                raise ValueError("D requires the full render-only branch from DROID")
            if not (args.surface_probe or (args.surface_weight or 0)>0):
                raise ValueError("Missing surface supervision weight")
            from miniworld.surface_condition import register_inputs, attach_surface, inject, training_teacher, surface_loss
            from miniworld.object_edges import EdgeProbe as SurfaceProbe
            args.surface_parents=register_inputs(dataset,args.surface_dir,"train")
        if args.expected_train_episodes is not None and len(dataset) != args.expected_train_episodes:
            raise ValueError(f"Expected {args.expected_train_episodes} training trajectories after filtering, "
                             f"found {len(dataset)} in {args.data_root}.")
        args.robotwin_input = getattr(dataset, "action_type", None)
        args.action_digest = getattr(dataset, "action_digest", None)
        if args.robotwin_input == "robotwin_joint_commands_v2":
            args.resume_digest = args.action_digest
        resolve_conditioning(args, dataset)
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if dist_info["distributed"] else None
        shuffle_generator = None
        if args.pause_file is not None:
            # A dedicated seed lets resume rebuild the same epoch's trajectory order.
            shuffle_generator = torch.Generator()
            samples_per_epoch = len(dataset)
            if args.dataset == "robotwin" and not dist_info["distributed"]:
                samples_per_update = args.batch_size * args.gradient_accumulation_steps
                samples_per_epoch -= samples_per_epoch % samples_per_update
                if samples_per_epoch == 0:
                    raise ValueError("The RoboTwin split is smaller than one global batch.")
                if samples_per_epoch < len(dataset):
                    print0(f"[Data] {samples_per_epoch}/{len(dataset)} shuffled trajectories per "
                           "epoch contribute to full optimizer batches.")
            sampler = RandomSampler(dataset, generator=shuffle_generator, num_samples=samples_per_epoch)
        render_cache_root = getattr(args, 'dreamtrue', None) and os.environ.get('MW_RENDER_CACHE')
        if render_cache_root:
            from miniworld.render_cache import RenderCache, collate_windows, cached_render
            if not (args.batch_size == 2 and args.vae_encode_chunk_frames == 8 and
                    args.vae_bf16_channels_last and args.mixed_precision == "bf16" and args.latent_frames == 32):
                raise ValueError("Render cache requires original micro2 VAE precision and grouping")
            dataset.render_cache=RenderCache(render_cache_root,dataset,args.vae_checkpoint)
            cache_counts=[0,0]
            print0(f"[RenderCache] shared={dataset.render_cache.path} micro=2")
        canonical=args.canonical_dir is not None
        if canonical:
            from miniworld.canonical_memory import CanonicalMemory, Packets
            assert args.dreamtrue=="full" and not (surface or use_memory or edges or args.dreamtrue_base)
            assert render_cache_root and vae_device==device and args.df_chunk_size==2
            assert args.canonical_recon>0 and args.canonical_corr>0
            packets=Packets(args.canonical_dir,dataset,"train")
            args.canonical_parents=packets.parents
        window_seed = launch_settings.get("shared_window_seed") if render_cache_root else None
        if window_seed is not None:
            from miniworld.render_cache import WindowSampler
            if shuffle_generator is None or samples_per_epoch != len(dataset):
                raise ValueError("Scheduled renders require a complete single-rank shuffle")
            sampler = WindowSampler(sampler, dataset.episodes, window_seed)
            args.shared_window_seed = window_seed
            print0(f"[Windows] shared crop seed={window_seed}, independent trajectory shuffle")
        dataloader = DataLoader(
            dataset,
            collate_fn=collate_windows if render_cache_root else None,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            drop_last=True,
        )

        vae = load_wan22_vae(args, device=vae_device)
        if args.vae_bf16_channels_last:
            vae.dtype = torch.bfloat16
            vae.model.to(dtype=torch.bfloat16)
        if vae_channels_last:
            torch.nn.utils.convert_conv3d_weight_memory_format(vae.model, torch.channels_last_3d)
        joint_reader = None
        if args.joint_loss_weight:
            from miniworld.joint_supervision import bwm_joint_supervision, latent_joint_loss
            joint_reader = bwm_joint_supervision().load_joint_readout(args.joint_readout_path, device)
            print0(f"[Joint] weight={args.joint_loss_weight} readout={args.joint_readout_path} "
                   f"targets={args.joint_target_root}")
        denoiser = build_denoiser(args).to(device)
        denoiser.net.compact_time_conditioning = args.wm_compact_time_conditioning
        denoiser.net.checkpoint_stride = args.wm_checkpoint_stride
        denoiser.net.chunk_flash_attention = args.wm_chunk_flash_attention
        if args.wm_compile_blocks and not args.dreamtrue:
            for block in denoiser.net.blocks:
                block.compile(dynamic=False)

        if dist_info["distributed"]:
            denoiser = DDP(denoiser, device_ids=[dist_info["local_rank"]], output_device=dist_info["local_rank"])
        target = denoiser.module if hasattr(denoiser, "module") else denoiser
        ema_denoiser = copy.deepcopy(target).requires_grad_(False) if args.ema else None
        optimizer = None if args.dreamtrue else build_optimizer(args, denoiser)
        accumulation = args.gradient_accumulation_steps
        if len(dataloader) == 0 or len(dataloader) % accumulation:
            raise ValueError("The epoch must contain a whole number of optimizer updates.")
        global_batch_size = args.batch_size * int(dist_info["world_size"]) * accumulation
        wandb_run = init_wandb(args, global_batch_size)

        start_epoch, global_step = 0, 0
        resume_position: dict[str, int] = {}
        if args.dreamtrue:
            from miniworld.dreamtrue import attach, encode_render, extend_optimizer, render_timeline
            # DROID initializes the DiT only. Copy VACE blocks after loading it.
            # A step-3000 continuation also restores the original optimizer groups.
            latest = find_latest_checkpoint(args.output_dir) if args.resume else None
            if args.resume and not latest:
                raise FileNotFoundError("No DreamTrue checkpoint to resume")
            if args.dreamtrue_base and args.dreamtrue == "full":
                optimizer = build_optimizer(args, target)
            if args.load_pretrained:
                load_pretrained(args.load_pretrained, target, None, strict=True,
                                robotwin_action_init=args.robotwin_action_init)
            elif not latest:
                start_epoch, global_step = load_pretrained(
                    args.dreamtrue_base, target, None, optimizer, strict=True, resume_position=resume_position, expected_digest=args.resume_digest)
                if global_step != 3000:
                    raise ValueError("Expected the MiniWorld mixed step-3000 base")
            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed(42)
                attach(target.net, args.dreamtrue)
                if canonical:
                    atlas=CanonicalMemory(target.net.vace.patch.out_features).to(device)
                    target.net.vace.atlas=atlas
                if surface:
                    attach_surface(target.net)
                if use_memory:
                    attach_memory(target.net)
                    if args.local_appearance:
                        from miniworld.local_appearance import enable_local,appearance_loss
                        enable_local(target.net.object_memory)
            if args.dreamtrue == "full":
                if args.dreamtrue_base:
                    extend_optimizer(optimizer, target.net.vace, args.lr)
                else:
                    optimizer = build_optimizer(args, target)
                    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
                    assert optimized == {id(p) for p in target.parameters() if p.requires_grad}
                    assert all(p.requires_grad for p in target.net.vace.parameters())
            else:
                optimizer = torch.optim.AdamW([p for p in target.parameters() if p.requires_grad],
                                              lr=args.lr, weight_decay=args.weight_decay, fused=True)
            if latest:
                start_epoch, global_step = load_pretrained(
                    latest, target, None, optimizer, strict=True, resume_position=resume_position, expected_digest=getattr(args, 'resume_digest', None))
            if global_step >= args.max_train_steps:
                return
            if args.wm_compile_blocks:
                for block in [*target.net.blocks, *target.net.vace.blocks]:
                    block.compile(dynamic=False)
            print0(f"[DreamTrue] {args.dreamtrue}, start={global_step}, lr={optimizer.param_groups[0]['lr']}, "
                   f"trainable={sum(p.numel() for p in target.parameters() if p.requires_grad):,}, "
                   f"optimizer tensors={len(optimizer.state)} layers={target.net.vace.layers}")
        elif args.load_pretrained:
            load_pretrained(args.load_pretrained, target, ema_denoiser, strict=args.strict_pretrained,
                            robotwin_action_init=args.robotwin_action_init)
            start_epoch, global_step = 0, 0
        elif args.resume:
            latest = find_latest_checkpoint(args.output_dir)
            if latest:
                start_epoch, global_step = load_pretrained(
                    latest, target, ema_denoiser, optimizer, strict=args.strict_pretrained,
                    resume_position=resume_position, expected_digest=getattr(args, "resume_digest", None),
                )
                if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                    print0(f"[Train] checkpoint already reached {global_step} updates.")
                    return

        dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32
        use_amp = args.mixed_precision == "bf16" and torch.cuda.is_available()
        cond_cfg = ConditioningConfig(use_pose_cond=args.use_pose_cond, use_action_cond=args.use_action_cond,
                                      pose_enc_freq=args.pose_enc_freq)

        def encode_batch(batch):
            videos = batch["videos"].to(vae_device, non_blocking=True)
            poses = batch.get("poses")
            actions = batch.get("actions")
            if poses is not None:
                poses = poses.to(vae_device, non_blocking=True)
            if actions is not None:
                actions = actions.to(vae_device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                video_format = torch.channels_last_3d if vae_channels_last else torch.contiguous_format
                video_for_vae = rearrange(videos, "b t h w c -> b c t h w").contiguous(memory_format=video_format)
                latents = vae_encode(vae, video_for_vae, chunk_frames=args.vae_encode_chunk_frames)
                if vae_channels_last:
                    # Keep the original layout for noise sampled with randn_like.
                    latents = latents.contiguous()
                _, _, t_latent, h_lat, w_lat = latents.shape
                if args.dreamtrue:
                    if render_cache_root:
                        windows=batch["windows"]
                        rgbd, mask=cached_render(vae, windows, vae_device)
                        cond_seq=(render_timeline(latents, mask[:,0]), rgbd, mask)
                        cache_counts[0]+=sum(m is not None for _,_,m in windows)
                        cache_counts[1]+=len(windows)
                    else:
                        render = batch["render"].to(vae_device, non_blocking=True)
                        cond_seq = (render_timeline(latents, render),
                                    *encode_render(vae, render, args.vae_encode_chunk_frames))
                    if surface:
                        cond_seq += (batch["surface_map"].to(vae_device,non_blocking=True),
                                     batch["surface_target"].to(vae_device,non_blocking=True),
                                     ((videos[:,::4]+1)*127.5).round().clamp(0,255).byte())
                    if use_memory:
                        # Independent images in the batch dimension, never concatenate across time.
                        images = batch["appearance"].to(vae_device, non_blocking=True)
                        images = rearrange(images, "b i h w c -> (b i) c 1 h w").contiguous(memory_format=video_format)
                        pair = vae_encode(vae, images).unflatten(0, (-1, 2))
                        cond_seq += (pair, batch["object_weight"].to(vae_device, non_blocking=True),
                                     batch["target_offset"].to(vae_device, non_blocking=True))
                else:
                    cond_seq = build_cond_seq_for_batch(cfg=cond_cfg, poses=poses, actions=actions,
                        t_latent=t_latent, h_lat=h_lat, w_lat=w_lat)
            return latents, cond_seq, video_for_vae

        if surface:
            # Independent decoder; training prefetch continues encoding on the VAE GPU.
            with torch.random.fork_rng(devices=[device]):
                teacher=training_teacher()
                decoder=load_wan22_vae(args,device=device)
                decoder.dtype=torch.bfloat16
                decoder.model.to(dtype=decoder.dtype)
                torch.nn.utils.convert_conv3d_weight_memory_format(decoder.model,torch.channels_last_3d)
            if latest and (args.surface_weight!=launch_settings["surface_weight"] or
                           args.surface_parents!=launch_settings["surface_parents"]):
                raise ValueError("D resume condition mismatch")
        first_update = global_step + 1
        last_log_time, last_log_step = time.time(), global_step
        fixed_inputs: Optional[Dict[str, torch.Tensor]] = None
        batches_seen = resume_position.get("batches_seen", 0)
        # Preserve the position in the epoch permutation across microbatch changes.
        if batches_seen and args.dreamtrue and args.resume:
            seen = resume_position.get("samples_seen")
            if seen is None and launch.is_file() and launch_settings.get("resume_step")==global_step:
                seen = batches_seen * int(launch_settings.get("resume_from_micro_batch", args.batch_size))
            if seen is not None:
                if seen % global_batch_size or seen != (global_step % (len(dataset)//global_batch_size))*global_batch_size:
                    raise ValueError("Checkpoint trajectory cursor disagrees with completed updates")
                batches_seen = seen // args.batch_size
                print0(f"[Resume] epoch={start_epoch} global_step={global_step} samples_seen={seen} skip_microbatches={batches_seen}")
        shuffle_seed = resume_position.get("shuffle_seed")
        if shuffle_generator is not None and shuffle_seed is None:
            if canonical and "paired_shuffle_seed" in launch_settings:
                shuffle_seed = int(launch_settings["paired_shuffle_seed"])
            else:
                shuffle_seed = shuffle_generator.seed()
        if batches_seen and (shuffle_generator is None or batches_seen >= len(dataloader) or batches_seen % accumulation):
            raise ValueError("Resuming a partial epoch requires the original batch size, accumulation and --pause_file")
        for epoch in range(start_epoch, args.max_epochs):
            if shuffle_generator is not None:
                shuffle_generator.manual_seed(shuffle_seed + epoch)
                if window_seed is not None:
                    sampler.epoch = epoch
            elif sampler is not None:
                sampler.set_epoch(epoch)
            denoiser.train()
            skip = batches_seen if epoch == start_epoch else 0
            if window_seed is not None:
                sampler.consumed = skip * args.batch_size
                raw_batches = enumerate(dataloader, start=skip)
                epoch_batches = skip + len(dataloader)
            else:
                raw_batches = islice(enumerate(dataloader), skip, None)
                epoch_batches = len(dataloader)
            if vae_device != device:
                prepared_batches = prefetch_latents(raw_batches, encode_batch,
                                                    encoder_device=vae_device, model_device=device)
            else:
                prepared_batches = ((step, (*encode_batch(batch), batch.get("joint_targets"), batch.get("edge_support"), batch.get("windows") if canonical else None))
                                    for step, batch in raw_batches)
            for step, (latents, cond_seq, video_for_vae, joint_targets, *extra_batch) in prepared_batches:
                if args.paired_seed is not None:
                    import hashlib
                    h=hashlib.sha256()
                    h.update(torch.get_rng_state().numpy().tobytes())
                    h.update(torch.cuda.get_rng_state(device).numpy().tobytes())
                    h.update(latents[:,:,::4,::4,::4].detach().float().cpu().numpy().tobytes())
                    print0(f"[Pair] {global_step} {step} {h.hexdigest()[:20]}")
                # Step count only, so every rank runs the same forward.
                update_step = (step + 1) % accumulation == 0
                log_videos = update_step and args.wandb and args.image_log_every > 0 and (global_step + 1) % args.image_log_every == 0

                if step % accumulation == 0:
                    optimizer.zero_grad(set_to_none=True)
                    update_loss = update_flow = update_joint = update_recon = 0.0
                    if canonical: bank_stats=torch.zeros(3,device=device)
                    if surface:
                        surface_sum=0.
                        surface_probe = SurfaceProbe(target.net) if args.surface_probe and global_step==0 else None
                    probe = GradientProbe(target.net) if args.calibrate_object_recon and global_step == 0 else None
                    if edges:
                        update_edge=used=border=0.
                        calibration = EdgeProbe(target.net) if args.edge_probe and global_step==first_update-1 else None
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                    if args.dreamtrue:
                        if use_memory:
                            cond_seq, rgbd, mask, pair, roi, offset = cond_seq
                            if args.local_appearance:
                                target.net.object_memory.set_render_mask(mask)
                            memory_args = (pair[:, 0], latents, target.df_chunk_size, offset)
                            target.net.object_memory.prepare_training(*memory_args)
                        else:
                            if surface:
                                cond_seq,rgbd,mask,objmap,support,frames=cond_seq
                            else:
                                cond_seq, rgbd, mask = cond_seq
                        target.net.vace.condition(rgbd, mask)
                        if canonical:
                            info,labels=packets.window(extra_batch[1],latents.size(2),global_step,device)
                            atlas.prepare(info,mask,labels,latents)
                        if surface:
                            inject(target.net.vace,objmap)
                    outputs = denoiser(latents, cond_seq, history_len=args.history_len, return_pred=log_videos,
                                       return_clean_mask=joint_reader is not None or edges or surface)
                if joint_reader is not None:
                    flow, x_pred, t_noise, clean_mask = outputs
                    coord, visibility = latent_joint_loss(joint_reader, x_pred, clean_mask, joint_targets)
                    joint = coord + visibility
                    loss = flow + args.joint_loss_weight * joint
                    update_flow = update_flow + flow.detach() / accumulation
                    update_joint = update_joint + joint.detach() / accumulation
                else:
                    if surface:
                        flow,x_pred,_,clean=outputs
                        aux,parts=surface_loss(decoder,teacher,x_pred,clean,support,frames)
                        if surface_probe is not None:
                            surface_probe.add(flow,aux,accumulation)
                            if update_step:
                                args.surface_weight=surface_probe.finish()
                                surface_probe=None
                        loss=flow+(args.surface_weight or 0.)*aux
                        update_flow+=flow.detach()/accumulation
                        surface_sum+=parts/accumulation
                    elif edges:
                        loss,x_pred,t_noise,clean = outputs
                    else:
                        loss, x_pred, t_noise = outputs if log_videos else (outputs, None, None)
                if canonical:
                    rec,corr=atlas.aux
                    bank_stats+=torch.stack([loss.detach(),rec.detach(),corr.detach()])/accumulation
                    loss=loss+args.canonical_recon*rec+args.canonical_corr*corr
                if use_memory:
                    update_flow = update_flow + loss.detach() / accumulation
                    if edges:
                        fn=appearance_loss if args.local_appearance else edge_loss
                        edge,count,hits = fn(vae,x_pred,latents if args.local_appearance else video_for_vae,
                            extra_batch[0].to(device),clean,mask)
                        update_edge+=edge.detach()/accumulation
                        used+=count
                        border+=hits
                        if calibration is not None:
                            calibration.add(loss,edge,accumulation)
                            if update_step:
                                args.edge_weight=calibration.finish()
                                calibration=None
                        # Probe is a disposable dry run. Formal jobs use fixed weight throughout.
                        loss=loss+args.edge_weight*edge
                    if probe:
                        # Separate graphs avoid a second backward through the large video.
                        (loss / accumulation).backward()
                    with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                        if probe:
                            target.net.object_memory.prepare_training(*memory_args)
                        recon = reconstruction_loss(target, pair[:, 1], roi)
                    update_recon = update_recon + recon.detach() / accumulation
                    if probe:
                        probe.collect(recon / accumulation)
                        if update_step:
                            args.object_recon_weight = probe.combine()
                            update_loss = update_loss + args.object_recon_weight * update_recon
                            probe = None
                    else:
                        loss = loss + args.object_recon_weight * recon
                        (loss / accumulation).backward()
                    target.net.object_memory.clear()
                else:
                    (loss / accumulation).backward()
                if canonical:
                    atlas.publish()
                update_loss = update_loss + loss.detach() / accumulation
                if not update_step:
                    continue
                if use_memory and global_step < first_update + 1:
                    mem = target.net.object_memory
                    residual = sum(r.out.weight.grad.float().norm() for r in mem.readers.values())
                    queries = mem.queries.grad.float().norm()
                    refresh = mem.refresh.in_proj_weight.grad.float().norm()
                    print0(f"[ObjectMemory] read_grad={float(residual):.7g} query_grad={float(queries):.7g} "
                           f"dynamic_grad={float(refresh):.7g}")
                    if not residual > 0 or (global_step == first_update and not (queries > 0 and refresh > 0)):
                        raise RuntimeError("Memory path inactive")
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(denoiser.parameters(), args.grad_clip,
                                                  error_if_nonfinite=joint_reader is not None or bool(args.dreamtrue))
                if args.dreamtrue and global_step < first_update + 1:
                    branch = target.net.vace
                    if surface:
                        obj_norm=sum(p.grad.float().norm() for p in branch.surface_encoder.parameters())
                        print0(f"[Surface] projection_grad={float(obj_norm):.7g}")
                        if global_step==first_update and not obj_norm>0:
                            raise RuntimeError("Surface injection inactive")
                    if canonical:
                        grad=atlas.out.weight.grad.float().norm()
                        print0(f"[Canonical] projection_grad={grad:.8g} writes={int(atlas.writes)}")
                        assert int(atlas.writes)>0 and (global_step!=first_update or grad>0)
                    out_norm = sum(p.weight.grad.float().norm() for p in branch.after)
                    ctx_norm = branch.patch.weight.grad.float().norm()
                    print0(f"[DreamTrue] residual_grad={float(out_norm):.6g} projection_grad={float(ctx_norm):.6g}")
                    if not out_norm > 0 or (global_step == first_update and not ctx_norm > 0):
                        raise RuntimeError("Visual branch did not receive gradients")
                optimizer.step()
                if ema_denoiser is not None:
                    update_ema(target, ema_denoiser, args.ema_decay)
                global_step += 1
                if window_seed is not None:
                    # Completed optimizer steps for the asynchronous warm-up worker.
                    cursor = run_dir / "render_cursor"
                    cursor.with_suffix(".tmp").write_text(str(global_step))
                    cursor.with_suffix(".tmp").replace(cursor)
                pause_requested = args.pause_file is not None and args.pause_file.is_file()

                if global_step == first_update or pause_requested or global_step % args.log_every == 0:
                    now = time.time()
                    steps_per_sec = (global_step - last_log_step) / max(now - last_log_time, 1e-6)
                    last_log_time, last_log_step = now, global_step
                    loss_value = float(update_loss)
                    current_lr = float(optimizer.param_groups[0]["lr"])
                    extra = (f" flow_loss={float(update_flow):.6f} joint_loss={float(update_joint):.6f}"
                             if joint_reader is not None else "")
                    if use_memory:
                        extra = (f" flow_loss={float(update_flow):.7f} object_recon={float(update_recon):.7f}"
                                 f" lambda={args.object_recon_weight:.9g}")
                    if surface:
                        gram,feat,pixel,count=surface_sum.tolist()
                        extra=(f" flow_loss={float(update_flow):.7f} gram={gram:.7f} patch={feat:.7f}"
                               f" pixel={pixel:.7f} used={int(count*accumulation)} surface_weight={args.surface_weight:.9g}")
                    if edges:
                        extra+=f" edge={float(update_edge):.7f} used={int(used)} border={int(border)}"
                    if canonical:
                        flow_v,rec_v,corr_v=bank_stats.tolist()
                        extra+=f" flow_loss={flow_v:.7f} reconstruction={rec_v:.7f} correspondence={corr_v:.7f} bank_writes={int(atlas.writes)} views={int((atlas.quality>0).sum())}"
                    if render_cache_root:
                        extra+=f" render_cache_hits={cache_counts[0]}/{cache_counts[1]}"
                    print0(
                        f"[Train] epoch={epoch} step={step} global_step={global_step} "
                        f"loss={loss_value:.6f} lr={current_lr:.2e} speed={steps_per_sec:.5f} step/s{extra} seconds_per_step={1./steps_per_sec:.3f}"
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train/loss": loss_value,
                                "train/lr": current_lr,
                                "train/step_per_sec": steps_per_sec,
                                # Comparable across curriculum stages, unlike
                                # step/s, since each stage uses its own batch size.
                                "train/sample_per_sec": steps_per_sec * global_batch_size,
                                "epoch": int(epoch),
                            },
                            step=global_step,
                        )

                if log_videos and wandb_run is not None:
                    if fixed_inputs is None:
                        fixed_inputs = capture_fixed_inputs(latents, cond_seq, video_for_vae)
                    try:
                        log_train_videos(
                            wandb_run=wandb_run,
                            preview_model=target if ema_denoiser is None else ema_denoiser,
                            vae=vae,
                            args=args,
                            fixed=fixed_inputs,
                            x_pred=x_pred,
                            video_for_vae=video_for_vae,
                            t_noise=t_noise,
                            global_step=global_step,
                            dtype=dtype,
                        )
                    except Exception as exc:  # noqa: BLE001 - never let logging break training
                        print0(f"[W&B] video logging failed at step {global_step} ({exc})")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    finally:
                        if ema_denoiser is None:
                            target.train()

                at_target = args.max_train_steps > 0 and global_step >= args.max_train_steps
                if pause_requested or at_target:
                    prepared_batches.close()
                    epoch_done = step + 1 == epoch_batches
                    next_epoch = epoch + 1 if epoch_done or shuffle_generator is None else epoch
                    checkpoint = save_checkpoint(
                        args=args,
                        model=target,
                        ema_model=ema_denoiser,
                        optimizer=optimizer,
                        epoch=next_epoch,
                        global_step=global_step,
                        batches_seen=step + 1 if next_epoch == epoch else 0,
                        shuffle_seed=shuffle_seed,
                    )
                    if pause_requested:
                        args.pause_file.unlink(missing_ok=True)
                        print0(f"[Pause] step={global_step} checkpoint={checkpoint}")
                        raise SystemExit(75)
                    return

            if args.save_every_epoch > 0 and (epoch + 1) % args.save_every_epoch == 0:
                save_checkpoint(
                    args=args,
                    model=target,
                    ema_model=ema_denoiser,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    global_step=global_step,
                    shuffle_seed=shuffle_seed,
                )
    finally:
        if prepared_batches is not None:
            prepared_batches.close()
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed(bool(dist_info["distributed"]))


if __name__ == "__main__":
    main()


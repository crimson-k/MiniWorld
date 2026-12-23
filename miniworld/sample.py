"""MiniWorld streaming inference entry point."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import torch
import torchvision
from einops import rearrange
from torch.utils.data import DataLoader

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.conditioning.trajectories import SUPPORTED_TRAJECTORIES, build_custom_trajectory, load_init_image
from miniworld.data.droid import LeRobotActionDataset
from miniworld.data.re10k import RealEstate10KDataset
from miniworld.retrieve_clean_latent import DenoiserConfig, build_denoiser_from_mode
from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, print0, vae_encode


SAMPLE_HISTORY_LEN = 1
WM_MODEL_CHOICES = ("B", "L", "0.5B", "1B", "3B")


def write_video(path: str, frames: torch.Tensor, fps: int) -> None:
    """Write ``(T,H,W,C)`` uint8 video through a local temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        torchvision.io.write_video(tmp_path, frames.cpu(), fps=fps)
        target.write_bytes(Path(tmp_path).read_bytes())
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def build_dataset(args: argparse.Namespace):
    """Build an evaluation dataset with deterministic clips."""
    num_raw_frames = 4 * (int(args.total_len) - 1) + 1
    if args.dataset == "robotwin":
        from miniworld.data.robotwin import RoboTwinDataset
        return RoboTwinDataset(args.data_root, args.dataset_metadata_path, args.action_stat_path,
                               (args.resize_h, args.resize_w), max_keep=args.sample_num_videos,
                               joint_target_root=args.joint_target_root)
    if args.dataset == "droid":
        return LeRobotActionDataset(
            root=args.data_root,
            num_frames=num_raw_frames,
            frame_interval=1,
            resize_hw=(args.resize_h, args.resize_w),
            camera_views=args.action_camera_views.split(","),
            action_keys=args.action_keys.split(","),
            action_norm="q01q99",
            randomize=False,
            color_aug=False,
            require_success=getattr(args, "action_require_success", True),
            max_keep=args.sample_num_videos,
        )
    return RealEstate10KDataset(
        dataset_paths=[args.data_root],
        num_frames=num_raw_frames,
        frame_interval=1,
        resize_hw=(args.resize_h, args.resize_w),
        randomize=False,
        color_aug=False,
        filter_cache_dir=args.dataset_filter_cache_dir,
        max_keep=args.sample_num_videos,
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
    else:
        args.use_action_cond = False
        args.use_pose_cond = True
        args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
        args.cond_per_token = True


def resolve_custom_re10k_conditioning(args: argparse.Namespace) -> None:
    """Configure pose conditioning for procedural RE10K trajectories."""
    args.use_action_cond = False
    args.use_pose_cond = True
    args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
    args.cond_per_token = True


def build_denoiser(args: argparse.Namespace):
    """Create a denoiser configured for sampling."""
    cfg_kwargs = vars(args).copy()
    cfg_kwargs.update(
        latent_size=(args.resize_h // args.spatial_downsample, args.resize_w // args.spatial_downsample),
    )
    cfg = DenoiserConfig(**cfg_kwargs)
    return build_denoiser_from_mode(cfg)


def read_checkpoint(path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Read EMA weights when available, otherwise use the saved model weights."""
    ckpt = torch.load(path, map_location="cpu", mmap=True) if os.getenv("MW_EVAL_MMAP") == "1" else torch.load(path, map_location="cpu")
    weights = ckpt.get("ema_model", ckpt.get("model", ckpt))
    if weights is None:
        raise ValueError(f"Checkpoint has neither ema_model nor model: {path}")
    return weights, ckpt.get("meta", {})


def resolve_latent_frames(weights: Dict[str, torch.Tensor], meta: Dict[str, object], args: argparse.Namespace) -> int:
    """Recover the latent window the checkpoint was built with.

    This sizes the RoPE tables, so it is a property of the checkpoint rather
    than a sampling choice. The rollout length is ``--total_len``, and the
    active attention window follows the streaming chunk counts.
    """
    for key in ("latent_frames", "trained_num_frames"):
        frames = int(meta.get(key, 0)) if isinstance(meta, dict) else 0
        if frames > 0:
            return frames
    # Metadata-free checkpoint: read the extent off the RoPE table itself.
    freqs = weights.get("net.feat_rope.freqs_cos")
    tokens_per_frame = (args.resize_h // args.spatial_downsample) * (args.resize_w // args.spatial_downsample)
    if freqs is not None and tokens_per_frame > 0 and freqs.shape[0] % tokens_per_frame == 0:
        return int(freqs.shape[0] // tokens_per_frame)
    raise ValueError(
        "Cannot determine the checkpoint's latent frame count: it has no metadata "
        "and no RoPE table. Re-export it from a MiniWorld training run."
    )


def resolve_wm_model(meta: Dict[str, object], args: argparse.Namespace) -> str:
    """Prefer the model scale recorded in the checkpoint over ``--wm_model``.

    Checkpoints written before this metadata existed fall back to the CLI value,
    where a wrong scale surfaces as a state dict mismatch at load time.
    """
    recorded = str(meta.get("wm_model", "")) if isinstance(meta, dict) else ""
    if recorded not in WM_MODEL_CHOICES:
        return args.wm_model
    if recorded != args.wm_model:
        print0(f"[Checkpoint] wm_model={recorded} from metadata overrides --wm_model {args.wm_model}")
    return recorded


def load_weights(weights: Dict[str, torch.Tensor], denoiser: torch.nn.Module) -> None:
    """Load the selected checkpoint weights into the denoiser."""
    denoiser.load_state_dict(weights, strict=True)
    print0("[Checkpoint] loaded: all keys matched")


def warn_on_timestep_shift_mismatch(meta: Dict[str, object], denoiser: torch.nn.Module) -> None:
    """Warn when sampling uses a different timestep shift than training.

    Checkpoints predating this metadata are skipped.
    """
    trained = float(meta.get("timestep_shift", -1.0)) if isinstance(meta, dict) else -1.0
    if trained <= 0:
        return
    active = float(denoiser.timestep_shift)
    if abs(active - trained) < 1e-4:
        return
    print0(
        f"[Warning] timestep shift mismatch: checkpoint trained with {trained:.4f}, "
        f"sampling with {active:.4f}. Pass --timestep_shift {trained:.4f} to match, "
        "or check that resize_h/resize_w, spatial_downsample and df_chunk_size "
        "are the same as in training."
    )


def summarize_timing(meta: Dict[str, object]) -> Dict[str, float]:
    """Summarize chunk timing metadata produced by streaming inference."""
    timing = meta.get("stream_timing", {}) if isinstance(meta, dict) else {}
    dit_events = [e for e in timing.get("dit_chunk_events", []) if e.get("generated", False)]
    vae_events = [e for e in timing.get("vae_chunk_events", []) if e.get("generated", False)]
    dit_times = [float(e["complete_sec"]) for e in dit_events if "complete_sec" in e]
    total_times = [float(e["end_sec"]) for e in vae_events if "end_sec" in e]
    vae_durations = [float(e["duration_sec"]) for e in vae_events if "duration_sec" in e]

    def mean_interval(values):
        if len(values) <= 1:
            return float("nan")
        return float(np.diff(np.asarray(values, dtype=np.float64)).mean())

    steady_dit = mean_interval(dit_times)
    steady_total = mean_interval(total_times)
    steady_vae = float(np.asarray(vae_durations[1:] or vae_durations, dtype=np.float64).mean()) if vae_durations else float("nan")
    return {
        "first_chunk_latency_total": total_times[0] if total_times else float("nan"),
        "steady_total_chunks_per_sec": 1.0 / steady_total if steady_total > 0 else float("nan"),
        "steady_dit_chunks_per_sec": 1.0 / steady_dit if steady_dit > 0 else float("nan"),
        "steady_vae_chunks_per_sec": 1.0 / steady_vae if steady_vae > 0 else float("nan"),
    }


def iter_custom_re10k_batches(args: argparse.Namespace, device: torch.device) -> Iterator[Dict[str, torch.Tensor]]:
    """Yield batches for image-to-video sampling with procedural camera poses."""
    if args.dataset != "re10k":
        raise ValueError("--custom_camera_trajectory is only supported with --dataset re10k")
    if args.init_image is None:
        raise ValueError("--custom_camera_trajectory requires --init_image")

    image = load_init_image(args.init_image, args.resize_h, args.resize_w)
    videos = image.unsqueeze(0).unsqueeze(0).to(device)  # (B=1, T=1, H, W, C)
    num_raw_pose_frames = 4 * (int(args.total_len) - 1) + 1
    poses = build_custom_trajectory(
        args.custom_camera_trajectory,
        num_frames=num_raw_pose_frames,
        focal_norm=args.trajectory_focal_norm,
        magnitude=args.trajectory_magnitude,
    ).unsqueeze(0).to(device)
    if args.init_pose is not None:
        init_pose = torch.load(args.init_pose, map_location="cpu", weights_only=False)
        if init_pose.dim() == 2:
            init_pose = init_pose[0]
        if init_pose.numel() == 18:
            init_pose = torch.cat([init_pose[:4], init_pose[6:]], dim=0)
        if init_pose.numel() != 16:
            raise ValueError(f"--init_pose must contain a 16D pose or RE10K 18D pose, got {tuple(init_pose.shape)}")
        init_k = init_pose[:4].to(device=device, dtype=poses.dtype)
        base_focal = max(float(args.trajectory_focal_norm), 1e-6)
        scale = poses[..., 0] / base_focal
        poses[..., 0] = init_k[0] * scale
        poses[..., 1] = init_k[1] * scale
        poses[..., 2] = init_k[2]
        poses[..., 3] = init_k[3]
    for _ in range(args.sample_num_videos):
        yield {"videos": videos, "poses": poses, "actions": None}


def parse_args() -> argparse.Namespace:
    """Parse public MiniWorld sampling arguments."""
    parser = argparse.ArgumentParser("Sample MiniWorld")
    parser.add_argument("--dataset", choices=["droid", "re10k", "robotwin"], required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--pose_dir", default=None)
    parser.add_argument("--dataset_filter_cache_dir", default=None)
    parser.add_argument("--dataset_metadata_path", default=None)
    parser.add_argument("--action_stat_path", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--sample_dir", default="samples")
    parser.add_argument("--sample_num_videos", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--robotwin_work_queue", action="store_true", help="Cooperate on one seeded held-out manifest; never replace finished videos.")
    parser.add_argument("--appearance_keys",nargs="+",help="Select training examples by task/episode while preserving the full manifest RNG sequence.")
    parser.add_argument("--appearance_train_pairs",action="store_true",help="Create train-only reconstruction pairs, never benchmark scores.")
    parser.add_argument("--memory_probe", choices=["off","anchor","exclude_arm"])
    parser.add_argument("--episode_subset", type=int, nargs="+", help="Seed-preserving RoboTwin command subset by unique source ID")
    parser.add_argument("--robotwin_shard_index", type=int, default=0)
    parser.add_argument("--robotwin_shard_count", type=int, default=1)

    parser.add_argument(
        "--wm_model",
        choices=list(WM_MODEL_CHOICES),
        default="1B",
        help="Model scale. Ignored when the checkpoint records its own.",
    )
    parser.add_argument("--resize_h", type=int, default=240)
    parser.add_argument("--resize_w", type=int, default=320)
    parser.add_argument("--action_camera_views", default="exterior_image_1_left")
    parser.add_argument("--action_keys", default="cartesian_position,gripper_position")
    parser.add_argument("--action_require_success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pose_enc_freq", type=int, default=15)
    parser.add_argument("--init_image", default=None)
    parser.add_argument("--init_pose", default=None)
    parser.add_argument("--custom_camera_trajectory", choices=SUPPORTED_TRAJECTORIES, default=None)
    parser.add_argument(
        "--trajectory_magnitude",
        type=float,
        default=3.0,
        help="Camera motion scale. The trajectory is spread over --total_len, so "
             "longer rollouts need a proportionally larger value for the same speed.",
    )
    parser.add_argument(
        "--trajectory_focal_norm",
        type=float,
        default=0.5,
        help="Normalized focal length; 0.5 matches typical RealEstate10K intrinsics.",
    )

    # --latent_frames is deliberately absent: it sizes the RoPE tables and is
    # therefore fixed by the checkpoint. Rollout length is --total_len.
    parser.add_argument("--total_len", type=int, default=64)
    parser.add_argument(
        "--history_len",
        type=int,
        default=1,
        help="Clean visual context frames at the start of the rollout; must be > 0.",
    )
    parser.add_argument("--latent_channels", type=int, default=48)
    parser.add_argument("--spatial_downsample", type=int, default=16)
    parser.add_argument("--wm_mlp_ratio", type=float, default=4.0)
    parser.add_argument("--wm_use_qknorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_use_checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wm_adaln_mode", dest="adaln_mode", choices=["adaln_lora", "fully_shared", "per_block"], default="adaln_lora")
    parser.add_argument("--wm_cond_dropout_prob", dest="cond_dropout_prob", type=float, default=0.1)
    parser.add_argument("--df_chunk_size", type=int, default=2)
    parser.add_argument("--df_ardiff_step", type=int, default=5)
    parser.add_argument(
        "--timestep_baseshift",
        type=float,
        default=2.667,
        help="SD3-style timestep shift at 600 tokens/chunk (240x320, chunk_size=2); "
             "scaled by sqrt(chunk_size*H_lat*W_lat/600). Must match training.",
    )
    parser.add_argument(
        "--timestep_shift",
        type=float,
        default=-1.0,
        help="Absolute timestep shift; overrides --timestep_baseshift when > 0.",
    )
    parser.add_argument("--num_sampling_steps", type=int, default=100)
    parser.add_argument("--cfg_scale", type=float, default=2.0)
    parser.add_argument("--cfg_interval_min", type=float, default=0.2)
    parser.add_argument("--cfg_interval_max", type=float, default=1.0)
    parser.add_argument("--stream_inflight_chunks", type=int, default=8)
    parser.add_argument("--stream_max_cache_chunks", type=int, default=24)
    parser.add_argument("--stream_sink_size", type=int, default=1)
    parser.add_argument("--dreamtrue_frames", type=Path)
    parser.add_argument("--pointworld_forecast",type=Path)
    parser.add_argument("--pointworld_mode",choices=("paired","off","fk"),default="paired")
    parser.add_argument("--canonical_dir", type=Path)
    parser.add_argument("--surface_dir", type=Path)
    parser.add_argument("--asset_contours", type=Path)
    parser.add_argument("--appearance_cache_output", type=Path, help="Capture generated frames before H.264 for a separate restoration pass")
    parser.add_argument("--appearance_reference", type=Path, help="Predicted first-pass references; never benchmark GT")
    parser.add_argument("--appearance_method", choices=("rgb","latent","balanced","residual","projected","inverted","transport","paired"))
    parser.add_argument("--appearance_cap", type=float)
    parser.add_argument("--appearance_start", type=int, default=13)
    parser.add_argument("--asset_strength", type=float)
    parser.add_argument("--joint_guidance_strength", type=float, default=0.0)
    parser.add_argument("--joint_guidance_start", type=int, help="One-based denoising round within each chunk")
    parser.add_argument("--joint_readout_path")
    parser.add_argument("--joint_target_root")
    parser.add_argument("--save_fps", type=int, default=8)
    parser.add_argument("--benchmark_stream_timing", action="store_true")
    parser.add_argument("--benchmark_no_save", action="store_true")
    args = parser.parse_args()
    if args.dataset == "robotwin" and not (args.dataset_metadata_path and args.action_stat_path):
        parser.error("RoboTwin requires --dataset_metadata_path and --action_stat_path")
    if (args.joint_guidance_strength != 0.0 or args.joint_guidance_start is not None
            or args.joint_readout_path or args.joint_target_root):
        if (not 0 < args.joint_guidance_strength < float("inf") or args.dataset != "robotwin"
                or (args.resize_w, args.resize_h) != (320, 240)
                or not (args.joint_guidance_start and args.joint_readout_path and args.joint_target_root)):
            parser.error("Joint guidance needs the 320x240 RoboTwin projections, readout, and a positive strength and start round")
    if not 0 <= args.robotwin_shard_index < args.robotwin_shard_count:
        parser.error("The shard index must be in [0, shard count).")
    if args.robotwin_shard_count > 1 and (args.dataset != "robotwin" or args.seed is None):
        parser.error("Sharded sampling requires RoboTwin and an explicit seed.")
    return args


def main() -> None:
    """Run streaming sampling."""
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    joint_reader = None
    if args.joint_guidance_strength:
        from miniworld.joint_supervision import bwm_joint_supervision, guide_joint_step
        joint_reader = bwm_joint_supervision().load_joint_readout(args.joint_readout_path, device)
        print0(f"[Joint] guidance_strength={args.joint_guidance_strength} start={args.joint_guidance_start}")

    use_custom_re10k = args.custom_camera_trajectory is not None
    if use_custom_re10k:
        resolve_custom_re10k_conditioning(args)
        dataloader = iter_custom_re10k_batches(args, device)
    else:
        if args.data_root is None:
            raise ValueError("--data_root is required unless --custom_camera_trajectory is set")
        dataset = build_dataset(args)
        resolve_conditioning(args, dataset)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    vae = load_wan22_vae(args)
    weights, meta = read_checkpoint(args.checkpoint)
    if args.dataset == "robotwin" and (meta.get("robotwin_input") or "robotwin_eef_v1") != dataset.action_type:
        raise ValueError("Checkpoint and dataset use different action types. Check --action_stat_path.")
    if args.dataset == "robotwin" and dataset.commands:
        if args.appearance_train_pairs:
            if not Path(args.sample_dir).name.startswith("train_") or any(r.get("split")!="train" for r in dataset.episodes):
                raise ValueError("Restoration pairs must be made from train split in a train_ directory")
        elif any(r.get("split") != "test" for r in dataset.episodes):
            raise ValueError("Command benchmark requires held-out trajectories")
        if meta.get("action_digest") != dataset.action_digest:
            raise ValueError("Normalization or trajectory version differs from training")
        if args.joint_target_root or args.joint_guidance_strength:
            raise ValueError("Command inference cannot use future measured joint targets")
    args.latent_frames = resolve_latent_frames(weights, meta, args)
    args.wm_model = resolve_wm_model(meta, args)
    print0(f"[Checkpoint] {args.checkpoint}: wm_model={args.wm_model}, latent_frames={args.latent_frames}")
    denoiser = build_denoiser(args).to(device).eval()
    if meta.get("dreamtrue"):
        if (args.dataset != "robotwin" or not args.dreamtrue_frames or args.joint_target_root
                or args.cfg_scale != 1.0 or args.joint_guidance_strength):
            raise ValueError("DreamTrue requires action renders, CFG=1 and no joint targets.")
        from miniworld.dreamtrue import RENDER_CONDITION, attach, encode_render, render_timeline
        if not dataset.commands or meta.get("render_condition") != RENDER_CONDITION:
            raise ValueError("Expected a head-camera render-only Stage I checkpoint")
        dataset.render_root = args.dreamtrue_frames
        attach(denoiser.net, meta["dreamtrue"])
        if meta.get("variant") == "d4":
            from miniworld.d4 import D4Data
            assert args.stream_sink_size==1 and not dataset.num_frames and args.history_len==1
            assert args.df_chunk_size==2 and args.num_sampling_steps==24 and args.df_ardiff_step==6
            physics_source=D4Data(denoiser.net,dataset,device,"test",meta)
        elif meta.get("variant") == "dual_physics":
            from miniworld.d15_data import D15Data
            assert args.stream_sink_size==1 and not dataset.num_frames and args.history_len==1
            assert args.df_chunk_size==2 and args.num_sampling_steps==24 and args.df_ardiff_step==6
            physics_source=D15Data(denoiser.net,dataset,device,"test",meta)
        elif meta.get("variant") == "physx_firstview":
            from miniworld.physx_firstview import FirstViewData
            assert args.stream_sink_size >= 1 and not dataset.num_frames and args.history_len == 1
            physics_source = FirstViewData(denoiser.net,dataset,device,"test",meta)
        elif meta.get("variant") == "physx_transport":
            from miniworld.physx_transport import SurfaceData
            assert args.stream_sink_size >= 1 and not dataset.num_frames and args.history_len == 1
            physics_source = SurfaceData(denoiser.net,dataset,device,"test",meta)
        elif meta.get("physx_version"):
            from miniworld.physics_condition import Physics
            physics_source=Physics(denoiser.net,dataset,device,meta["variant"],"test",meta)
        if meta.get("pointworld_version"):
            from miniworld.pointworld_condition import Forecast, attach as attach_motion, VERSION as pw_version, DIGEST as pw_digest
            if not args.pointworld_forecast or meta["pointworld_version"]!=pw_version or meta["pointworld_data"]!=pw_digest:
                raise ValueError("Missing/mismatched command forecast")
            assert not dataset.num_frames and args.history_len==1 and args.cfg_scale==1.
            motion_source=Forecast(args.pointworld_forecast,dataset,"test",args.pointworld_mode)
            attach_motion(denoiser.net,device,mode=args.pointworld_mode)
        if meta.get("canonical_memory"):
            from miniworld.canonical_memory import CanonicalMemory,Packets,VERSION
            assert meta["canonical_memory"]==VERSION and args.canonical_dir and not dataset.num_frames
            assert args.df_chunk_size==2 and args.num_sampling_steps==24 and args.df_ardiff_step==6
            packets=Packets(args.canonical_dir,dataset,"test")
            assert packets.parents==meta["canonical_parents"]
            atlas=CanonicalMemory(denoiser.net.vace.patch.out_features).to(device)
            denoiser.net.vace.atlas=atlas
        if meta.get("surface_version"):
            from miniworld.surface_condition import VERSION, register_inputs, attach_surface, inject
            if VERSION!=meta["surface_version"] or not args.surface_dir or dataset.num_frames:
                raise ValueError("D needs matching command-only test surfaces and full rollouts")
            register_inputs(dataset,args.surface_dir,"test",meta["surface_parents"])
            attach_surface(denoiser.net)
        if meta.get("object_memory"):
            from miniworld.object_memory import VERSION, attach_memory
            if meta["object_memory"] != VERSION:
                raise ValueError("Unknown object memory checkpoint")
            attach_memory(denoiser.net)
            if meta.get("local_appearance"):
                from miniworld.local_appearance import enable_local
                enable_local(denoiser.net.object_memory)
        denoiser.eval()
    load_weights(weights, denoiser)
    del weights
    if args.memory_probe:
        if not meta.get("object_memory"):
            raise ValueError("Memory probe requires a memory model")
        denoiser.net.object_memory.probe_mode = args.memory_probe
    if args.appearance_keys:
        if not (args.appearance_train_pairs and args.robotwin_work_queue and meta.get("dreamtrue")) or args.episode_subset:
            raise ValueError("Qualified keys are for development-only rendering")
        ordered_keys = [f"{r['task']}/{int(r['source_episode_index'])}" for r in dataset.episodes]
        allowed = {i for i, key in enumerate(ordered_keys) if key in args.appearance_keys}
        if not allowed or len(allowed) != len(args.appearance_keys):
            raise ValueError("Unknown or duplicate development key")
    if args.episode_subset:
        if not args.robotwin_work_queue or not meta.get("dreamtrue"):
            raise ValueError("Subset evaluation requires the seeded DreamTrue work queue")
        selected = set(args.episode_subset)
        ids = [int(r['source_episode_index']) for r in dataset.episodes]
        if not all(ids.count(i)==1 for i in selected):
            raise ValueError("Source IDs must identify unique episodes on this split")
        last_idx=max(i for i,n in enumerate(ids) if n in selected)
    if int(meta.get("trained_num_frames", 0)) > 0:
        denoiser.trained_num_frames = int(meta["trained_num_frames"])
    warn_on_timestep_shift_mismatch(meta, denoiser)

    sample_root = Path(args.sample_dir)
    pred_root = sample_root / "pred"
    pred_root.mkdir(parents=True, exist_ok=True)
    timing_rows = []

    if args.robotwin_work_queue:
        import fcntl
        if (args.dataset != "robotwin" or args.seed is None or args.benchmark_no_save
                or args.robotwin_shard_count != 1 or args.joint_guidance_strength):
            raise ValueError("Shared queue needs seeded unguided RoboTwin evaluation with video output")
        # Training pairs use disjoint manifests. Index 0 in one shard must not lock a different episode.
        lock_file = ".episode_locks" if not args.appearance_train_pairs else ".pairs_"+Path(args.dataset_metadata_path).stem
        queue = (sample_root / lock_file).open("a+b")
        def pending_batches():
            # Infer noise shape and dtype once from this checkpoint's actual first frame.
            # Later completed episodes need neither RGB reads nor action render loading.
            for i, row in enumerate(dataset.episodes):
                f = pred_root / row["task"] / f"episode{int(row['source_episode_index'])}.mp4"
                if args.appearance_keys and i > max(allowed):
                    break
                if args.episode_subset and i>last_idx:
                    break
                missing = args.episode_subset and int(row['source_episode_index']) not in selected
                if args.appearance_keys and i not in allowed:
                    missing = True
                if i and meta.get("dreamtrue") and (missing or f.is_file()):
                    yield None
                else:
                    yield torch.utils.data.default_collate([dataset[i]])
        dataloader = pending_batches()
    for idx, batch in enumerate(dataloader):
        if batch is None and args.robotwin_work_queue:
            count = (dataset.episodes[idx]["raw_length"] - 1) // 4 + 1
            torch.randn(1, c_latent, count, h_lat, w_lat, device=latents.device, dtype=latents.dtype)
            continue
        if idx >= args.sample_num_videos:
            break
        videos = batch["videos"].to(device)
        poses = batch.get("poses")
        actions = batch.get("actions")
        if poses is not None:
            poses = poses.to(device)
        if actions is not None:
            actions = actions.to(device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
            latents = vae_encode(vae, rearrange(videos, "b t h w c -> b c t h w").contiguous())
            _, c_latent, t_latent, h_lat, w_lat = latents.shape
            sample_history_len = args.history_len
            rollout_len = args.total_len
            if args.dataset == "robotwin":
                steps = batch["render"].shape[1]-1 if meta.get("dreamtrue") else actions.shape[1]
                rollout_len = (steps // 4) + 1
                full_latents = latents.new_zeros(latents.shape[0], c_latent, rollout_len, h_lat, w_lat)
                full_latents[:, :, :1] = latents[:, :, :1]
                latents, t_latent = full_latents, rollout_len
            if use_custom_re10k:
                sample_history_len = SAMPLE_HISTORY_LEN
                full_latents = latents.new_zeros(latents.shape[0], c_latent, int(args.total_len), h_lat, w_lat)
                full_latents[:, :, :1] = latents[:, :, :1]
                latents = full_latents
                t_latent = int(args.total_len)
            if meta.get("dreamtrue"):
                cond_seq = render_timeline(latents, batch["render"])
                if args.robotwin_work_queue:
                    assert rollout_len == (dataset.episodes[idx]["raw_length"] - 1) // 4 + 1
            else:
                cond_cfg = ConditioningConfig(args.use_pose_cond, args.use_action_cond, args.pose_enc_freq)
                cond_seq = build_cond_seq_for_batch(
                    cfg=cond_cfg,
                    poses=poses,
                    actions=actions,
                    t_latent=t_latent,
                    h_lat=h_lat,
                    w_lat=w_lat,
                )
            skip = idx % args.robotwin_shard_count != args.robotwin_shard_index
            if args.appearance_keys and idx not in allowed:
                skip = True
            if args.episode_subset and int(batch["source_episode_index"][0]) not in selected:
                skip = True
            if args.robotwin_work_queue and not skip:
                # One advisory lock per manifest index; recheck after taking the lock.
                dest = pred_root / batch["task"][0] / f"episode{int(batch['source_episode_index'][0])}.mp4"
                try:
                    fcntl.lockf(queue, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, idx)
                except BlockingIOError:
                    skip = True
                else:
                    if dest.exists():
                        fcntl.lockf(queue, fcntl.LOCK_UN, 1, idx)
                        skip = True
                    else:
                        started = time.monotonic()
                        print0(f"[Claim] {idx} {dest.name}")
            if skip:
                # Advance the same CUDA RNG draw as the original serial rollout.
                noise_len = min(rollout_len, latents.shape[2], cond_seq.shape[1])
                torch.randn(latents.shape[0], c_latent, noise_len, h_lat, w_lat,
                            device=latents.device, dtype=latents.dtype)
                continue
            if meta.get("dreamtrue"):
                rgbd, mask = encode_render(vae, batch["render"].to(device))
                if meta.get("physx_version"):
                    row=dataset.episodes[idx]
                    tag=row["task"]+"__"+str(row["episode_index"])
                    physics_source.apply(denoiser.net,[tag],[0],rgbd,mask)
                else:
                    denoiser.net.vace.condition(rgbd, mask)
                if meta.get("pointworld_version"):
                    from miniworld.pointworld_condition import key as motion_key
                    values=motion_source.select([motion_key(dataset.episodes[idx])],[0],rollout_len,device)
                    denoiser.net.motion18.condition(values,mask)
                if meta.get("canonical_memory"):
                    r=dataset.episodes[idx]
                    tag=r["task"]+"__"+str(r["episode_index"])
                    atlas.prepare(packets.inputs([tag],[0],rollout_len,device),mask)
                if meta.get("surface_version"):
                    inject(denoiser.net.vace,batch["surface_map"].to(device))
                if args.memory_probe=="exclude_arm" or meta.get("local_appearance"):
                    denoiser.net.object_memory.set_render_mask(mask)
            joint_guidance = None
            if joint_reader is not None:
                targets = {key: value.to(device) for key, value in batch["joint_targets"].items()}
                joint_guidance = partial(guide_joint_step, joint_reader, targets, strength=args.joint_guidance_strength)
            if args.asset_contours:
                from miniworld.asset_guidance import AssetGuide
                ep=int(batch["source_episode_index"][0])
                assert meta.get("dreamtrue") and args.episode_subset and joint_guidance is None and args.asset_strength in (.1,.3)
                joint_guidance=AssetGuide(vae,latents[:,:,:1],mask,args.asset_contours/f"{ep}.npz",args.asset_strength)
            if args.appearance_reference:
                from miniworld.appearance_guidance import AppearanceGuide
                if joint_guidance is not None or not meta.get("dreamtrue") or not args.appearance_method or args.appearance_cap is None:
                    raise ValueError("Appearance guidance requires a separate render-conditioned run")
                row=dataset.episodes[idx]
                key=row["task"]+"__"+str(row["episode_index"])
                joint_guidance=AppearanceGuide(vae,latents[:,:,:1],mask,key,args.appearance_reference,
                                              args.appearance_method,args.appearance_cap,row)
            stream_decoder = StreamingVAEDecoder(vae)
            start = time.perf_counter()
            result = denoiser.generate_eval_latents_streaming(
                latents,
                cond_seq,
                total_len=rollout_len,
                history_len=sample_history_len,
                max_cache_chunks=args.stream_max_cache_chunks,
                inflight_chunks=args.stream_inflight_chunks,
                sink_frames=args.stream_sink_size,
                stream_decoder=stream_decoder,
                collect_stream_timing=args.benchmark_stream_timing,
                joint_guidance=joint_guidance,
                joint_guidance_start=(args.appearance_start if args.appearance_reference else 13 if args.asset_contours else args.joint_guidance_start),
            )
            gen_sec = time.perf_counter() - start
            pred_latents, pred_rgb = result
            if meta.get("variant")=="dual_physics":
                import numpy as np_d15
                body=denoiser.net.dual
                trajectory=torch.cat(body.trace,dim=1)[0].float().cpu().numpy()
                assert trajectory.shape==(4*rollout_len-3,18) and np_d15.isfinite(trajectory).all()
                folder=Path(args.sample_dir)/'physical_states'
                folder.mkdir(exist_ok=True,parents=True)
                with (folder/(tag+'.npz')).open('wb')as f:
                    np_d15.savez(f,state=trajectory,disabled=body.disable_correction,checkpoint=str(args.checkpoint))
            if args.asset_contours or args.appearance_reference:
                joint_guidance.report()

        if args.benchmark_stream_timing:
            row = summarize_timing(denoiser.last_eval_meta)
            row.update({"sample_idx": idx, "gen_sec": gen_sec})
            timing_rows.append(row)

        if not args.benchmark_no_save:
            video = ((pred_rgb[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
            relative = Path(f"sample_{idx:04d}.mp4")
            if args.dataset == "robotwin":
                relative = Path(batch["task"][0]) / f"episode{int(batch['source_episode_index'][0])}.mp4"
            if args.dataset == "robotwin":
                target = pred_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                h, w = video.shape[1:3]
                # Optional reconstruction input. The default rollout and its encoded file stay unchanged.
                if args.appearance_cache_output:
                    import numpy as _np
                    if args.appearance_reference or args.joint_guidance_strength or not meta.get("dreamtrue"):
                        raise ValueError("Only a render-only first pass may export appearance inputs")
                    row = dataset.episodes[idx]
                    raw_path = args.appearance_cache_output / (row["task"]+"__"+str(row["episode_index"])+".npz")
                    raw_path.parent.mkdir(exist_ok=True,parents=True)
                    raw_tmp = raw_path.with_suffix(f".{os.getpid()}.writing")
                    with raw_tmp.open("wb") as fh:
                        _np.savez(fh,bgr=video.cpu().contiguous().numpy()[...,::-1].copy(),
                            latent=pred_latents.detach().to(torch.float16).cpu().numpy(),step=args.checkpoint,
                            episode=row["source_episode_index"],task=row["task"])
                    raw_tmp.replace(raw_path)
                publish = target
                if args.robotwin_work_queue:
                    assert target == dest
                    target = target.with_name(f".{target.stem}.{os.getpid()}.tmp.mp4")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{w}x{h}", "-r", str(args.save_fps), "-i", "pipe:0",
                                "-an", "-threads", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", str(target)],
                               input=video.cpu().contiguous().numpy().tobytes(), check=True)
                if args.robotwin_work_queue:
                    os.link(target, publish)
                    target.unlink()
                    fcntl.lockf(queue, fcntl.LOCK_UN, 1, idx)
                    print0(f"[Elapsed] idx={idx} frames={len(video)} seconds={time.monotonic()-started:.3f}")
            else:
                write_video(os.fspath(pred_root / relative), video, fps=args.save_fps)
            print0(f"[Sample] wrote {relative}")

    if timing_rows:
        timing_path = sample_root / "throughput_timing.jsonl"
        with timing_path.open("w") as fp:
            for row in timing_rows:
                fp.write(json.dumps(row) + "\n")
        print0(f"[Benchmark] wrote {timing_path}")


if __name__ == "__main__":
    main()


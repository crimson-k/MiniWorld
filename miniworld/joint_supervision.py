"""RoboTwin joint supervision on the one-step MiniWorld clean latent."""

from functools import cache
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys

import torch


@cache
def bwm_joint_supervision():
    # These two BWM modules only need PyTorch and NumPy. Load them without
    # initializing BWM's unrelated DiffSynth pipeline in the MiniWorld env.
    package = module_from_spec(ModuleSpec("_miniworld_bwm_joints", loader=None, is_package=True))
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "boundless-world-model" / "wan_video_action")]
    sys.modules[package.__name__] = package
    return import_module(f"{package.__name__}.joint_supervision")


def joint_targets(root, row, frame_indices):
    labels = bwm_joint_supervision().read_joint_targets(root, row["task"], int(row["episode_index"]))
    if labels["xy"].shape != (row["raw_length"], 16, 2):
        raise ValueError(f"Joint projection does not match the RGB frames of {row['video']}")
    return {key: torch.from_numpy(value[frame_indices]) for key, value in labels.items()}


def latent_joint_loss(reader, latent, clean_mask, targets):
    # [B,48,T,15,20] -> skip the first, single-frame latent group.
    # Each remaining group has four RGB frames and 16 dual-arm GT points.
    # MiniWorld may also keep the second group as conditioning context.
    future = (clean_mask[:, 1:] == 0).repeat_interleave(4, dim=1)
    targets = {key: value[:, 1:].to(latent.device, non_blocking=True) for key, value in targets.items()}
    targets["usable"] = targets["usable"] & future.unsqueeze(-1)
    return bwm_joint_supervision().joint_point_loss(reader, latent[:, :, 1:], targets)


def guide_joint_step(reader, targets, current, updated, velocity, sigma, latent_start, *, strength):
    # Stream chunks contain four RGB frames per latent after the seed.
    first_rgb = 1 + 4 * (latent_start - 1)
    last_rgb = first_rgb + 4 * current.shape[2]
    reference = {key: value[:, first_rgb:last_rgb] for key, value in targets.items()}
    # MiniWorld predicts clean-minus-noise velocity. Keep DiT fixed and
    # use the readout gradient to correct the sampler's latent update.
    clean = current.float() + sigma.float() * velocity.float()
    with torch.enable_grad():
        clean.requires_grad_()
        coordinate, visibility = bwm_joint_supervision().joint_point_loss(reader, clean, reference)
        gradient, = torch.autograd.grad(coordinate + visibility, clean)
    rms_dims = (1, 3, 4)
    flow_rms = (updated.float() - current.float()).square().mean(rms_dims, keepdim=True).sqrt()
    grad_rms = gradient.square().mean(rms_dims, keepdim=True).sqrt()
    return (updated.float() - strength * flow_rms * gradient / grad_rms.clamp_min(1e-8)).to(updated.dtype)

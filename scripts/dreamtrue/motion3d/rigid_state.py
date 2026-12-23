"""Explicit MiniWorld body state and rigid point motion. No training hooks.

Use the SAPIEN environment with PointWorld/evaluation on PYTHONPATH, just as
for cache_default_contact. Inputs use the episode's frame zero, the frozen
frame-zero visual features, an asset identifier, and the 14D command stream.
Call once per episode. Do not advance physical time on a denoising iteration.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class BodyState(NamedTuple):
    position: torch.Tensor     # [F,3] body-frame origin in world coordinates, m
    quaternion: torch.Tensor   # [F,4] wxyz
    linear: torch.Tensor       # [F,3] center of mass velocity, m/s
    angular: torch.Tensor      # [F,3] world angular velocity, rad/s
    local_com: torch.Tensor    # [3] center of mass in body coordinates, m

    def point_motion(self, local_xyz):
        """[N,3] body points -> [F,N,3] world positions and velocities.
        No learned residual is added to the rigid transform. This constrains
        point coordinates, not the RGB output of a video model.
        """
        # Use the same quaternion convention as cache_physx_surface.
        r = Rotation.from_quat(self.quaternion[:, [1, 2, 3, 0]].cpu().numpy())
        rot = torch.as_tensor(r.as_matrix(), device=local_xyz.device, dtype=local_xyz.dtype)
        center = self.position.to(local_xyz)[:, None, :]
        xyz = local_xyz @ rot.transpose(-1, -2) + center
        com = (rot @ self.local_com.to(local_xyz))[:, None, :] + center
        omega = self.angular.to(local_xyz)[:, None, :]
        velocity = self.linear.to(local_xyz)[:, None, :] + torch.linalg.cross(omega, xyz - com)
        return xyz, velocity


@lru_cache(maxsize=1)
def _registration():
    from initial_pose_single0 import register, setup_db
    setup_db()
    return register


def predict_body_state(bgr0, first_features, asset, commands):
    """One episode, default-contact CPU PhysX. The solver is not differentiable."""
    from robotwin_contact_calibration import estimate_box, interpolate
    from robotwin_physx import rollout

    if set(first_features) != {'location', 'prob', 'top'} or bgr0.shape != (240, 320, 3):
        raise ValueError('Expected head camera frame zero and its visual features')
    cmd = np.asarray(commands, dtype=np.float64)
    if cmd.ndim != 2 or cmd.shape[1] != 14 or not np.isfinite(cmd).all():
        raise ValueError('Expected finite [F,14] joint and gripper commands')
    pose0, _ = _registration()(bgr0, dict(first_features, identifier=asset))
    boxes = [(h, p) for h, p in estimate_box(bgr0)
             if np.linalg.norm(p[:2] - pose0[:2]) > 1.5 * max(h)]
    result = rollout(asset, cmd, pose0, interpolate(cmd), detail=False,
                     world=dict(warm=24, boxes=boxes))
    pose = torch.from_numpy(result['pose'])
    velocity = torch.from_numpy(result['velocity'])
    return BodyState(pose[:, :3], pose[:, 3:], velocity[:, :3], velocity[:, 3:],
                     torch.as_tensor(result['com']))


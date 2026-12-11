"""LeRobot BWM exports at their original trajectory frame indices."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from decord import VideoReader, cpu
from torch.utils.data import Dataset

from miniworld.data.droid import _apply_norm, build_action_normalizer


class RoboTwinDataset(Dataset):
    def __init__(self, root, metadata, action_stat, resize_hw, *, num_frames=None,
                 randomize=False, color_aug=False, max_keep=None, pad_short=False, joint_target_root=None):
        self.root = Path(root)
        self.resize_hw = resize_hw
        self.num_frames = num_frames
        self.pad_short = pad_short
        self.randomize = randomize
        self.color_aug = color_aug
        self.joint_target_root = joint_target_root
        stats = json.loads(Path(action_stat).read_text())["state_pose"]
        self.d_action = 14
        if any(len(stats[key]) != self.d_action for key in ("p01", "p99")):
            raise ValueError("RoboTwin state_pose stats must describe both 7-D arms.")
        self.normalizer = build_action_normalizer(
            {"action": {"q01": stats["p01"], "q99": stats["p99"]}},
            [(0, self.d_action)],
        )
        episodes = {}
        for line in Path(metadata).read_text().splitlines():
            record = json.loads(line)
            key = (record["task"], int(record["source_episode_index"]))
            if key in episodes and any(record[k] != episodes[key][k] for k in ("video", "action", "raw_length")):
                raise ValueError(f"Mismatched windows for trajectory {key}.")
            episodes[key] = record
        minimum_frames = 5 if pad_short else (num_frames or 5)
        self.episodes = [row for row in episodes.values() if row["raw_length"] >= minimum_frames]
        if max_keep is not None:
            self.episodes = self.episodes[:max_keep]
        if not self.episodes:
            raise ValueError(f"No eligible RoboTwin trajectories in {metadata}.")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        row = self.episodes[index]
        video = VideoReader(str(self.root / row["video"]), ctx=cpu(0), num_threads=1,
                            width=self.resize_hw[1], height=self.resize_hw[0])
        length = len(video)
        frame_count = self.num_frames or (1 + ((length - 1) // 4) * 4)
        if length < frame_count and not self.pad_short:
            raise ValueError(f"{row['video']} has {length} frames; need {frame_count}.")
        start_choices = max(1, length - frame_count + 1)
        start = int(torch.randint(start_choices, ())) if self.randomize else 0
        # Pad a short training example with the last observed image, without rewriting the source.
        frame_ids = np.minimum(np.arange(start, start + frame_count), length - 1)
        video_ids = frame_ids if self.num_frames else frame_ids[:1]
        rgb = torch.from_numpy(video.get_batch(video_ids.tolist()).asnumpy()).float().div_(255)
        if self.color_aug:
            rgb = (rgb + torch.rand(()) * 0.2 - 0.1).clamp_(0, 1)
        rgb = rgb.mul_(2).sub_(1)
        table = pq.read_table(self.root / row["action"], columns=["observation.state"])
        real_actions = min(frame_count, length - start) - 1
        states = np.asarray(table.column("observation.state").slice(start + 1, real_actions).to_pylist(),
                            dtype=np.float32)
        if states.shape != (real_actions, self.d_action):
            raise ValueError(f"{row['action']} has incompatible state rows {states.shape}.")
        if real_actions < frame_count - 1:
            states = np.pad(states, ((0, frame_count - 1 - real_actions), (0, 0)), mode="edge")
        # Absolute state at the target frame conditions each transition.
        actions = _apply_norm(states, *self.normalizer).astype(np.float32)
        item = {"videos": rgb, "actions": torch.from_numpy(actions), "task": row["task"],
                "source_episode_index": int(row["source_episode_index"])}
        if self.joint_target_root is not None:
            from miniworld.joint_supervision import joint_targets
            item["joint_targets"] = joint_targets(self.joint_target_root, row, frame_ids)
        return item

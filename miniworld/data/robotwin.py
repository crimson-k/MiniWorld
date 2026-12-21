"""LeRobot BWM exports at their original trajectory frame indices."""

import json
import hashlib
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
        spec = json.loads(Path(action_stat).read_text())
        self.action_type = spec.get("action_type", "robotwin_eef_v1")
        self.commands = self.action_type == "robotwin_joint_commands_v2"
        self.action_digest = hashlib.sha256(Path(action_stat).read_bytes()).hexdigest()
        if not self.commands and self.action_type not in ("robotwin_joint_commands_v1", "robotwin_eef_v1"):
            raise ValueError(self.action_type)
        self.command_dir = Path(action_stat).parent if self.action_type == "robotwin_joint_commands_v1" else None
        if self.commands and num_frames is not None:
            if self.action_digest != hashlib.sha256((self.root/"stat.json").read_bytes()).hexdigest():
                raise ValueError("Training requires statistics from this dataset")
        stats = spec["joint_command" if self.commands else "state_pose"]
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
            if self.commands != (record.get("action_type") == "robotwin_joint_commands_v2"):
                raise ValueError("RoboTwin manifest and normalization use different action sources")
            if self.commands and num_frames is not None and record.get("split") != "train":
                raise ValueError("A held-out trajectory was included in training")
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
        planned = None
        if isinstance(index, tuple):
            index, planned = index
        row = self.episodes[index]
        memory_train = getattr(self, "object_memory", False)
        if memory_train:
            length = row["raw_length"]
        else:
            video = VideoReader(str(self.root / row["video"]), ctx=cpu(0), num_threads=1,
                                width=self.resize_hw[1], height=self.resize_hw[0])
            length = len(video)
        frame_count = self.num_frames or (1 + ((length - 1) // 4) * 4)
        if length < frame_count and not self.pad_short:
            raise ValueError(f"{row['video']} has {length} frames; need {frame_count}.")
        start_choices = max(1, length - frame_count + 1)
        start = int(torch.randint(start_choices, ())) if self.randomize else 0
        if planned is not None:
            # Keep the worker RNG draw above so color/target draws remain separate.
            if not self.randomize or not 0 <= planned < start_choices:
                raise ValueError((row["video"], planned, start_choices))
            start = planned
        # Pad a short training example with the last observed image, without rewriting the source.
        frame_ids = np.minimum(np.arange(start, start + frame_count), length - 1)
        video_ids = frame_ids if self.num_frames else frame_ids[:1]
        memory = {}
        if getattr(self, "object_memory", False):
            from miniworld.object_memory import reconstruction_target
            other, weight = reconstruction_target(self.root / row["reward"])
            # The whole episode's initial image, even for random late training windows.
            video_ids = np.r_[0, video_ids, other]
        if memory_train:
            # Read each RGB frame once, even when the separate still target
            # precedes the training crop. Restore the exact requested ordering.
            import cv2
            cap = cv2.VideoCapture(str(self.root / row["video"]), cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_N_THREADS, 1])
            try:
                if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != length:
                    raise ValueError(row["video"])
                indices, inverse = np.unique(video_ids, return_inverse=True)
                decoded = np.empty((len(indices), *self.resize_hw, 3), np.uint8)
                cursor = 0
                for j, frame_id in enumerate(indices):
                    while cursor < frame_id:
                        if not cap.grab():
                            raise ValueError(row["video"])
                        cursor += 1
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(row["video"])
                    decoded[j] = frame[:, :, ::-1]
                    cursor += 1
            finally:
                cap.release()
            rgb = torch.from_numpy(decoded[inverse]).float().div_(255)
        else:
            rgb = torch.from_numpy(video.get_batch(video_ids.tolist()).asnumpy()).float().div_(255)
        if self.color_aug:
            rgb = (rgb + torch.rand(()) * 0.2 - 0.1).clamp_(0, 1)
        rgb = rgb.mul_(2).sub_(1)
        if getattr(self, "object_memory", False):
            memory = {"appearance": rgb[[0, -1]], "object_weight": weight,
                      "target_offset": int(other) - int(start)}
            if getattr(self,"edge_supervision",False):
                from miniworld.object_edges import target_support
                memory["edge_support"]=target_support(self.root/row["reward"],frame_ids,start)
            rgb = rgb[1:-1]
        if getattr(self, "render_root", None):
            name = row["task"] + "__" + str(row["episode_index"]) + ".npy"
            if self.commands:
                manifest = (self.render_cache.manifest if getattr(self, 'render_cache', None) is not None
                            else json.loads((Path(self.render_root) / "commands.json").read_text()))
                if manifest["stats"] != self.action_digest or manifest["actions"][name] != hashlib.sha256(
                        (self.root / row["action"]).read_bytes()).hexdigest():
                    raise ValueError(f"Stale render for {name}")
            if getattr(self, "surface_dir", None) is not None:
                if self.surface_spec["rows"][name][1] != manifest["actions"][name]:
                    raise ValueError(f"Stale object condition for {name}")
                guide = np.load(self.surface_dir / name, mmap_mode="r", allow_pickle=False)
                if guide.shape != (length,120,160,6) or guide.dtype != np.uint8:
                    raise ValueError(name)
                memory["surface_map"] = torch.from_numpy(guide[frame_ids])
                if self.num_frames:
                    from miniworld.object_edges import target_support
                    memory["surface_target"] = target_support(self.root/row["reward"], frame_ids, start)[::4]
            if getattr(self, 'render_cache', None) is not None:
                return {**memory, 'videos':rgb, 'window':self.render_cache.window(row,start,frame_ids),
                        'task':row['task'], 'source_episode_index':int(row['source_episode_index'])}
            arr = np.load(Path(self.render_root) / name, mmap_mode="r")
            if arr.shape != (length, 240, 320, 4) or arr.dtype != np.uint8:
                raise ValueError(f"Render/video mismatch for {name}")
            # No numerical actions in a Stage I batch. The action file is hashed
            # only to verify that the cached render matches this trajectory.
            return {**memory, "videos": rgb, "render": torch.from_numpy(arr[frame_ids]),
                    "task": row["task"], "source_episode_index": int(row["source_episode_index"])}
        real_actions = min(frame_count, length - start) - 1
        if self.commands:
            # Each RGB snapshot follows the control at that tick. The first image is given.
            table = pq.read_table(self.root / row["action"], columns=["action"])
            if len(table) != length:
                raise ValueError(f"Control/video length mismatch for {row['video']}")
            states = np.asarray(table.column("action").slice(start+1, real_actions).to_pylist(), dtype=np.float32)
        elif self.command_dir is not None:
            # Same target-frame convention as the original MiniWorld RoboTwin baseline.
            # Both arms in order [drive targets J1..J6 in radians, commanded opening].
            key = row["task"] + "__" + str(row["episode_index"])
            commands = np.load(self.command_dir / (key + ".npy"), allow_pickle=False)
            if commands.shape != (length, 14):
                raise ValueError(f"Joint command trajectory does not match {key}")
            states = commands[start + 1:start + 1 + real_actions]
        else:
            table = pq.read_table(self.root / row["action"], columns=["observation.state"])
            states = np.asarray(table.column("observation.state").slice(start + 1, real_actions).to_pylist(),
                                dtype=np.float32)
        if states.shape != (real_actions, self.d_action):
            raise ValueError(f"{row['action']} has incompatible state rows {states.shape}.")
        if real_actions < frame_count - 1:
            states = np.pad(states, ((0, frame_count - 1 - real_actions), (0, 0)), mode="edge")
        # Absolute action at the target frame conditions each transition.
        if self.commands:
            lo, span, _ = self.normalizer
            actions = (2 * (states-lo) / span - 1).astype(np.float32)
        else:
            actions = _apply_norm(states, *self.normalizer).astype(np.float32)
        item = {"videos": rgb, "actions": torch.from_numpy(actions), "task": row["task"],
                "source_episode_index": int(row["source_episode_index"])}
        if self.joint_target_root is not None:
            from miniworld.joint_supervision import joint_targets
            item["joint_targets"] = joint_targets(self.joint_target_root, row, frame_ids)
        return item

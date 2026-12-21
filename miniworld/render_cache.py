"""Frozen DreamTrue render latents keyed by exact RGB window, shared by B and C."""
import hashlib
import json
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import default_collate

from miniworld.dreamtrue import RENDER_CONDITION, encode_render

FRAMES = 125
SHAPE = (96, 32, 15, 20)


class WindowSampler:
    """Keep each run's trajectory permutation, share only the crop across runs."""
    def __init__(self, sampler, episodes, seed):
        self.sampler = sampler
        self.episodes = episodes
        self.seed = seed
        self.epoch = 0
        self.consumed = 0

    def __len__(self):
        return len(self.sampler) - self.consumed

    def __iter__(self):
        # Send the offset with the index. Persistent workers may outlive an epoch.
        epoch = self.epoch
        from itertools import islice
        # Advance the permutation only, never decode already trained video.
        for i in islice(self.sampler, self.consumed, None):
            row = self.episodes[i]
            key = f"{self.seed}:{epoch}:{row['task']}:{row['episode_index']}"
            n = max(1, row['raw_length'] - FRAMES + 1)
            yield i, random.Random(key).randrange(n)


def publish(path, array):
    # Readers never see partially written arrays. Only the first writer wins.
    with NamedTemporaryFile(dir=path.parent, prefix='.build-') as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass


def signature(path):
    st = path.stat()
    return (str(path.resolve()), st.st_size, st.st_mtime_ns)


class RenderCache:
    def __init__(self, root, dataset, vae_path):
        if dataset.num_frames != FRAMES or not dataset.commands:
            raise ValueError('Cache requires the 125-frame command-only training set')
        self.frames = Path(dataset.render_root)
        self.manifest = json.loads((self.frames / 'commands.json').read_text())
        if self.manifest['stats'] != dataset.action_digest:
            raise ValueError('Wrong action version')
        key = (RENDER_CONDITION, 'bf16_cl_k8_micro2_float32_v1', dataset.action_digest,
               signature(Path(vae_path)), signature(self.frames/'commands.json'))
        self.path = Path(root) / hashlib.sha256(repr(key).encode()).hexdigest()[:20]
        self.path.mkdir(parents=True, exist_ok=True)

    def directory(self, row):
        name = row['task'] + '__' + str(row['episode_index'])
        src = self.frames / (name+'.npy')
        identity = (signature(src), self.manifest['actions'][src.name], row['raw_length'])
        return self.path / (name+'_'+hashlib.sha256(repr(identity).encode()).hexdigest()[:16])

    def raw(self, row, directory):
        src = self.frames / (row['task'] + '__' + str(row['episode_index']) + '.npy')
        arr = np.load(src, mmap_mode='r')
        if arr.shape != (row['raw_length'],240,320,4) or arr.dtype != np.uint8:
            raise ValueError(src)
        directory.mkdir(exist_ok=True)
        masks = directory/'mask.npy'
        if not masks.exists():
            publish(masks, np.packbits(arr[...,3] > 0, axis=-1))
        return arr

    def window(self, row, start, ids):
        d = self.directory(row)
        file = d / f'{start:05}.npy'
        if file.is_file():
            z = np.load(file, allow_pickle=False)
            if z.shape != SHAPE or z.dtype != np.float32:
                raise ValueError(file)
            bits = np.load(d/'mask.npy', mmap_mode='r')[ids]
            mask = np.unpackbits(bits, axis=-1).view(np.bool_)
            return (str(file), torch.from_numpy(z), torch.from_numpy(mask))
        src = self.raw(row,d)
        return (str(file), torch.from_numpy(src[ids]), None)


def collate_windows(rows):
    windows = [r.pop('window') for r in rows]
    batch = default_collate(rows)
    # Preserve arbitrary hit/miss order without copying the full RGBD on hits.
    batch['windows'] = windows
    return batch


def encode_missing(vae, raw):
    # Fixed batch of two for identical convolution shapes, even on a single miss.
    if len(raw) == 1:
        # One missing window: put RGB and replicated depth on the batch axis.
        # VAE samples have independent temporal states. Match the batch-two kernels.
        from miniworld.vae.codec import vae_encode
        v=raw.permute(0,4,1,2,3)
        both=torch.cat((v[:,:3],v[:,3:].expand(-1,3,-1,-1,-1)),0)
        x=both.float().contiguous(memory_format=torch.channels_last_3d)
        z=vae_encode(vae,x.mul_(2./255.).sub_(1.),chunk_frames=8)
        return z.flatten(0,1).unsqueeze(0),v[:,3:]>0
    return encode_render(vae,raw,8)


def cached_render(vae, windows, device):
    codes, masks, misses = [], [], []
    for i, (_, tensor, mask) in enumerate(windows):
        if mask is None:
            codes.append(None)
            masks.append(None)
            misses.append(i)
        else:
            codes.append(tensor.to(device, non_blocking=True))
            masks.append(mask.to(device, non_blocking=True))
    if misses:
        raw = torch.stack([windows[i][1].to(device,non_blocking=True) for i in misses])
        z, m = encode_missing(vae,raw)
        host = z[:len(misses)].float().cpu().numpy()
        for j,i in enumerate(misses):
            codes[i], masks[i] = z[j], m[j,0]
            publish(Path(windows[i][0]),host[j])
    return torch.stack(codes), torch.stack(masks)[:,None]

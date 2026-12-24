"""nnU-Net-style augmentation for one training patch, in torch so it runs on the GPU.

Mirroring, rotation, scaling, noise, blur, brightness, contrast, low resolution and gamma, with probabilities and
ranges close to nnU-Net's defaults. Works on z-scored patches: x (C,X,Y,Z) float, m (1,X,Y,Z) in {0, 1}.
"""
import math

import torch
import torch.nn.functional as F


def _spatial(x, m, rng):
    """Random rotation (up to 30 degrees per axis) and zoom (0.7 to 1.4); outside the patch counts as background."""
    angles = [math.radians(rng.uniform(-30, 30)) if rng.random() < 0.2 else 0.0 for _ in range(3)]
    zoom = rng.uniform(0.7, 1.4) if rng.random() < 0.2 else 1.0
    if not any(angles) and zoom == 1.0:
        return x, m
    R = torch.eye(3)
    for axis, a in enumerate(angles):
        i, j = [k for k in range(3) if k != axis]
        r = torch.eye(3)
        r[i, i] = r[j, j] = math.cos(a)
        r[i, j], r[j, i] = -math.sin(a), math.sin(a)
        R = R @ r
    # grid_sample works in coordinates scaled to [-1, 1] per axis: undo that so rotation is rigid for non-cubic patches
    size = torch.tensor([float(s) for s in reversed(x.shape[1:])])
    theta = torch.cat([(R / zoom) * size[None, :] / size[:, None], torch.zeros(3, 1)], 1)[None].to(x)
    grid = F.affine_grid(theta, (1, 1, *x.shape[1:]), align_corners=False)
    low = x.amin()  # background is the lowest value after z-scoring, not 0
    x = F.grid_sample((x - low)[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0] + low
    m = F.grid_sample(m[None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]
    return x, m


def _blur(x, sigma):
    r = max(1, round(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    x = x[:, None]
    for d in range(3):
        shape, pad = [1, 1, 1, 1, 1], [0] * 6
        shape[2 + d] = -1
        pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.reshape(shape))
    return x[:, 0]


def augment(x, m, rng):
    """One random augmentation of a patch and its mask. rng: numpy Generator."""
    x, m = _spatial(x, m, rng)
    if rng.random() < 0.1:
        x = x + torch.randn_like(x) * math.sqrt(rng.uniform(0, 0.1))
    if rng.random() < 0.2:
        x = _blur(x, rng.uniform(0.5, 1.0))
    if rng.random() < 0.15:
        x = x * rng.uniform(0.75, 1.25)
    if rng.random() < 0.15:
        lo, hi, mean = x.amin(), x.amax(), x.mean()
        x = ((x - mean) * rng.uniform(0.75, 1.25) + mean).clamp(lo, hi)
    if rng.random() < 0.25:
        size = [max(1, int(s * rng.uniform(0.5, 1.0))) for s in x.shape[1:]]
        x = F.interpolate(F.interpolate(x[None], size=size, mode="nearest"), size=x.shape[1:], mode="trilinear")[0]
    if rng.random() < 0.3:
        lo, span = x.amin(), x.amax() - x.amin() + 1e-6
        x = ((x - lo) / span).clamp(0, 1) ** rng.uniform(0.7, 1.5) * span + lo
    dims = [d for d in (1, 2, 3) if rng.random() < 0.5]
    return (x.flip(dims), m.flip(dims)) if dims else (x, m)

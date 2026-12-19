"""Procedural 3D tumor insertion for brain MRI volumes.

Mask labels follow BraTS: 0 background, 1 necrotic core, 2 edema, 3 enhancing tumor.
Whole tumor is mask > 0.
"""
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label

from synth.shapes import layer_masks, load_bank, sample_shape
from synth.texture import load_texture, random_texture


@dataclass
class TumorParams:
    radius_range: tuple = (5, 15)       # semi-axis length in voxels, per axis
    intensity_range: tuple = (0.3, 0.6)  # added intensity, as a fraction of the brain's 99th percentile
    irregularity: float = 0.35          # 0 = smooth ellipsoid, higher = lumpier boundary
    edge_sigma: float = 1.5             # Gaussian blur (voxels) of the blending edge
    brain_threshold: float = 0.05       # brain = voxels above this fraction of the max
    margin: int = 2                     # min distance (voxels) between tumor and brain edge
    channel_gains: tuple = ()           # per-channel intensity multiplier for 4D (C,Z,Y,X) input, e.g. (T1, T1ce, T2, FLAIR)
    brain_ref: object = None            # internal: shared brain-mask source for multi-channel input
    gain: float = 1.0                   # internal: this channel's multiplier
    tumors_per_scan: tuple = (1, 1)     # inclusive range of tumors inserted per scan
    necrosis_fraction: float = 0.5      # necrotic core radius as a fraction of the tumor's; 0 = none
    necrosis_intensity: float = -0.2    # necrotic core change, fraction of the brain's 99th percentile
    edema_extent: float = 0.6           # edema reaches this fraction beyond the tumor radius; 0 = none
    edema_intensity: float = 0.3        # edema change, as a fraction of the tumor's intensity
    shape_bank: str = "default"         # tumor shapes learned from real masks (synth.shapes); "" = noisy ellipsoids
    shape_novelty: float = 0.5          # 0 = a rotated real tumor shape, 1 = all-new shape with real tumors' frequencies
    shape_degrees: tuple = (1, 10)      # frequency band kept (degree 0 = size always kept): (1, 2) = only size/elongation, (3, 10) = only lobes
    novelty_band: tuple = ()            # (lo, hi) SH degrees that shape_novelty renews (others stay real); empty = all (1..10)
    texture_bank: str = ""              # real tumor appearance from synth.texture; "" = flat intensity_range layers
    texture_band: tuple = ()            # (lo, hi) cycles/voxel (0..0.5) of the real texture spectrum kept; empty = all
    texture_strength: float = 1.0       # texture std as a multiple of real tumors' contrast; 0 = real levels, no texture
    avoid_csf: float = 0.0              # bright-CSF scans (T2): brain-intensity percentile above which a voxel is CSF, e.g. 90;
                                        # tumor centres keep half the core radius away from it. 0 = off
    one_hemisphere: bool = False        # keep the tumor core on one side of the midline (axis 0 = left-right, as in BraTS)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)} - {"brain_ref", "gain"}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown tumor params: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def brain_mask(volume, threshold=0.05):
    vmax = volume.max()
    mask = volume > threshold * vmax if vmax > 0 else np.zeros(volume.shape, bool)
    mask = binary_closing(binary_erosion(mask, iterations=2), iterations=2)
    # Keep the largest connected component (drops scanner noise and neck/skull fragments) and fill holes.
    comp, n = label(mask)
    if n > 1:
        mask = comp == (np.bincount(comp.ravel())[1:].argmax() + 1)
    return binary_fill_holes(mask)


NECROSIS, EDEMA, ENHANCING = 1, 2, 3


def insert_tumor(volume, seed, params=None):
    """Insert one or more synthetic tumors. Returns (new_volume, mask), mask is a uint8 label map.

    The input is not modified. The same seed and params always give the same output.
    """
    params = params or TumorParams()
    rng = np.random.default_rng(seed)
    volume = np.nan_to_num(np.asarray(volume, dtype=np.float32))
    if volume.ndim == 4 and params.texture_bank:
        raise ValueError("texture_bank is measured on one channel; use single-channel volumes")
    if volume.ndim == 4:  # (C, Z, Y, X): one tumor geometry, per-channel intensity
        gains = params.channel_gains or (1.0,) * len(volume)
        if len(gains) != len(volume):
            raise ValueError(f"channel_gains has {len(gains)} entries for {len(volume)} channels")
        ref = volume.max(axis=0)  # brain mask from the union of channels
        chans, labels = [], None
        for v, g in zip(volume, gains):
            # Same seed per channel => identical geometry; only the gain differs.
            out, labels = insert_tumor(v, seed, replace(params, channel_gains=(), brain_ref=ref, gain=g))
            chans.append(out)
        return np.stack(chans), labels
    if volume.ndim != 3:
        raise ValueError(f"expected a 3D or 4D volume, got shape {volume.shape}")

    if params.channel_gains:  # single-channel input: the first gain applies (negative = darker tumor, as on native T1)
        params = replace(params, gain=params.channel_gains[0], channel_gains=())
    brain = brain_mask(volume if params.brain_ref is None else params.brain_ref, params.brain_threshold)
    if not brain.any():
        raise ValueError("no brain voxels found; check brain_threshold")
    scale = np.percentile(volume[brain], 99)
    grid = np.ogrid[tuple(slice(0, s) for s in volume.shape)]

    bank = load_bank(params.shape_bank) if params.shape_bank else None
    tex = load_texture(params.texture_bank) if params.texture_bank else None
    tex_rng = np.random.default_rng([seed, 1])  # separate stream: same seed gives the same geometry with or without texture
    normal = np.median(volume[brain])
    tex_delta = np.zeros(volume.shape, np.float32)
    labels = np.zeros(volume.shape, np.uint8)
    delta = np.zeros(volume.shape, np.float32)
    if params.avoid_csf:  # distance (voxels) from each voxel to the nearest CSF, ventricles and sulci alike
        smooth = gaussian_filter(volume, 1.0)
        csf_dist = distance_transform_edt(~(brain & (smooth > np.percentile(smooth[brain], params.avoid_csf))))
    midline = np.nonzero(brain)[0].mean()
    for _ in range(rng.integers(params.tumors_per_scan[0], params.tumors_per_scan[1] + 1)):
        if bank is not None:  # real tumor shape: radius range sets the core's mean radius
            shape_radii = sample_shape(rng, bank, rng.uniform(*params.radius_range), params.shape_novelty,
                                       params.shape_degrees, params.novelty_band)
            reach = shape_radii[1 if params.edema_extent <= 0 else 2].max()
            core_reach = shape_radii[1].max()
        else:
            radii = rng.uniform(*params.radius_range, size=3)
            reach = core_reach = radii.max()

        # Centre must sit inside the brain, at least the tumor's reach away from its edge.
        inner = binary_erosion(brain, iterations=int(np.ceil(reach)) + params.margin)
        allowed = inner if inner.any() else brain
        place = allowed.copy()
        if params.avoid_csf:
            place &= csf_dist >= core_reach / 2
        if params.one_hemisphere:
            place &= np.abs(grid[0] - midline) >= core_reach
        candidates = np.argwhere(place if place.any() else allowed)  # fall back rather than fail on small brains
        centre = candidates[rng.integers(len(candidates))]

        if bank is not None:
            nec, core, whole = layer_masks(volume.shape, centre, shape_radii)
            tumor = core & brain
            necrosis = tumor & nec & (params.necrosis_fraction > 0)
            edema = whole & brain & ~tumor if params.edema_extent > 0 else np.zeros_like(tumor)
        else:
            # Ellipsoid distance field (1 at the tumor surface), perturbed by smooth noise for an irregular boundary.
            dist = sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii))
            noise = gaussian_filter(rng.standard_normal(volume.shape).astype(np.float32), sigma=radii.mean() / 2)
            dist = dist + params.irregularity * noise / (np.abs(noise).max() + 1e-8)
            tumor = (dist <= 1.0) & brain
            necrosis = tumor & (dist <= params.necrosis_fraction ** 2) & (params.necrosis_fraction > 0)
            edema = (dist <= (1 + params.edema_extent) ** 2) & brain & ~tumor if params.edema_extent > 0 else np.zeros_like(tumor)
        intensity = rng.uniform(*params.intensity_range) * scale

        lab = np.zeros(volume.shape, np.uint8)
        lab[edema], lab[tumor], lab[necrosis] = EDEMA, ENHANCING, NECROSIS
        # Earlier tumors keep their labels, except that a core label replaces another tumor's edema.
        write = (lab > 0) & ((labels == 0) | ((labels == EDEMA) & (lab != EDEMA)))
        labels[write] = lab[write]

        if tex is None:
            delta[edema] += params.edema_intensity * intensity
            delta[tumor & ~necrosis] += intensity
            delta[necrosis] += params.necrosis_intensity * scale
        else:  # real level per layer (replaces the tissue) plus a real-spectrum texture, kept sharp (not blurred)
            box = tuple(slice(a.min(), a.max() + 1) for a in np.nonzero(tumor | edema))
            field = np.zeros(volume.shape, np.float32)
            field[box] = random_texture(tex_rng, volume[box].shape, tex, params.texture_band)
            for i, layer in enumerate((necrosis, edema, tumor & ~necrosis)):
                delta[layer] = normal + np.nan_to_num(tex["shift"][i]) * scale - volume[layer]
                tex_delta[layer] = params.texture_strength * np.nan_to_num(tex["contrast"][i]) * scale * field[layer]

    # Blur the change so tumors blend into surrounding tissue instead of having hard edges.
    gain = 1.0 if tex is not None else params.gain  # real levels already carry their sign
    out = volume + (gain * gaussian_filter(delta, sigma=params.edge_sigma) + tex_delta) * brain
    return np.clip(out, 0, None).astype(np.float32), labels

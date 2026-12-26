import numpy as np
import nibabel as nib

from synth.generate import main
from synth.tumor import TumorParams, insert_tumor


def phantom(shape=(64, 64, 64)):
    """Ellipsoidal 'brain' with mild texture, zeros outside."""
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    dist = sum(((g - s / 2) / (s * 0.4)) ** 2 for g, s in zip(grid, shape))
    rng = np.random.default_rng(0)
    return np.where(dist <= 1, 100 + 5 * rng.standard_normal(shape), 0).astype(np.float32)


def test_shape_and_nonempty_mask():
    vol = phantom()
    out, mask = insert_tumor(vol, seed=1)
    assert out.shape == vol.shape and mask.shape == vol.shape
    assert set(np.unique(mask)) == {0, 1, 2, 3}  # background, necrosis, edema, enhancing
    assert out[mask == 3].mean() > vol[mask == 3].mean()  # enhancing tumor brightens tissue
    assert np.all(out[vol == 0] == 0)  # nothing added outside the brain


def test_multiple_tumors_and_no_substructures():
    vol = phantom()
    one = insert_tumor(vol, seed=2, params=TumorParams(radius_range=(4, 6)))[1]
    many = insert_tumor(vol, seed=2, params=TumorParams(radius_range=(4, 6), tumors_per_scan=(4, 4)))[1]
    assert (many > 0).sum() > (one > 0).sum()
    plain = insert_tumor(vol, seed=2, params=TumorParams(necrosis_fraction=0, edema_extent=0))[1]
    assert set(np.unique(plain)) == {0, 3}


def test_same_seed_same_output():
    vol = phantom()
    a = insert_tumor(vol, seed=7)
    b = insert_tumor(vol, seed=7)
    c = insert_tumor(vol, seed=8)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])


def test_input_not_modified():
    vol = phantom()
    before = vol.copy()
    insert_tumor(vol, seed=3, params=TumorParams(radius_range=(4, 8)))
    assert np.array_equal(vol, before)


def test_cli_writes_volumes_and_masks(tmp_path):
    src = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image(phantom((40, 40, 40)), np.eye(4)), src)
    main(["--input", str(src), "--n", "2", "--out", str(tmp_path / "out"), "--seed", "5"])
    files = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert files == ["t1_synth000_img.nii.gz", "t1_synth000_mask.nii.gz", "t1_synth001_img.nii.gz", "t1_synth001_mask.nii.gz"]
    assert nib.load(tmp_path / "out" / "t1_synth000_mask.nii.gz").get_fdata().sum() > 0


def test_multichannel_shares_geometry():
    vol = phantom()
    four = np.stack([vol, vol * 0.5, vol * 2, vol])
    out, mask = insert_tumor(four, seed=4, params=TumorParams(channel_gains=(1, 1.5, 0.5, 2)))
    assert out.shape == four.shape and mask.shape == vol.shape
    single_mask = insert_tumor(vol, seed=4)[1]
    assert np.array_equal(mask, single_mask)  # same geometry as the single-channel run
    change = out - four
    assert change[3][mask == 3].mean() > change[2][mask == 3].mean()  # larger gain, larger change


def test_brain_mask_drops_stray_fragment():
    vol = phantom()
    vol[2:8, 2:8, 2:8] = 100  # detached bright blob outside the brain
    from synth.tumor import brain_mask
    assert not brain_mask(vol)[4, 4, 4]


def test_train_and_audit_smoke(tmp_path):
    """End-to-end on phantoms: generate 'real' and 'synthetic' cases, train 1 epoch, run the audit."""
    from synth import audit, train
    for name, seed in (("real", 100), ("synth", 0)):
        for k in range(6):
            src = tmp_path / f"{name}{k}.nii.gz"
            four = np.moveaxis(np.stack([phantom((32, 32, 32))] * 2), 0, -1)
            nib.save(nib.Nifti1Image(four, np.eye(4)), src)
            main(["--input", str(src), "--n", "1", "--out", str(tmp_path / name), "--seed", str(seed + k)])
    # generate wrote <name>k_synth000_*; train/audit only need the *_img / *_mask pattern
    real, synth = train.load_pairs(tmp_path / "real"), train.load_pairs(tmp_path / "synth")
    pc = []
    d, h, e = train.run(real, synth, 1.0, True, seed=0, epochs=1, size=(32, 32, 32), device="cpu", per_case=pc)
    assert 0 <= d <= 1 and 0 <= e <= 1
    assert len(pc) == 1 and np.isclose(np.mean(pc), d)  # 6 real cases -> 1 test case
    assert 0 <= audit.audit(real, synth) <= 1


def test_prepare_brats(tmp_path):
    from synth.prepare_brats import prepare
    case = tmp_path / "brats" / "BraTS2021_00000"
    case.mkdir(parents=True)
    for name in ("t1", "t1ce", "t2", "flair"):
        nib.save(nib.Nifti1Image(phantom((16, 16, 16)), np.eye(4)), case / f"BraTS2021_00000_{name}.nii.gz")
    nib.save(nib.Nifti1Image(np.ones((16, 16, 16), np.uint8), np.eye(4)), case / "BraTS2021_00000_seg.nii.gz")
    assert prepare(tmp_path / "brats", tmp_path / "real") == 1
    assert nib.load(tmp_path / "real" / "BraTS2021_00000_img.nii.gz").shape == (16, 16, 16, 4)
    assert (tmp_path / "real" / "BraTS2021_00000_mask.nii.gz").exists()


def test_register_to_reference_and_single_channel_flow(tmp_path):
    from scipy.ndimage import shift
    from synth import train
    from synth.prepare_ixi import register_to_reference
    ref = nib.Nifti1Image(phantom((48, 48, 48)), np.eye(4))
    moving = shift(phantom((48, 48, 48)), (3, -2, 2), order=1)  # same brain, offset
    nib.save(nib.Nifti1Image(moving, np.eye(4)), tmp_path / "m.nii.gz")
    out = register_to_reference(tmp_path / "m.nii.gz", ref, tmp_path / "o.nii.gz")
    assert out.shape == (48, 48, 48)
    ref_d = ref.get_fdata()
    assert np.corrcoef(out.ravel(), ref_d.ravel())[0, 1] > np.corrcoef(moving.ravel(), ref_d.ravel())[0, 1]
    # a 3D (single-channel) file loads as (1, X, Y, Z)
    main(["--input", str(tmp_path / "o.nii.gz"), "--n", "1", "--out", str(tmp_path / "s"), "--seed", "1"])
    pair = (tmp_path / "s" / "o_synth000_img.nii.gz", tmp_path / "s" / "o_synth000_mask.nii.gz")
    x, m = train.load(pair, (32, 32, 32))
    assert x.shape == (1, 32, 32, 32) and m.shape == (1, 32, 32, 32)


def test_negative_gain_darkens_single_channel_tumor():
    vol = phantom()
    out, mask = insert_tumor(vol, seed=3, params=TumorParams(channel_gains=(-0.5,)))
    core = mask == 3
    assert out[core].mean() < vol[core].mean()
    assert mask.sum() > 0


def test_autotune_smoke(tmp_path):
    """2 trials on phantoms: runs end to end, writes results and a YAML that TumorParams accepts."""
    import yaml
    from synth import autotune, train
    (tmp_path / "healthy").mkdir()
    nib.save(nib.Nifti1Image(phantom((32, 32, 32)), np.eye(4)), tmp_path / "healthy" / "h.nii.gz")
    (tmp_path / "real").mkdir()
    for k in range(12):
        v = phantom((32, 32, 32))
        out, mask = insert_tumor(v, seed=k, params=TumorParams(radius_range=(3, 5)))
        nib.save(nib.Nifti1Image(out[..., None], np.eye(4)), tmp_path / "real" / f"c{k:02d}_img.nii.gz")
        nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / "real" / f"c{k:02d}_mask.nii.gz")
    r = autotune.tune(train.load_pairs(tmp_path / "real"), [tmp_path / "healthy" / "h.nii.gz"], 1.0, trials=2, epochs=1,
                      n_synth=2, size=(32, 32, 32), device="cpu", out=tmp_path / "at")
    assert len(r["trials"]) == 2 and 0 <= r["test_dice_best_params"] <= 1
    TumorParams.from_dict(yaml.safe_load((tmp_path / "at" / "best_tumor.yaml").read_text()))


def test_shape_bank_round_trip(tmp_path):
    """A bank fitted from masks reproduces their irregular shape; the ellipsoid mode still works."""
    from synth.shapes import fit_bank, radial_maps, sh_basis
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    blob = gaussian_filter(rng.standard_normal((48, 48, 48)), 4)
    grid = np.ogrid[:48, :48, :48]
    lumpy = (sum((g - 24.0) ** 2 for g in grid) ** 0.5 + 60 * blob) < 14
    mask = np.where(lumpy, 3, 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / "a_mask.nii.gz")
    radii, dirs = radial_maps(mask)
    assert radii[1].std() / radii[1].mean() > 0.05  # not a sphere
    fit = sh_basis(dirs) @ np.linalg.lstsq(sh_basis(dirs), radii[1], rcond=None)[0]
    assert np.abs(fit - radii[1]).mean() < 0.15 * radii[1].mean()
    coefs, _ = fit_bank([tmp_path / "a_mask.nii.gz"])
    np.savez(tmp_path / "bank.npz", coefs=coefs)
    vol = phantom()
    out, m = insert_tumor(vol, seed=1, params=TumorParams(shape_bank=str(tmp_path / "bank.npz"), radius_range=(6, 8)))
    assert (m == 3).sum() > 0 and out[m == 3].mean() > vol[m == 3].mean()
    old = insert_tumor(vol, seed=1, params=TumorParams(shape_bank=""))[1]
    assert set(np.unique(old)) == {0, 1, 2, 3}


def test_freq_demo_scores():
    from synth.freq_demo import replicate, spectrum_similarity
    from synth.shapes import load_bank
    bank = load_bank("default").astype(np.float64)
    rng = np.random.default_rng(0)
    assert np.allclose(replicate(bank[0], bank, 0.0, rng), bank[0])  # novelty 0 = the real tumor
    assert abs(spectrum_similarity(bank[0], bank[0]) - 1) < 1e-9
    assert 0 < spectrum_similarity(bank[0], replicate(bank[0], bank, 1.0, rng)) < 1


def test_novelty_band_renews_only_that_band():
    from synth.shapes import degree_of_coef, load_bank, renew
    bank = load_bank("default").astype(np.float64)
    deg = degree_of_coef(int(np.sqrt(bank.shape[2])) - 1)
    new = renew(bank[0], bank, 1.0, np.random.default_rng(0), band=(4, 6))
    inside = (deg >= 4) & (deg <= 6)
    assert np.array_equal(new[:, ~inside], bank[0][:, ~inside])
    assert not np.allclose(new[:, inside], bank[0][:, inside])


def test_texture_bank_sets_real_levels_and_band(tmp_path):
    """Fit appearance from 'real' tumors that are darker than tissue, then insert with it."""
    from synth.texture import fit_texture, load_texture, radial_k, random_texture
    pairs = []
    for k in range(3):
        v = phantom((40, 40, 40))
        out, mask = insert_tumor(v, seed=k, params=TumorParams(radius_range=(5, 7), channel_gains=(-0.5,)))
        mask[mask == 3] = 4  # BraTS 2021 enhancing label
        nib.save(nib.Nifti1Image(out, np.eye(4)), tmp_path / f"c{k}_img.nii.gz")
        nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / f"c{k}_mask.nii.gz")
        pairs.append((tmp_path / f"c{k}_img.nii.gz", tmp_path / f"c{k}_mask.nii.gz"))
    bank = fit_texture(pairs)
    assert bank["shift"][2] < 0 and abs(bank["power"].sum() - 1) < 1e-6
    np.savez(tmp_path / "tex.npz", **bank)
    vol = phantom()
    p = TumorParams(texture_bank=str(tmp_path / "tex.npz"), radius_range=(6, 8))
    out, mask = insert_tumor(vol, seed=1, params=p)
    assert out[mask == 3].mean() < vol[mask == 3].mean()  # real tumors were darker, so synthetic ones are too
    assert np.array_equal(mask, insert_tumor(vol, seed=1, params=TumorParams(radius_range=(6, 8)))[1])  # texture does not change the geometry
    tex = load_texture(tmp_path / "tex.npz")
    tex["power"] = np.ones_like(tex["power"])  # flat spectrum, so both bands have power
    k = radial_k((32, 32, 32))
    for band in ((0.0, 0.1), (0.3, 0.5)):
        f = np.abs(np.fft.rfftn(random_texture(np.random.default_rng(0), (32, 32, 32), tex, band))) ** 2
        assert f[(k < band[0]) | (k > band[1])].sum() < 1e-6 * f.sum()


def test_train_patch_and_pretrain_smoke(tmp_path):
    from synth import train
    for name, seed in (("real", 100), ("synth", 0)):
        for k in range(5):
            src = tmp_path / f"{name}{k}.nii.gz"
            nib.save(nib.Nifti1Image(phantom((32, 32, 32)), np.eye(4)), src)
            main(["--input", str(src), "--n", "1", "--out", str(tmp_path / name), "--seed", str(seed + k)])
    real, synth = train.load_pairs(tmp_path / "real"), train.load_pairs(tmp_path / "synth")
    for arm in ("pretrain", "mix"):
        d, h, e = train.run(real, synth, 1.0, arm, seed=0, epochs=1, size=(32, 32, 32), device="cpu", patch=(16, 16, 16), steps=2)
        assert 0 <= d <= 1 and 0 <= e <= 1


def test_shape_degrees_band():
    """Low band (size/elongation) gives smoother boundaries than the high band (lobes)."""
    from synth.shapes import load_bank, sample_shape
    bank = load_bank("default")
    rough = lambda d: np.mean([np.abs(np.diff(sample_shape(np.random.default_rng(s), bank, 10, 0.5, d)[1], axis=1)).mean()
                               for s in range(8)])
    assert rough((1, 2)) < rough((3, 10))
    vol = phantom()
    assert insert_tumor(vol, seed=0, params=TumorParams(shape_degrees=(3, 10)))[1].any()


def test_placement_avoids_csf_and_midline():
    """Centres stay out of bright CSF and keep the core on one side of the midline."""
    vol = phantom((64, 64, 64))
    vol[28:36, 20:44, 20:44] = 300  # bright 'ventricle' slab straddling the midline (axis 0 centre = 32)
    for k in range(4):
        mask = insert_tumor(vol, seed=k, params=TumorParams(radius_range=(4, 5), edema_extent=0, necrosis_fraction=0,
                                                            avoid_csf=90, one_hemisphere=True))[1]
        z = np.nonzero(mask)[0]
        assert mask.any() and (z.max() < 32 or z.min() > 31)  # core never crosses the midline
        assert mask[28:36, 20:44, 20:44].sum() < 0.15 * (mask > 0).sum()  # may touch the CSF, not sit in it


def test_carvemix_pastes_real_tumor_into_healthy():
    from synth.carvemix import carvemix
    healthy = phantom()
    donor, dmask = insert_tumor(phantom() * 2, seed=0, params=TumorParams(radius_range=(6, 8)))
    out, mask = carvemix(healthy, donor, dmask, np.random.default_rng(0))
    roi = out != healthy
    assert mask.any() and set(np.unique(mask)) <= set(np.unique(dmask))
    assert (mask > 0).sum() <= (dmask > 0).sum() and roi[mask > 0].mean() > 0.9  # labels only where tissue was pasted
    assert abs(np.median(out[mask > 0]) - np.median(donor[mask > 0]) / 2) < 0.2 * np.median(out[mask > 0])  # rescaled to the healthy brain


def test_blend_paste_feathers_real_tumor_into_healthy():
    from synth.carvemix import blend_paste
    healthy = phantom()
    donor, dmask = insert_tumor(phantom() * 2, seed=0, params=TumorParams(radius_range=(6, 8)))
    out, mask = blend_paste(healthy, donor, dmask, sigma=2)
    assert np.array_equal(mask > 0, dmask > 0)  # whole tumor, no margin
    changed = np.abs(out - healthy) > 1e-3
    assert changed[mask > 0].mean() > 0.9 and (changed & (mask == 0)).any()  # feathered just outside the tumor
    far = np.ones_like(changed); far[tuple(slice(max(i.min() - 10, 0), i.max() + 10) for i in np.nonzero(mask))] = False
    assert not changed[far].any()  # untouched away from it


def test_occlude_regions():
    import torch
    from synth.occlusion import occlude
    x = torch.from_numpy(phantom((32, 32, 32)))[None]
    m = torch.zeros(1, 32, 32, 32); m[0, 12:20, 12:20, 12:20] = 1
    med = x[0][x[0] > 0].median()
    assert torch.equal(occlude(x, m, "none"), x)
    t = occlude(x, m, "tumor"); assert torch.all(t[0, 12:20, 12:20, 12:20] == med)
    e = occlude(x, m, "edge", 2); assert torch.all(e[0, 15:17, 15:17, 15:17] == x[0, 15:17, 15:17, 15:17]) and torch.all(e[0, 12, 12:20, 12:20] == med)
    s = occlude(x, m, "surround", 2); assert torch.equal(s[0, 12:20, 12:20, 12:20], x[0, 12:20, 12:20, 12:20]) and s[0, 4, 16, 16] == med


def test_augment_keeps_image_and_mask_aligned():
    import torch
    from synth.augment import augment
    m = torch.zeros(1, 32, 24, 40); m[0, 10:22, 6:14, 12:30] = 1
    for s in range(30):
        x, y = augment(m * 5 - 1, m, np.random.default_rng(s))  # the image is the mask, so they must still match
        assert x.shape == y.shape == m.shape and set(y.unique().tolist()) <= {0.0, 1.0} and torch.isfinite(x).all()
        assert y.sum() == 0 or x[y > 0].mean() > x[y == 0].mean() + 2


def test_rotation_is_rigid_on_non_cubic_patches():
    import torch
    from synth.augment import _spatial

    class Turn:  # 30 degrees in the plane of the last two axes, no zoom
        draws = iter([1, 1, 0, 1]); random = lambda self: next(self.draws); uniform = lambda self, a, b: b
    m = torch.zeros(1, 20, 60, 40); m[0, 5:15, 20:40, 15:25] = 1
    y = _spatial(m, m, Turn())[1]
    assert abs(y.sum() / m.sum() - 1) < 0.05
    w, v = np.linalg.eigh(np.cov(np.argwhere(y[0].numpy() > 0)[:, 1:].T))
    assert abs(np.degrees(np.arccos(abs(v[0, 1]))) - 30) < 3  # the long side turned by 30 degrees
    assert abs(np.sqrt(w[1] / w[0]) - 2) < 0.15  # still a 2:1 box


def test_prepare_brats_exclude_drops_used_and_renamed_cases(tmp_path):
    from synth.prepare_brats import prepare
    for k, name in enumerate(["A1", "A2", "B1", "B2", "B3"]):
        case = tmp_path / "brats" / name; case.mkdir(parents=True)
        seg = np.zeros((8, 8, 8), np.uint8); seg[: 1 if name == "B1" else k + 1] = 1  # B1 is A1 under another name
        nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), case / f"{name}_t2.nii.gz")
        nib.save(nib.Nifti1Image(seg, np.eye(4)), case / f"{name}_seg.nii.gz")
    for name, ext in (("C1", "t2"), ("C2", "seg")):  # one file missing: skipped, not a crash
        (tmp_path / "brats" / name).mkdir()
        nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), tmp_path / "brats" / name / f"{name}_{ext}.nii.gz")
    assert prepare(tmp_path / "brats", tmp_path / "real", ["t2"], 2) == 2
    assert prepare(tmp_path / "brats", tmp_path / "test", ["t2"], 10, exclude=tmp_path / "real") == 2
    assert sorted(p.name for p in (tmp_path / "test").glob("*_img*")) == ["B2_img.nii.gz", "B3_img.nii.gz"]


def test_pilot_end_to_end(tmp_path, monkeypatch):
    """Pasted tumors come only from the run's own cases, the pilot resumes, and the summary recovers a known gain."""
    import json
    import pytest
    from synth import carvemix, pilot, train
    for folder, n, off in (("real", 10, 0), ("test", 2, 50)):
        (tmp_path / folder).mkdir()
        for k in range(n):
            out, mask = insert_tumor(phantom((32, 32, 32)), seed=k + off, params=TumorParams(radius_range=(3, 5)))
            nib.save(nib.Nifti1Image(out, np.eye(4)), tmp_path / folder / f"{folder}{k}_img.nii.gz")
            nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / folder / f"{folder}{k}_mask.nii.gz")
    (tmp_path / "healthy").mkdir()
    nib.save(nib.Nifti1Image(phantom((32, 32, 32)), np.eye(4)), tmp_path / "healthy" / "h.nii.gz")
    used, paste = [], carvemix.blend_paste
    monkeypatch.setattr(carvemix, "blend_paste", lambda h, i, m, s: used.append(m.tobytes()) or paste(h, i, m, s))
    for s in (0, 1):
        used.clear()
        carvemix.main(["--real", str(tmp_path / "real"), "--healthy", str(tmp_path / "healthy"), "--n", "6", "--seed", str(s), "--blend", "2",
                       "--out", str(tmp_path / "synth" / "blend" / f"seed{s}"), "--donor-fraction", "0.25", "--donor-seed", str(s)])
        own = train.train_subset(train.split_real(train.load_pairs(tmp_path / "real"))[1], 0.25, s)
        assert set(used) <= {np.asarray(nib.load(m).dataobj).tobytes() for _, m in own} and len(own) == 2
    args = ["--real", str(tmp_path / "real"), "--test", str(tmp_path / "test"), "--synth", str(tmp_path / "synth"), "--steps", "2",
            "--patch", "16", "16", "16", "--device", "cpu", "--out", str(tmp_path / "p.json")]
    pilot.main(args + ["--seeds", "0"]); first = json.loads((tmp_path / "p.json").read_text())
    pilot.main(args + ["--seeds", "0", "1"]); rows = json.loads((tmp_path / "p.json").read_text())["rows"]
    assert rows[:3] == first["rows"] and len(rows) == 6 and all(len(r["dice_cases"]) == 4 for r in rows)
    with pytest.raises(SystemExit):
        pilot.main(args + ["--fraction", "0.5"])
    rng = np.random.default_rng(0)
    fake = [dict(arm=a, seed=s, old_test=[i < 20 for i in range(200)],
                 dice_cases=(0.75 + 0.02 * (a == "blend") + rng.normal(0, 0.005) + 0.1 * np.sin(np.arange(200))).tolist())
            for a in ("real", "blend", "real_repeat", "same") for s in range(5)]
    r, same, noise = pilot.summarize(fake, 500)[:3]
    assert abs(r["gain"] - 2) < 0.8 and r["ci_low"] < r["gain"] < r["ci_high"] and 0.1 < noise["retrain_noise_sd"] < 1.2
    assert (r["arm"], same["arm"]) == ("blend", "same") and np.isclose(r["p_holm"], 2 * r["p"]) and same["p_holm"] >= same["p"]


def test_fair_data_uses_only_the_runs_own_cases(tmp_path):
    from synth import fair_data, shapes, texture, train
    (tmp_path / "real").mkdir(); (tmp_path / "healthy").mkdir()
    for k in range(10):
        out, mask = insert_tumor(phantom((48, 48, 48)), seed=k, params=TumorParams(radius_range=(6, 8), tumors_per_scan=(1, 1)))
        nib.save(nib.Nifti1Image(out, np.eye(4)), tmp_path / "real" / f"r{k}_img.nii.gz")
        nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / "real" / f"r{k}_mask.nii.gz")
    nib.save(nib.Nifti1Image(phantom((48, 48, 48)), np.eye(4)), tmp_path / "healthy" / "h.nii.gz")
    (tmp_path / "c.yaml").write_text("shape_bank: default\nradius_range: [4, 6]\n")
    args = ["--real", str(tmp_path / "real"), "--healthy", str(tmp_path / "healthy"), "--out", str(tmp_path / "s"), "--fraction", "0.25",
            "--seeds", "0", "1", "--n", "3", "--config", str(tmp_path / "c.yaml"), "--core-labels", "1", "3"]
    fair_data.main(args)
    for s in (0, 1):
        own = train.train_subset(train.split_real(train.load_pairs(tmp_path / "real"))[1], 0.25, s)
        gen = tmp_path / "s" / "generated" / f"seed{s}"
        assert np.allclose(np.load(gen / "shapes.npz")["coefs"], shapes.fit_bank([m for _, m in own], core_labels=(1, 3))[0])
        assert np.allclose(np.load(gen / "texture.npz")["shift"], texture.fit_texture(own)["shift"], equal_nan=True)
        assert len(train.load_pairs(gen)) == len(train.load_pairs(tmp_path / "s" / "blend" / f"seed{s}")) == 3
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "s").rglob("*.nii.gz")}
    fair_data.main(args)  # complete sets are kept
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "s").rglob("*.nii.gz")}


def test_prepare_ucsf_drops_brats_patients_and_registers(tmp_path):
    import pytest
    pytest.importorskip("ants")
    from scipy.ndimage import shift
    from synth.prepare_ucsf import independent_patients, prepare
    meta = tmp_path / "m.csv"
    meta.write_text("ID,Sex,BraTS21 ID\nUCSF-PDGM-004,M,BraTS2021_00097\nUCSF-PDGM-005,F,\nUCSF-PDGM-006,F,\n"
                    "UCSF-PDGM-0429_FU003d,M,BraTS2021_00557\nUCSF-PDGM-429,M,\nUCSF-PDGM-0433_FU007d,M,\nUCSF-PDGM-433,M,\n")
    assert independent_patients(meta) == [5, 6, 433]  # 4 is in BraTS, 429 through its follow-up scan
    brain, affine = phantom((64, 64, 64)), np.diag([-1.0, -1, 1, 1])
    brain[20:30, 36:46, 24:40] *= 1.6  # asymmetric, so a wrong orientation would show
    nib.save(nib.Nifti1Image(brain, affine), tmp_path / "ref.nii.gz")
    vol, mask = insert_tumor(brain, seed=1, params=TumorParams(radius_range=(6, 8), tumors_per_scan=(1, 1)))
    for name in ("0004", "0005", "0006", "0315", "0433", "0433_FU007d"):  # 0315 is not in the table, 0006 has only edema
        d = tmp_path / "u" / f"UCSF-PDGM-{name}"; d.mkdir(parents=True)
        seg = (np.where(mask == 3, 4, mask) if name != "0006" else np.where(mask > 0, 2, 0)).astype(np.uint8)
        for data, kind in ((shift(vol, (3, -4, 2), order=1), "T2"), (shift(seg, (3, -4, 2), order=0), "tumor_segmentation")):
            nib.save(nib.Nifti1Image(data[::-1].copy(), np.diag([1.0, -1, 1, 1])), d / f"UCSF-PDGM-{name}_{kind}.nii.gz")  # other orientation
    assert prepare(tmp_path / "u", meta, tmp_path / "ref.nii.gz", tmp_path / "o") == 2
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [f"UCSF-PDGM-{n}_{k}.nii.gz" for n in ("0005", "0433") for k in ("img", "mask")]
    m = np.asarray(nib.load(tmp_path / "o" / "UCSF-PDGM-0005_mask.nii.gz").dataobj)
    assert 2 * ((m > 0) & (mask > 0)).sum() / ((m > 0).sum() + (mask > 0).sum()) > 0.85 and set(np.unique(m)) == {0, 1, 2, 4}
    bad = tmp_path / "bad.csv"; bad.write_text("ID,BraTS21 ID\nUCSF-PDGM-004,\n")
    with pytest.raises(ValueError):
        independent_patients(bad)


def test_nnunet_learns_and_plugs_into_evaluate():
    import pytest
    pytest.importorskip("nnunetv2")
    import torch
    from synth.nnunet import fit
    from synth.train import evaluate
    m = torch.zeros(1, 32, 32, 32); m[0, 8:22, 8:22, 8:22] = 1
    data = [(m * 4 + torch.randn(1, 32, 32, 32) * 0.1 - 1, m)]
    torch.manual_seed(0); np.random.seed(0)
    model = fit(data, 0, "cpu", 5, (64, 64, 64))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model = fit(data, 0, "cpu", 15, (64, 64, 64), model=model)  # phase 2 continues the same network
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    per_case = []
    dice, _, _ = evaluate(model, data, "cpu", (64, 64, 64), per_case)
    assert dice > 0.5 and len(per_case) == 1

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
    assert files == ["t1_synth000.nii.gz", "t1_synth000_mask.nii.gz", "t1_synth001.nii.gz", "t1_synth001_mask.nii.gz"]
    assert nib.load(tmp_path / "out" / "t1_synth000_mask.nii.gz").get_fdata().sum() > 0

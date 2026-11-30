"""ST-08b: the perturbations themselves."""
import numpy as np
import pytest

from app.evaluation import perturb


def scene():
    """A non-uniform test image: gradient plus a bright vertical bar, so changes are visible."""
    h, w = 120, 200
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
    img[:, 95:105] = 250
    return img


ALL = perturb.select(None)


@pytest.mark.parametrize("family,label,fn", ALL, ids=[a[1] for a in ALL])
def test_every_perturbation_keeps_shape_and_dtype_and_leaves_the_input_alone(family, label, fn):
    img = scene()
    before = img.copy()
    out = fn(img, 3)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(img, before)       # input untouched
    assert out is not img


@pytest.mark.parametrize("family,label,fn", ALL, ids=[a[1] for a in ALL])
def test_every_perturbation_is_repeatable(family, label, fn):
    assert np.array_equal(fn(scene(), 7), fn(scene(), 7))


def test_every_perturbation_actually_changes_the_image():
    img = scene()
    for family, label, fn in ALL:
        assert not np.array_equal(fn(img, 1), img), label


def test_neutral_levels_are_the_identity():
    img = scene()
    assert np.array_equal(perturb.brightness(img, 0), img)
    assert np.array_equal(perturb.contrast(img, 1.0), img)
    assert np.array_equal(perturb.blur(img, 1), img)
    assert np.array_equal(perturb.noise(img, 0, 1), img)
    assert np.array_equal(perturb.rotate(img, 0), img)


def test_brightness_moves_the_mean_in_the_right_direction():
    img = scene()
    assert perturb.brightness(img, -0.3).mean() < img.mean() < perturb.brightness(img, 0.3).mean()


def test_contrast_changes_spread_and_keeps_the_mean_close():
    img = scene()
    flat, sharp = perturb.contrast(img, 0.7), perturb.contrast(img, 1.3)
    assert flat.std() < img.std() < sharp.std()
    assert abs(float(flat.mean()) - float(img.mean())) < 3


def test_blur_removes_detail():
    img = scene()
    assert perturb.blur(img, 9)[:, 90:110].std() < img[:, 90:110].std()


def test_noise_depends_on_the_seed_and_grows_with_sigma():
    img = scene()
    assert not np.array_equal(perturb.noise(img, 15, 1), perturb.noise(img, 15, 2))
    low = np.abs(perturb.noise(img, 5, 1).astype(int) - img).mean()
    high = np.abs(perturb.noise(img, 15, 1).astype(int) - img).mean()
    assert low < high


def test_rotation_keeps_the_size_and_tilts_the_bar():
    img = scene()
    out = perturb.rotate(img, 5)
    assert out.shape == img.shape
    top = int(np.argmax(out[5, :, 0]))      # bar position near the top row vs the bottom row differs when tilted
    bottom = int(np.argmax(out[-6, :, 0]))
    assert top != bottom


def test_occlusion_covers_the_requested_area_with_grey_and_nothing_else():
    img = np.full((100, 200, 3), 30, np.uint8)
    out = perturb.occlude(img, 0.10, 4)
    changed = np.any(out != img, axis=2)
    assert changed.sum() == 32 * 63          # 10% of 100x200: round(100*sqrt(.1)) x round(200*sqrt(.1))
    assert np.all(out[changed] == 127) and np.all(out[~changed] == 30)


def test_occlusion_position_follows_the_seed():
    img = np.full((100, 200, 3), 30, np.uint8)
    spots = {tuple(np.argwhere(np.any(perturb.occlude(img, 0.05, s) != img, axis=2))[0]) for s in range(8)}
    assert len(spots) > 1


@pytest.mark.parametrize("call", [
    lambda: perturb.brightness(np.zeros((10, 10), np.uint8), 0.1),         # not 3-channel
    lambda: perturb.brightness(np.zeros((10, 10, 3), np.float32), 0.1),    # not uint8
    lambda: perturb.brightness(scene(), -1.0),
    lambda: perturb.contrast(scene(), 0),
    lambda: perturb.blur(scene(), 4),
    lambda: perturb.blur(scene(), 0),
    lambda: perturb.noise(scene(), -1, 0),
    lambda: perturb.rotate(scene(), 90),
    lambda: perturb.occlude(scene(), 0, 0),
    lambda: perturb.occlude(scene(), 0.9, 0),
    lambda: perturb.select(["fog"]),
])
def test_bad_inputs_are_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_select_picks_families_in_the_order_given():
    got = perturb.select(["rotation", "blur"])
    assert [g[0] for g in got] == ["rotation"] * 4 + ["blur"] * 2
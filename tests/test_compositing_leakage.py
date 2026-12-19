"""The non-negotiable test (CLAUDE.md conventions): zero pixel diff outside the edit support."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import blob_mask, fake_generator, textured_image
from scipy.ndimage import binary_dilation

from inpaint_guard.data.blending import BLEND_MODES, FEATHER_MIN_ALPHA
from inpaint_guard.data.compositing import (
    LeakageError,
    assert_outside_support_identical,
    composite,
)


def _generated_everywhere_different(src: np.ndarray) -> np.ndarray:
    # A generator output that differs from source at EVERY pixel. Any leak would show.
    return (255 - src).astype(np.uint8)


@pytest.mark.parametrize("mode", BLEND_MODES)
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("touch_border", [False, True])
def test_zero_diff_outside_support(mode, seed, touch_border):
    rng = np.random.default_rng(seed)
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2], touch_border=touch_border)
    gen = _generated_everywhere_different(src)
    radius = int(rng.integers(2, 16)) if mode == "feather" else None

    c = composite(src, gen, mask, mode, radius)

    # Independent re-check (composite() also checks internally).
    outside = ~c.support
    assert np.array_equal(c.image[outside], src[outside])
    # And the support is not vacuous: the edit actually changed pixels.
    assert (c.image[c.support] != src[c.support]).any()


def test_hard_support_equals_mask(rng):
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    c = composite(src, fake_generator(src, mask), mask, "hard")
    assert np.array_equal(c.support, mask)


def test_poisson_support_equals_mask(rng):
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    c = composite(src, fake_generator(src, mask), mask, "poisson")
    assert np.array_equal(c.support, mask)


@pytest.mark.parametrize("radius", [2, 5, 15])
def test_feather_support_is_mask_plus_visible_band(rng, radius):
    """Support = mask + the part of the feather band where alpha >= FEATHER_MIN_ALPHA.

    It stays inside the (2r+1)^2 square dilation, still includes a transition band
    (labels cover feathered pixels, as the owner decided), and drops the faint outer
    ring whose pixels round back to the source.
    """
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    c = composite(src, fake_generator(src, mask), mask, "feather", radius)
    square = binary_dilation(mask, structure=np.ones((2 * radius + 1, 2 * radius + 1)))
    band = c.support & ~mask
    assert (c.support[mask]).all() and not (c.support & ~square).any()
    assert band.any() and (c.alpha[band] >= FEATHER_MIN_ALPHA).all()
    if radius >= 5:
        assert c.support.sum() < square.sum()  # the faint outer ring is gone


def test_isolated_mask_pixel_stays_in_feather_support():
    mask = np.zeros((40, 40), bool)
    mask[20, 20] = True  # alpha here is ~0.006 at radius 15, below the band threshold
    src = np.full((40, 40, 3), 100, np.uint8)
    c = composite(src, np.full_like(src, 200), mask, "feather", 15)
    assert c.support[20, 20]


def test_assertion_catches_a_leak(rng):
    """The guard itself must fire: flip one pixel outside the support."""
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    bad = src.copy()
    ys, xs = np.nonzero(~mask)
    bad[ys[0], xs[0], 0] ^= 1  # a single 1-LSB change
    with pytest.raises(LeakageError):
        assert_outside_support_identical(src, bad, mask)


def test_poisson_matches_boundary_and_gradients(rng):
    """Sanity: Poisson of a constant-offset generator reproduces the source exactly.

    Same gradients plus source boundary => solution = source (up to rounding).
    """
    src = np.minimum(textured_image(rng), 200).astype(np.uint8)  # so +40 never clips
    mask = blob_mask(rng, *src.shape[:2])
    gen = (src + 40).astype(np.uint8)
    c = composite(src, gen, mask, "poisson")
    assert np.abs(c.image.astype(int) - src.astype(int)).max() <= 1

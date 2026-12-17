"""The non-negotiable test (CLAUDE.md conventions): zero pixel diff outside the edit support."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import blob_mask, fake_generator, textured_image
from scipy.ndimage import binary_dilation

from inpaint_guard.data.blending import BLEND_MODES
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
def test_feather_support_is_square_dilation_by_radius(rng, radius):
    """Truncated Gaussian => support is exactly the mask dilated by a (2r+1)^2 square.

    The labels therefore include the feathered transition band, as the owner decided.
    """
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    c = composite(src, fake_generator(src, mask), mask, "feather", radius)
    expected = binary_dilation(mask, structure=np.ones((2 * radius + 1, 2 * radius + 1)))
    assert np.array_equal(c.support, expected)
    assert c.support.sum() > mask.sum()


def test_assertion_catches_a_leak(rng):
    """The guard itself must fire: flip one pixel outside the support."""
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    bad = src.copy()
    ys, xs = np.nonzero(~mask)
    bad[ys[0], xs[0], 0] ^= 1  # a single 1-LSB change
    with pytest.raises(LeakageError):
        assert_outside_support_identical(src, bad, mask)


def test_leakage_error_survives_python_O():
    # Must be a real exception class, not reliant on the `assert` statement.
    assert issubclass(LeakageError, AssertionError)
    assert LeakageError.__module__ == "inpaint_guard.data.compositing"


def test_poisson_matches_boundary_and_gradients(rng):
    """Sanity: Poisson of a constant-offset generator reproduces the source exactly.

    Same gradients plus source boundary => solution = source (up to rounding).
    """
    src = np.minimum(textured_image(rng), 200).astype(np.uint8)  # so +40 never clips
    mask = blob_mask(rng, *src.shape[:2])
    gen = (src + 40).astype(np.uint8)
    c = composite(src, gen, mask, "poisson")
    assert np.abs(c.image.astype(int) - src.astype(int)).max() <= 1

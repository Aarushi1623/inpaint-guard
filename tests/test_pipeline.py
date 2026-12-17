from __future__ import annotations

import numpy as np
import pytest
from conftest import blob_mask, fake_generator, textured_image

from inpaint_guard.data.compositing import composite
from inpaint_guard.data.degradations import ContractConfig
from inpaint_guard.data.inpaint_crop import (
    GenScaleConfig,
    context_box,
    generate_full,
    identity_inpaint,
)
from inpaint_guard.data.negatives import splice_real
from inpaint_guard.data.pipeline import build_sample

GEN = GenScaleConfig(gen_resolution=128, min_crop=64)


def test_generate_full_only_changes_context_crop(rng):
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    full, meta = generate_full(src, mask, fake_generator, GEN, rng)
    y0, x0, s = meta["crop"]
    outside = np.ones(src.shape[:2], bool)
    outside[y0 : y0 + s, x0 : x0 + s] = False
    assert np.array_equal(full[outside], src[outside])


def test_context_box_contains_mask_plus_feather_margin(rng):
    for seed in range(20):
        r = np.random.default_rng(seed)
        src = textured_image(r)
        mask = blob_mask(r, *src.shape[:2])
        y0, x0, s = context_box(mask, GEN, r)
        ys, xs = np.nonzero(mask)
        assert y0 <= max(0, ys.min() - 15) and y0 + s >= min(src.shape[0], ys.max() + 1 + 15)
        assert x0 <= max(0, xs.min() - 15) and x0 + s >= min(src.shape[1], xs.max() + 1 + 15)


def test_positive_end_to_end_without_degradation(rng):
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    s = build_sample(src, "positive", rng, mask=mask, inpaint_fn=fake_generator, gen_cfg=GEN,
                     degrade=False)
    support = s.edit_map > 0
    assert np.array_equal(s.image[~support], src[~support])  # leakage, through the full path
    assert s.patch_targets.max() > 0
    assert s.patch_targets.shape == (12, 16)  # 192/16, 256/16


@pytest.mark.parametrize("kind", ["neg_pristine", "neg_splice", "neg_resample"])
def test_negatives_have_zero_targets(rng, kind):
    src = textured_image(rng)
    donor = textured_image(np.random.default_rng(99))
    mask = blob_mask(rng, *src.shape[:2])
    s = build_sample(src, kind, rng, mask=mask, gen_cfg=GEN, donor=donor)
    assert s.patch_targets.max() == 0.0
    assert s.patch_targets.shape == (-(-s.image.shape[0] // 16), -(-s.image.shape[1] // 16))


def test_resample_decoy_actually_differs_inside_support(rng):
    """A decoy whose pixels equal the source would teach nothing."""
    src = textured_image(rng)
    mask = blob_mask(rng, *src.shape[:2])
    full, _ = generate_full(src, mask, identity_inpaint, GEN, rng)
    c = composite(src, full, mask, "hard")
    assert (c.image[mask] != src[mask]).any()


def test_splice_uses_same_compositor_and_is_leak_free(rng):
    src = textured_image(rng)
    donor = textured_image(np.random.default_rng(7))
    mask = blob_mask(rng, *src.shape[:2])
    c = splice_real(src, donor, mask, "feather", 9, rng)
    assert np.array_equal(c.image[~c.support], src[~c.support])


def test_degraded_labels_stay_aligned_and_fractional(rng):
    src = textured_image(rng, 320, 480)
    mask = blob_mask(rng, 320, 480)
    cfg = ContractConfig(p_social=0.0, p_resize=1.0, resize_range=(0.5, 0.5), p_jpeg=1.0)
    s = build_sample(src, "positive", rng, mask=mask, inpaint_fn=fake_generator, gen_cfg=GEN,
                     contract_cfg=cfg)
    assert s.image.shape[:2] == s.edit_map.shape == (160, 240)
    assert 0.0 < s.edit_map.max() <= 1.0
    # Area resampling of the support should preserve total edited area (in source px / 4).
    assert abs(s.edit_map.sum() * 4 - s.meta["support_pixels"]) / s.meta["support_pixels"] < 0.05


def test_build_sample_is_deterministic_given_seed():
    src = textured_image(np.random.default_rng(0))
    mask = blob_mask(np.random.default_rng(0), *src.shape[:2])
    a = build_sample(src, "positive", np.random.default_rng(42), mask=mask,
                     inpaint_fn=fake_generator, gen_cfg=GEN)
    b = build_sample(src, "positive", np.random.default_rng(42), mask=mask,
                     inpaint_fn=fake_generator, gen_cfg=GEN)
    assert np.array_equal(a.image, b.image) and a.meta == b.meta

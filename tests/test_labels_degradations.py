from __future__ import annotations

import numpy as np
import pytest
from conftest import textured_image

from inpaint_guard.data.degradations import (
    ContractConfig,
    jpeg,
    phone_preencode,
    resize_pair,
    social_media_sim,
)
from inpaint_guard.data.labels import binarize, patch_fractions


def test_patch_fractions_exact():
    m = np.zeros((32, 32), np.float32)
    m[0:4, 0:16] = 1.0  # a 4 px-tall "scratch": 25% of patch (0,0)
    f = patch_fractions(m)
    assert f.shape == (2, 2)
    assert f[0, 0] == pytest.approx(0.25)
    assert f[0, 1] == f[1, 0] == f[1, 1] == 0.0


def test_thin_scratch_gets_soft_target_but_fails_30pct_cutoff():
    """Why we train on soft targets (owner decision 4)."""
    m = np.zeros((64, 64), np.float32)
    m[:, 30:34] = 1.0  # 4 px vertical scratch across patch boundary 32
    f = patch_fractions(m)
    assert f.max() > 0  # the model still sees a training signal
    assert not binarize(f, 0.30).any()  # a hard >30% label would be all-negative
    assert binarize(f, 0.10).any()


def test_partial_edge_patches_average_over_valid_pixels_only():
    m = np.ones((20, 20), np.float32)  # 20 = 16 + 4: edge patches are partial
    f = patch_fractions(m)
    assert f.shape == (2, 2)
    assert np.allclose(f, 1.0)  # padding must not dilute a fully edited border


def test_jpeg_420_roundtrip_shape_and_change(rng):
    img = textured_image(rng)
    out = jpeg(img, 60, "4:2:0")
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_resize_pair_keeps_alignment(rng):
    img = textured_image(rng, 200, 300)
    em = np.zeros((200, 300), np.float32)
    em[50:100, 60:120] = 1.0
    out, em2 = resize_pair(img, em, (150, 100), "bicubic")
    assert out.shape[:2] == em2.shape == (100, 150)
    assert em2.sum() * 4 == pytest.approx(em.sum(), rel=0.01)


def test_social_sim_caps_long_edge_and_never_upscales(rng):
    big = textured_image(rng, 1200, 2000)
    out, em, op = social_media_sim(big, np.zeros(big.shape[:2], np.float32), rng, ContractConfig())
    assert max(out.shape[:2]) == op["long_edge"]
    small = textured_image(rng, 300, 400)
    out2, _, _ = social_media_sim(small, np.zeros((300, 400), np.float32), rng, ContractConfig())
    assert out2.shape[:2] == (300, 400)


def test_heic_roundtrip(rng):
    from inpaint_guard.data.degradations import heic
    from inpaint_guard.data.imageio import HEIF_AVAILABLE

    if not HEIF_AVAILABLE:
        pytest.skip("pillow-heif not installed")
    img = textured_image(rng)
    out = heic(img, 85)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_phone_preencode_changes_pixels_keeps_shape(rng):
    img = textured_image(rng)
    out, meta = phone_preencode(img, rng)
    assert out.shape == img.shape and meta["codec"] in {"jpeg", "heic"}
    assert not np.array_equal(out, img)

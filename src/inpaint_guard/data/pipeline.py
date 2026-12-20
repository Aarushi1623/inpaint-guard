"""build_sample(): one sample end to end, following DESIGN.md §5 steps 2-6.

Step 1 (phone pre-encode) is per *source*, not per sample, so callers pass an
already pre-encoded ``source``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from inpaint_guard.data.blending import sample_blend
from inpaint_guard.data.compositing import composite
from inpaint_guard.data.degradations import ContractConfig, contract_augment
from inpaint_guard.data.imageio import check_rgb_uint8
from inpaint_guard.data.inpaint_crop import (
    GenScaleConfig,
    InpaintFn,
    generate_full,
    identity_inpaint,
)
from inpaint_guard.data.labels import patch_fractions
from inpaint_guard.data.negatives import splice_real

SampleKind = Literal["positive", "neg_pristine", "neg_splice", "neg_resample"]


@dataclass
class Sample:
    image: np.ndarray  # uint8, after global degradation
    edit_map: np.ndarray  # float32 [0,1], same HxW as image
    patch_targets: np.ndarray  # float32 soft targets, (ceil(H/16), ceil(W/16))
    kind: SampleKind
    meta: dict = field(default_factory=dict)


def build_sample(
    source: np.ndarray,
    kind: SampleKind,
    rng: np.random.Generator,
    *,
    mask: np.ndarray | None = None,
    inpaint_fn: InpaintFn | None = None,
    gen_cfg: GenScaleConfig | None = None,
    donor: np.ndarray | None = None,
    contract_cfg: ContractConfig = ContractConfig(),
    degrade: bool = True,
) -> Sample:
    check_rgb_uint8(source, "source")
    meta: dict = {"kind": kind}

    if kind == "neg_pristine":
        image = source.copy()
        label = np.zeros(source.shape[:2], dtype=bool)
    else:
        if mask is None:
            raise ValueError(f"{kind} needs a mask")
        mode, radius = sample_blend(rng)
        meta["blend"] = {"mode": mode, "feather_radius": radius}
        if kind in ("positive", "neg_resample"):
            if gen_cfg is None:
                raise ValueError(f"{kind} needs gen_cfg")
            fn = inpaint_fn if kind == "positive" else identity_inpaint
            if fn is None:
                raise ValueError("positive needs inpaint_fn")
            generated, gmeta = generate_full(source, mask, fn, gen_cfg, rng)
            meta["gen"] = gmeta
            comp = composite(source, generated, mask, mode, radius)
        elif kind == "neg_splice":
            if donor is None:
                raise ValueError("neg_splice needs donor")
            comp = splice_real(source, donor, mask, mode, radius, rng)
        else:
            raise ValueError(f"unknown kind {kind!r}")
        image = comp.image
        # Only generative edits are positive. Decoys keep their support in meta for debugging.
        label = comp.support if kind == "positive" else np.zeros_like(comp.support)
        meta["support_pixels"] = int(comp.support.sum())

    edit_map = label.astype(np.float32)
    if degrade:  # applied to the whole image AFTER compositing: uniform last-compression history
        image, edit_map, ops = contract_augment(image, edit_map, rng, contract_cfg)
        meta["degradations"] = ops
    return Sample(image, edit_map, patch_fractions(edit_map), kind, meta)

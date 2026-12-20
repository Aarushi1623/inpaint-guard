"""Where to edit: find an object, then draw a damage-shaped or whole-object mask on it.

Mix (owner decision 2026-12-20): ~70% damage-shaped masks inside an object, ~30% whole-object
removal. Damage-shaped masks are split evenly between adding damage and hiding it.

Masks are brush strokes, not the exact damage outline: like a fraudster in a phone editor, we
brush a band over the area and the prompt makes the generator draw the scratch inside it. Every
pixel in the band is regenerated, so the whole band is the label.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from inpaint_guard.data.degradations import _pick
from inpaint_guard.data.generators import GEN_RESOLUTION
from inpaint_guard.data.inpaint_crop import GenScaleConfig

LABELS = ("car", "phone", "chair", "sofa", "table", "wall")
# Found only to be left alone: no edit touches a person (off-domain, and faces are off limits).
PEOPLE = ("person",)
P_REMOVE = 0.30
# shortcut: caps Poisson at ~7 s per mask; raise it if edits on large objects are too rare.
MAX_MASK_PIXELS = 1_000_000
MIN_MASK_PIXELS = 64

ADD_PROMPTS = {
    "scratch": ("a deep scratch on the {obj}", "a long scrape mark on the {obj}"),
    "crack": ("a cracked {obj}, shattered surface", "deep cracks in the {obj}"),
    "blob": ("a large dent in the {obj}", "a dark water stain on the {obj}"),
}
HIDE_PROMPT = "a clean, smooth, undamaged {obj} surface"
REMOVE_PROMPT = "empty background, nothing there"
# No object found: damage on sky or leaves is never convincing, so only retouch the background.
# An empty prompt makes the generator continue the surroundings (content-aware fill).
RETOUCH_PROMPT = ""

# A stroke must stay >= 2 latent blocks (16 px) wide where the generator paints, even for the
# smallest generator resolution and the widest context crop. Thinner strokes come out as a blur.
MIN_GEN_STROKE = 16
# Widest crop `sample --context` may use. Fixed here, so masks never depend on that option and
# every crop setting is compared on identical masks.
MAX_CONTEXT = 4.0

# rgb -> [(label, bool mask HxW)], best detection first
Finder = Callable[[np.ndarray], list[tuple[str, np.ndarray]]]


@dataclass(frozen=True)
class Edit:
    mask: np.ndarray  # bool HxW
    edit: str  # add | hide | remove | retouch (background, no object found)
    shape: str  # scratch | crack | blob | object
    obj: str
    prompt: str


def _walk(rng, y, x, length, jitter, steps) -> list[tuple[float, float]]:
    """Jittered polyline as PIL (x, y) points."""
    angle, pts = rng.uniform(0, 2 * np.pi), [(x, y)]
    for _ in range(steps):
        angle += rng.normal(0, jitter)
        x, y = x + np.cos(angle) * length / steps, y + np.sin(angle) * length / steps
        pts.append((x, y))
    return pts


def stroke_width(extent: float, short_side: int) -> int:
    """Narrowest stroke (px) that keeps MIN_GEN_STROKE after the worst-case crop downscale."""
    side = min(extent * MAX_CONTEXT, max(short_side, extent))
    side = max(side, GenScaleConfig.min_crop)
    return int(np.ceil(MIN_GEN_STROKE * side / min(GEN_RESOLUTION.values())))


def damage_mask(region: np.ndarray, shape: str, rng: np.random.Generator) -> np.ndarray | None:
    """Draw a scratch, crack or blob inside ``region``. None if it never fits."""
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        return None
    size = min(float(np.sqrt(ys.size)), 2000.0)
    for _ in range(20):
        i = int(rng.integers(ys.size))
        y, x = float(ys[i]), float(xs[i])
        im = Image.new("L", region.shape[::-1], 0)
        d = ImageDraw.Draw(im)
        if shape == "blob":
            t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            r = size * rng.uniform(0.06, 0.2) * rng.uniform(0.8, 1.2, t.size)
            squash = rng.uniform(0.5, 1.0)
            pts = zip(x + r * np.cos(t), y + r * squash * np.sin(t), strict=True)
            d.polygon(list(pts), fill=1)
        else:
            lines, jitter = (1, 0.2) if shape == "scratch" else (int(rng.integers(2, 5)), 0.6)
            paths = [
                _walk(rng, y, x, size * rng.uniform(0.3, 0.9), jitter, 6) for _ in range(lines)
            ]
            px, py = zip(*(pt for path in paths for pt in path), strict=True)
            extent = max(np.ptp(px), np.ptp(py))
            width = max(size * rng.uniform(0.03, 0.08), stroke_width(extent, min(region.shape)))
            # The stroke itself widens the crop, so check once more with it included.
            width = max(width, stroke_width(extent + width, min(region.shape)))
            for path in paths:
                d.line(path, fill=1, width=int(width), joint="curve")
        mask = np.asarray(im).astype(bool) & region
        if MIN_MASK_PIXELS <= mask.sum() <= MAX_MASK_PIXELS:
            return mask
    return None


def grow(mask: np.ndarray, radius: float) -> np.ndarray:
    """Dilate by ``radius`` px (round). Works on the bounding box, so big photos stay fast."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return mask.copy()
    r = int(np.ceil(radius)) + 1
    y0, x0 = max(0, rows[0] - r), max(0, cols[0] - r)
    y1, x1 = min(mask.shape[0], rows[-1] + r + 1), min(mask.shape[1], cols[-1] + r + 1)
    roi = mask[y0:y1, x0:x1]
    # Margins need not be exact: big radii run on an f-times coarser grid (error < f px).
    f = max(1, int(radius // 8))
    h, w = roi.shape
    ph, pw = -h % f, -w % f
    small = np.pad(roi, ((0, ph), (0, pw))).reshape((h + ph) // f, f, (w + pw) // f, f)
    near = distance_transform_edt(~small.any(axis=(1, 3))) <= radius / f
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = near.repeat(f, 0).repeat(f, 1)[:h, :w] | roi
    return out


def removal_mask(obj: np.ndarray) -> np.ndarray:
    """Object plus ~5% of its size. A tight object-shaped hole makes diffusion repaint the
    object (trial #2 turned a black car into a white one)."""
    return grow(obj, max(8.0, 0.05 * np.sqrt(obj.sum())))


def split_people(
    found: list[tuple[str, np.ndarray]], shape_hw: tuple[int, int]
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray, dict]:
    """Cut people (plus a margin) out of every object. Returns (objects, no-edit zone, counts)."""
    exclude = np.zeros(shape_hw, bool)
    people = [m for label, m in found if label in PEOPLE]
    for m in people:
        exclude |= grow(m, max(16.0, 0.01 * min(shape_hw)))
    objects, stats = [], {"people": len(people), "objects_dropped": 0, "objects_trimmed": 0,
                          "removals_blocked": 0}
    for label, m in found:
        if label in PEOPLE:
            continue
        kept = m & ~exclude
        if kept.sum() < MIN_MASK_PIXELS:
            stats["objects_dropped"] += 1
            continue
        stats["objects_trimmed"] += int(kept.sum() < m.sum())
        stats["removals_blocked"] += int((removal_mask(kept) & exclude).any())
        objects.append((label, kept))
    return objects, exclude, stats


def _random_region(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Background box, used when no object is found (fraudsters edit backgrounds too)."""
    bh, bw = int(h * rng.uniform(0.25, 0.5)), int(w * rng.uniform(0.25, 0.5))
    y, x = int(rng.integers(h - bh + 1)), int(rng.integers(w - bw + 1))
    region = np.zeros((h, w), bool)
    region[y : y + bh, x : x + bw] = True
    return region


def plan_edits(
    shape_hw: tuple[int, int],
    objects: list[tuple[str, np.ndarray]],
    n: int,
    rng: np.random.Generator,
    exclude: np.ndarray | None = None,
) -> list[Edit]:
    """Plan up to ``n`` edits. Every generator later reuses the same masks and prompts.

    ``exclude`` (people) is never edited: objects must already be cut by :func:`split_people`.
    """
    if exclude is None:
        exclude = np.zeros(shape_hw, bool)
    removable = []
    for obj, m in objects:
        grown = removal_mask(m)
        if MIN_MASK_PIXELS <= grown.sum() <= MAX_MASK_PIXELS and not (grown & exclude).any():
            removable.append((obj, grown))

    edits = []
    for _ in range(n):
        if rng.random() < P_REMOVE and removable:
            obj, mask = _pick(rng, removable)
            edits.append(Edit(mask, "remove", "object", obj, REMOVE_PROMPT))
            continue
        shape = _pick(rng, list(ADD_PROMPTS))
        if not objects:
            mask = damage_mask(_random_region(*shape_hw, rng) & ~exclude, shape, rng)
            if mask is not None:
                edits.append(Edit(mask, "retouch", shape, "background", RETOUCH_PROMPT))
            continue
        obj, region = _pick(rng, objects)
        mask = damage_mask(region, shape, rng)
        if mask is None:
            continue
        add = rng.random() < 0.5
        prompt = _pick(rng, ADD_PROMPTS[shape]) if add else HIDE_PROMPT
        edits.append(Edit(mask, "add" if add else "hide", shape, obj, prompt.format(obj=obj)))
    return edits


def load_finder(device: str = "cuda", min_score: float = 0.1, top: int = 16) -> Finder:
    """OWLv2 boxes -> SAM outlines. Runs on a 1024 px copy; masks are scaled back up."""
    import torch
    from transformers import SamModel, SamProcessor, pipeline

    detect = pipeline(
        "zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble", device=device
    )
    sam = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")

    def find(rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
        h, w = rgb.shape[:2]
        small = Image.fromarray(rgb)
        small.thumbnail((1024, 1024))
        hits = detect(small, candidate_labels=[*LABELS, *PEOPLE], threshold=min_score)
        hits = sorted(hits, key=lambda d: -d["score"])[:top]
        if not hits:
            return []
        boxes = [[float(d["box"][k]) for k in ("xmin", "ymin", "xmax", "ymax")] for d in hits]
        inputs = proc(small, input_boxes=[boxes], return_tensors="pt").to(device)
        with torch.no_grad():
            out = sam(**inputs, multimask_output=False)
        masks = proc.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0][:, 0].numpy()
        return [
            (d["label"], np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST)))
            for d, m in zip(hits, masks, strict=True)
        ]

    return find

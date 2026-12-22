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
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label

from inpaint_guard.data.degradations import _pick
from inpaint_guard.data.generators import GEN_RESOLUTION
from inpaint_guard.data.inpaint_crop import GenScaleConfig

LABELS = ("car", "phone", "chair", "sofa", "table", "wall")
# Found only to be left alone: no edit touches a person (off-domain, and faces are off limits).
# "hand" and "child": trial #4 put edits on a hand and next to a child that "person" missed.
PEOPLE = ("person", "hand", "child")
NOT_REMOVABLE = {"wall"}  # a surface, not an object: "removing" it made SD2 invent buildings
P_REMOVE = 0.30
# shortcut: caps Poisson at ~7 s per mask; raise it if edits on large objects are too rare.
MAX_MASK_PIXELS = 1_000_000
MIN_MASK_PIXELS = 64
# Detector cutoffs per label. One cutoff cannot fit all: at 0.3 nothing was found (trial #1), at
# 0.1 fences became chairs and floors became tables (trials #2-#4). Walls are surfaces and score
# low even when right. People stay low on purpose: missing one is worse than over-excluding.
# shortcut: first guesses; trial #5 shows each score in the viewer to check them.
MIN_SCORE = {"wall": 0.1, "person": 0.1, "hand": 0.1, "child": 0.1}
DEFAULT_MIN_SCORE = 0.3
# Damage only on objects this big: a distant chair gave scratches a few dozen pixels long.
# Small objects can still be removed (deleting a distant car is a realistic fraud).
MIN_DAMAGE_OBJECT_FRACTION = 0.01
# A stroke must lie mostly on its object, or it gets chopped into fragments at the object's edge.
MIN_INSIDE = 0.8
# Surfaces: SAM given a big box outlines a thing inside it (a drainpipe as "wall"), so take its
# largest candidate. Any outline filling less of its box than this is that failure; drop it.
SURFACES = {"wall"}
MIN_BOX_FILL = 0.25

# Describe the whole crop, not just the damage: the generator paints the crop it sees.
ADD_PROMPTS = {
    "scratch": ("close-up photo of a {obj} with a deep scratch",
                "close-up photo of a {obj} with a long scrape mark"),
    "crack": ("close-up photo of a cracked {obj}, shattered surface",
              "close-up photo of a {obj} with deep cracks"),
    "blob": ("close-up photo of a {obj} with a large dent",
             "close-up photo of a {obj} with a dark water stain"),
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

# rgb -> [(label, bool mask HxW, detector score)], best detection first
Finder = Callable[[np.ndarray], list[tuple[str, np.ndarray, float]]]


@dataclass(frozen=True)
class Edit:
    mask: np.ndarray  # bool HxW
    edit: str  # add | hide | remove | retouch (background, no object found)
    shape: str  # scratch | crack | blob | object
    obj: str
    prompt: str
    score: float | None = None  # detector score of the object (None: background)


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


def blob_wobble(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Smooth radius factor (~0.76-1.24) from a few low harmonics. Independent noise per corner
    drew spiky stars, an outline real brushing never makes and a detector could learn."""
    k = np.arange(2, 5)[:, None]
    amp, phase = rng.uniform(0, 0.08, (3, 1)), rng.uniform(0, 2 * np.pi, (3, 1))
    return 1 + (amp * np.cos(k * t + phase)).sum(axis=0)


def pick_outline(
    candidates: np.ndarray, iou: np.ndarray, box: list[float], surface: bool
) -> np.ndarray | None:
    """One of SAM's 3 candidate outlines (3xHxW bool): largest for a surface, else best-scored.
    None if it fills less than MIN_BOX_FILL of its box (SAM picked a thing inside the box)."""
    best = int(candidates.sum(axis=(1, 2)).argmax() if surface else iou.argmax())
    x0, y0, x1, y1 = box
    area = max(1.0, (x1 - x0) * (y1 - y0))
    return candidates[best] if candidates[best].sum() >= MIN_BOX_FILL * area else None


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
            t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            r = size * rng.uniform(0.06, 0.2) * blob_wobble(t, rng)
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
        drawn = np.asarray(im).astype(bool)
        mask = drawn & region
        if mask.sum() < MIN_INSIDE * drawn.sum():
            continue  # mostly off the object: would be cut into fragments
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


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return None if rows.size == 0 else (rows[0], cols[0], rows[-1] + 1, cols[-1] + 1)


def clean_object(mask: np.ndarray) -> np.ndarray:
    """Largest piece of an object outline, holes filled. SAM outlines on textured surfaces come
    in patches, and strokes drawn on them came out as scattered fragments."""
    box = _bbox(mask)
    if box is None:
        return mask.copy()
    y0, x0, y1, x1 = box
    pieces, n = label(mask[y0:y1, x0:x1])
    roi = pieces == 1 + int(np.argmax(np.bincount(pieces.ravel())[1:])) if n > 1 else pieces > 0
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = binary_fill_holes(roi)
    return out


def removal_mask(obj: np.ndarray) -> np.ndarray:
    """Object plus ~5% of its size. A tight object-shaped hole makes diffusion repaint the
    object (trial #2 turned a black car into a white one)."""
    return grow(obj, max(8.0, 0.05 * np.sqrt(obj.sum())))


def split_people(found: list[tuple], shape_hw: tuple[int, int]) -> tuple[list, np.ndarray, dict]:
    """Cut people (plus a margin) out of every object, then clean each outline.

    ``found`` holds (label, mask[, score]). Returns ([(label, mask, score)], no-edit zone, counts).
    """
    exclude = np.zeros(shape_hw, bool)
    people = [m for name, m, *_ in found if name in PEOPLE]
    for m in people:
        exclude |= grow(m, max(16.0, 0.01 * min(shape_hw)))
    objects, stats = [], {"people": len(people), "objects_dropped": 0, "objects_trimmed": 0,
                          "removals_blocked": 0}
    for name, m, *score in found:
        if name in PEOPLE:
            continue
        kept = m & ~exclude
        trimmed = kept.sum() < m.sum()
        kept = clean_object(kept)
        if kept.sum() < MIN_MASK_PIXELS:
            stats["objects_dropped"] += 1
            continue
        stats["objects_trimmed"] += int(trimmed)
        stats["removals_blocked"] += int((removal_mask(kept) & exclude).any())
        objects.append((name, kept, score[0] if score else None))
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
    objects: list[tuple],
    n: int,
    rng: np.random.Generator,
    exclude: np.ndarray | None = None,
) -> list[Edit]:
    """Plan up to ``n`` edits. Every generator later reuses the same masks and prompts.

    ``objects`` holds (label, mask[, score]). ``exclude`` (people) is never edited: objects
    must already be cut by :func:`split_people`.
    """
    if exclude is None:
        exclude = np.zeros(shape_hw, bool)
    objects = [(o[0], o[1], o[2] if len(o) > 2 else None) for o in objects]
    damageable = [o for o in objects if o[1].sum() >= MIN_DAMAGE_OBJECT_FRACTION * o[1].size]
    removable = []
    for obj, m, score in objects:
        grown = removal_mask(m)
        if obj in NOT_REMOVABLE or (grown & exclude).any():
            continue
        if MIN_MASK_PIXELS <= grown.sum() <= MAX_MASK_PIXELS:
            removable.append((obj, grown, score))

    edits = []
    for _ in range(n):
        if rng.random() < P_REMOVE and removable:
            i = int(rng.integers(len(removable)))
            obj, mask, score = removable.pop(i)  # each object is removed at most once per photo
            edits.append(Edit(mask, "remove", "object", obj, REMOVE_PROMPT, score))
            continue
        shape = _pick(rng, list(ADD_PROMPTS))
        if not damageable:  # no object big enough for believable damage
            mask = damage_mask(_random_region(*shape_hw, rng) & ~exclude, shape, rng)
            if mask is not None:
                edits.append(Edit(mask, "retouch", shape, "background", RETOUCH_PROMPT))
            continue
        obj, region, score = _pick(rng, damageable)
        mask = damage_mask(region, shape, rng)
        if mask is None:
            continue
        add = rng.random() < 0.5
        prompt = _pick(rng, ADD_PROMPTS[shape]) if add else HIDE_PROMPT
        edits.append(
            Edit(mask, "add" if add else "hide", shape, obj, prompt.format(obj=obj), score)
        )
    return edits


def load_finder(device: str = "cuda", top: int = 16, labels: tuple[str, ...] = LABELS) -> Finder:
    """OWLv2 boxes -> SAM outlines. Runs on a 1024 px copy; masks are scaled back up."""
    import torch
    from transformers import SamModel, SamProcessor, pipeline

    detect = pipeline(
        "zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble", device=device
    )
    sam = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")

    def find(rgb: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        h, w = rgb.shape[:2]
        small = Image.fromarray(rgb)
        small.thumbnail((1024, 1024))
        cut = min([DEFAULT_MIN_SCORE, *MIN_SCORE.values()])
        hits = detect(small, candidate_labels=[*labels, *PEOPLE], threshold=cut)
        hits = [d for d in hits if d["score"] >= MIN_SCORE.get(d["label"], DEFAULT_MIN_SCORE)]
        hits = sorted(hits, key=lambda d: -d["score"])[:top]
        if not hits:
            return []
        boxes = [[float(d["box"][k]) for k in ("xmin", "ymin", "xmax", "ymax")] for d in hits]
        inputs = proc(small, input_boxes=[boxes], return_tensors="pt").to(device)
        with torch.no_grad():
            out = sam(**inputs, multimask_output=True)
        candidates = proc.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0].numpy()  # boxes x 3 x h x w
        iou = out.iou_scores[0].cpu().numpy()  # boxes x 3
        picked = [
            pick_outline(c, s, b, d["label"] in SURFACES)
            for c, s, b, d in zip(candidates, iou, boxes, hits, strict=True)
        ]
        # Smooth enlargement: nearest-neighbour left ~4 px staircase steps on every outline.
        return [
            (
                d["label"],
                np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.BILINEAR))
                > 127,
                float(d["score"]),
            )
            for d, m in zip(hits, picked, strict=True)
            if m is not None
        ]

    return find

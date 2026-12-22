"""Dataset generation: prepare -> sample (once per generator) -> manifest.

    python -m inpaint_guard.data.generate prepare  --out DS --sources raise.csv --pool raise
    python -m inpaint_guard.data.generate sample   --out DS --generator none
    python -m inpaint_guard.data.generate sample   --out DS --generator sd2
    python -m inpaint_guard.data.generate manifest --out DS

Each step skips finished work, so a killed session resumes by running the same command again.
Samples are saved before degradation; training applies a fresh ``contract_augment`` each time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import urllib.request
import zlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from inpaint_guard.data.degradations import phone_preencode
from inpaint_guard.data.generators import (
    GEN_RESOLUTION,
    PROMPT_FREE,
    Generator,
    load_generator,
)
from inpaint_guard.data.imageio import load_rgb
from inpaint_guard.data.inpaint_crop import GenScaleConfig
from inpaint_guard.data.masks import (
    LABELS,
    MAX_CONTEXT,
    Finder,
    load_finder,
    plan_edits,
    split_people,
)
from inpaint_guard.data.pipeline import build_sample
from inpaint_guard.data.splits import (
    ALLOWED_GENERATORS,
    POOL_FRACTIONS,
    ManifestRow,
    assign_split,
    manifest_hash,
    validate_manifest,
)

MAX_PIXELS = 12_000_000
CONTEXT = (1.2, 2.0)  # crop side / mask side. Was (1.5, 4.0): edits came out 2-6x blurrier
EDIT_TYPES = ("add", "hide", "remove", "retouch")
AUTHENTIC_POOLS = {"phone_real", "car_damage"}
# Trials #2-#4: all 10 "phone" detections on RAISE were people, hands or leaves.
SKIP_LABELS = {"raise": {"phone"}}  # never edited: calibration and false positives
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic"}


def _rng(*key) -> np.random.Generator:
    """RNG that depends only on the item, so resuming or sharding never changes a sample."""
    digest = hashlib.sha256("/".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a killed session never leaves half a record


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _shard(items: list, shard: str) -> list:
    i, n = map(int, shard.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {shard!r}, expected e.g. 0/2")
    return items[i::n]


# ---------------------------------------------------------------- step 1: prepare
def list_sources(path: Path) -> list[tuple[str, str]]:
    """(source_id, file path or URL) from an image folder or a RAISE CSV ('File', 'TIFF')."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            # The CSV may use the server's old IP address.
            return [
                (r["File"], r["TIFF"].replace("193.205.194.113", "loki.disi.unitn.it"))
                for r in csv.DictReader(f)
            ]
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    found = [("_".join(p.relative_to(path).with_suffix("").parts), str(p)) for p in files]
    if len({sid for sid, _ in found}) != len(found):
        raise ValueError(f"two images in {path} share a name; rename one")
    return found


def _fetch(ref: str) -> bytes:
    if ref.startswith(("http://", "https://")):
        with urllib.request.urlopen(ref, timeout=120) as r:
            return r.read()
    return Path(ref).read_bytes()


def prepare(
    out: Path,
    sources: list[tuple[str, str]],
    pool: str,
    finder: Finder | None,
    masks_per_photo: int = 2,
) -> int:
    """Save each source as a camera-like file and plan its edits. Returns the failure count."""
    for d in ("sources", "plans", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    failed, found, people = 0, Counter(), Counter()
    for source_id, ref in sources:
        plan_path = out / "plans" / f"{source_id}.json"
        if plan_path.exists():
            continue
        try:
            data = _fetch(ref)
            img = load_rgb(data)
        except (OSError, SyntaxError) as e:  # network error, or PIL's broken-file errors
            print(f"skip {source_id}: {e}")
            failed += 1
            continue

        rng, ext = _rng(pool, source_id), Path(ref).suffix.lower()
        h, w = img.shape[:2]
        too_big = h * w > MAX_PIXELS
        if too_big:
            s = (MAX_PIXELS / (h * w)) ** 0.5
            size = (int(w * s), int(h * s))
            img = np.asarray(Image.fromarray(img).resize(size, Image.LANCZOS))
        # Other pools are already camera files: keep their bytes unless we had to resize.
        encode = None
        if pool == "raise" or too_big:
            data, encode = phone_preencode(img, rng)
            img, ext = load_rgb(data), "." + encode["codec"]
        (out / "sources" / f"{source_id}{ext}").write_bytes(data)

        edits = []
        if pool not in AUTHENTIC_POOLS:
            objects, exclude, stats = split_people(finder(img), img.shape[:2])
            people.update(stats)
            people["photos_with_people"] += stats["people"] > 0
            planned = plan_edits(img.shape[:2], objects, masks_per_photo, rng, exclude)
            for i, e in enumerate(planned):
                name = f"{source_id}_{i}.png"
                Image.fromarray(e.mask).save(out / "masks" / name)
                edits.append(
                    {"mask": name, "edit": e.edit, "shape": e.shape, "obj": e.obj,
                     "prompt": e.prompt, "score": e.score}
                )
                found[e.obj] += 1
        _write_json(plan_path, {
            "source_id": source_id, "pool": pool, "split": assign_split(source_id, pool),
            "file": f"{source_id}{ext}", "crc": zlib.crc32(img.tobytes()),
            "hw": list(img.shape[:2]), "encode": encode, "edits": edits,
        })
    if found:  # many "background" edits mean the finder sees few objects: try --min-score
        print("edits by object:", dict(found.most_common()))
        print("people rule:", dict(people))
    return failed


# ---------------------------------------------------------------- step 2: sample
def load_source(out: Path, plan: dict) -> np.ndarray:
    img = load_rgb(out / "sources" / plan["file"])
    if zlib.crc32(img.tobytes()) != plan["crc"]:
        # A different decoder version would leave a faint mismatch around every patch.
        raise RuntimeError(f"{plan['file']} decodes differently than when it was prepared")
    return img


def _save_sample(out: Path, row: ManifestRow, extra: dict, source=None, sample=None) -> None:
    """Store only the pixels the sample changed, as an RGBA patch (alpha = edit support)."""
    if sample is not None:
        touched = (sample.image != source).any(axis=-1) | (sample.edit_map > 0)
        ys, xs = np.nonzero(touched)
        if ys.size:  # a decoy can come out identical to its source
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            alpha = touched[y0:y1, x0:x1, None]
            rgba = np.concatenate([sample.image[y0:y1, x0:x1] * alpha, alpha * np.uint8(255)], -1)
            Image.fromarray(rgba.astype(np.uint8)).save(out / "patches" / f"{row.sample_id}.png")
            extra = extra | {"patch_yx": [int(y0), int(x0)]}
        extra = extra | {"meta": sample.meta}
    _write_json(out / "samples" / f"{row.sample_id}.json", asdict(row) | extra)


def load_sample(out: Path, record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild (image uint8 HxWx3, edit_map float32 HxW) from a manifest record."""
    img = load_source(out, _read_json(out / "plans" / f"{record['source_id']}.json"))
    edit_map = np.zeros(img.shape[:2], np.float32)
    if "patch_yx" in record:
        with Image.open(out / "patches" / f"{record['sample_id']}.png") as im:
            patch = np.asarray(im)
        y, x = record["patch_yx"]
        box = np.s_[y : y + patch.shape[0], x : x + patch.shape[1]]
        on = patch[..., 3] > 0
        img[box][on] = patch[..., :3][on]
        if record["kind"] == "positive":
            edit_map[box] = on
    return img, edit_map


def _pick_donor(plan: dict, plans: list[dict], rng: np.random.Generator) -> dict | None:
    """Another photo from the same split, at least as large so any mask region fits."""
    fits = [
        p for p in plans
        if p["split"] == plan["split"] and p["source_id"] != plan["source_id"]
        and p["hw"][0] >= plan["hw"][0] and p["hw"][1] >= plan["hw"][1]
    ]
    return fits[int(rng.integers(len(fits)))] if fits else None


def make_samples(
    out: Path,
    name: str,
    generator: Generator | None,
    shard: str = "0/1",
    context: tuple[float, float] = CONTEXT,
    add_guidance: float | None = None,
    add_strength: float | None = None,
    only: tuple[str, ...] = EDIT_TYPES,
) -> None:
    """Positives for generator ``name``, or all negatives when ``name`` is 'none'.

    ``add_guidance`` and ``add_strength`` apply to 'add' edits only (None = model default).
    ``only`` limits which edit types are made, e.g. for a quick comparison of settings.
    """
    for d in ("samples", "patches"):
        (out / d).mkdir(parents=True, exist_ok=True)
    plans = [_read_json(p) for p in sorted((out / "plans").glob("*.json"))]
    if not plans:  # a missing folder globs as empty; never "succeed" at doing nothing
        raise FileNotFoundError(f"no plans in {out / 'plans'}: run prepare first")
    for plan in _shard(plans, shard):
        sid, split = plan["source_id"], plan["split"]
        base = {"source_id": sid, "pool": plan["pool"], "split": split}
        if name == "none":
            row = ManifestRow(f"{sid}_pristine", kind="neg_pristine", **base)
            _save_sample(out, row, {})
        elif name not in ALLOWED_GENERATORS[split]:
            continue

        source = None
        for i, edit in enumerate(plan["edits"]):
            if edit["edit"] not in only or (name in PROMPT_FREE and edit["edit"] == "add"):
                continue
            kinds = ("neg_resample", "neg_splice") if name == "none" else ("positive",)
            for kind in kinds:
                tag = kind if name == "none" else name
                sample_id = f"{sid}_{i}_{tag}"
                if (out / "samples" / f"{sample_id}.json").exists():
                    continue
                rng = _rng(sample_id)
                donor_plan = _pick_donor(plan, plans, rng) if kind == "neg_splice" else None
                if kind == "neg_splice" and donor_plan is None:
                    print(f"skip {sample_id}: no donor photo in {split} is large enough")
                    continue
                if source is None:
                    source = load_source(out, plan)
                mask = np.asarray(Image.open(out / "masks" / edit["mask"])).astype(bool)
                res = GEN_RESOLUTION.get(name) or int(rng.choice([512, 1024]))
                seed = int(rng.integers(2**31))

                settings = {
                    "guidance": add_guidance if edit["edit"] == "add" else None,
                    "strength": add_strength if edit["edit"] == "add" else None,
                    "negative": edit["obj"] if edit["edit"] == "remove" else "",
                }

                def inpaint(rgb, m, prompt=edit["prompt"], seed=seed, kw=settings):
                    return generator(rgb, m, prompt, seed, **kw)

                sample = build_sample(
                    source, kind, rng, mask=mask, inpaint_fn=inpaint,
                    gen_cfg=GenScaleConfig(gen_resolution=res, context_range=tuple(context)),
                    donor=load_source(out, donor_plan) if donor_plan else None,
                    degrade=False,
                )
                row = ManifestRow(
                    sample_id, kind=kind, generator=None if name == "none" else name,
                    donor_source_id=donor_plan["source_id"] if donor_plan else None, **base,
                )
                info = {k: edit[k] for k in ("edit", "shape", "obj", "prompt")}
                info["score"] = edit.get("score")  # plans before trial #5 have none
                info |= {"seed": seed, "context": list(context), "guidance": settings["guidance"],
                         "strength": settings["strength"]}
                _save_sample(out, row, info, source, sample)


# ---------------------------------------------------------------- step 3: manifest
def write_manifest(out: Path) -> str:
    """Check every sample for split leakage, then write manifest.jsonl. Returns its hash."""
    records = [_read_json(p) for p in sorted((out / "samples").glob("*.json"))]
    rows = [ManifestRow(**{k: r[k] for k in ManifestRow.__dataclass_fields__}) for r in records]
    validate_manifest(rows)
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    for key, n in sorted(Counter((r.split, r.kind, r.generator or "-") for r in rows).items()):
        print(f"{n:6d}  {' / '.join(key)}")
    return manifest_hash(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--sources", type=Path, required=True, help="image folder or RAISE CSV")
    p.add_argument("--pool", choices=list(POOL_FRACTIONS), required=True)
    p.add_argument("--limit", type=int, help="use only the first N photos")
    s = sub.add_parser("sample")
    s.add_argument("--generator", choices=["none", *GEN_RESOLUTION], required=True)
    s.add_argument("--context", type=float, nargs=2, default=CONTEXT, metavar=("LO", "HI"),
                   help="crop side / mask side, drawn at random in [LO, HI]")
    s.add_argument("--add-guidance", type=float, help="prompt strength for 'add' edits")
    s.add_argument("--add-strength", type=float,
                   help="0-1, how much of 'add' edits is repainted (1 = from scratch)")
    s.add_argument("--only", nargs="+", choices=EDIT_TYPES, default=EDIT_TYPES,
                   help="make only these edit types")
    for q in (p, s):
        q.add_argument("--shard", default="0/1", help="i/n: do every n-th photo (one per GPU)")
        q.add_argument("--device", default="cuda")
    for q in (p, s, sub.add_parser("manifest")):
        q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.cmd == "prepare":
        sources = _shard(list_sources(a.sources)[: a.limit], a.shard)
        finder = None if a.pool in AUTHENTIC_POOLS else load_finder(
            a.device,
            labels=tuple(lb for lb in LABELS if lb not in SKIP_LABELS.get(a.pool, ())),
        )
        failed = prepare(a.out, sources, a.pool, finder)
        print(f"prepared {len(sources) - failed} of {len(sources)} photos")
        if failed:
            raise SystemExit(f"{failed} photo(s) failed; run the same command to retry them")
    elif a.cmd == "sample":
        gen = None if a.generator == "none" else load_generator(a.generator, a.device)
        if max(a.context) > MAX_CONTEXT:
            raise SystemExit(f"--context above {MAX_CONTEXT} makes strokes too thin to draw")
        make_samples(a.out, a.generator, gen, a.shard, a.context, a.add_guidance,
                     a.add_strength, tuple(a.only))
    else:
        print("manifest hash:", write_manifest(a.out))


if __name__ == "__main__":
    main()

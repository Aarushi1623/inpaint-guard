"""Split assignment by source photo, plus a leakage validator for the manifest.

Assignment uses a salted SHA-256 of ``source_id`` rather than a seeded shuffle, so
adding new photos never moves existing ones between splits (stable under growth).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

SPLIT_SALT = "inpaint-guard/v1"

# Which generators may appear in which split (DESIGN.md §5). None = authentic / decoy.
ALLOWED_GENERATORS: dict[str, set[str | None]] = {
    "train": {"sd2", "sdxl", "lama", None},
    "val": {"sd2", "sdxl", "lama", None},
    "test_id": {"sd2", "sdxl", "lama", None},
    "test_ood": {"flux_fill", "kandinsky", None},
    "calib": {None},
    "test_fp": {None},
}

# Source pools map to the splits they may feed. RAISE is hash-split three ways; the
# OOD and phone/car-damage pools are disjoint photo collections.
POOL_FRACTIONS: dict[str, list[tuple[str, float]]] = {
    "raise": [("train", 0.80), ("val", 0.10), ("test_id", 0.10)],
    "ood_sources": [("test_ood", 1.0)],
    "phone_real": [("calib", 0.5), ("test_fp", 0.5)],
    "car_damage": [("calib", 0.5), ("test_fp", 0.5)],
}


class SplitLeakageError(ValueError):
    pass


def _unit_hash(key: str, salt: str = SPLIT_SALT) -> float:
    d = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(d[:8], "big") / 2**64


def assign_split(source_id: str, pool: str, salt: str = SPLIT_SALT) -> str:
    u = _unit_hash(f"{pool}/{source_id}", salt)
    acc = 0.0
    for name, frac in POOL_FRACTIONS[pool]:
        acc += frac
        if u < acc:
            return name
    return POOL_FRACTIONS[pool][-1][0]


@dataclass(frozen=True)
class ManifestRow:
    sample_id: str
    source_id: str
    pool: str
    split: str
    kind: str  # positive | neg_pristine | neg_splice | neg_resample
    generator: str | None = None
    donor_source_id: str | None = None


def validate_manifest(rows: Iterable[ManifestRow]) -> None:
    """Raise SplitLeakageError on any source/generator/donor leakage."""
    rows = list(rows)
    split_of: dict[str, str] = {}
    errors: list[str] = []
    for r in rows:
        prev = split_of.setdefault(r.source_id, r.split)
        if prev != r.split:
            errors.append(f"source {r.source_id} in both {prev} and {r.split}")
        if r.split != assign_split(r.source_id, r.pool):
            errors.append(f"{r.sample_id}: pool {r.pool} source {r.source_id} not in {r.split}")
        if r.generator not in ALLOWED_GENERATORS[r.split]:
            errors.append(f"{r.sample_id}: generator {r.generator} not allowed in {r.split}")
        if (r.kind == "positive") != (r.generator is not None):
            errors.append(f"{r.sample_id}: kind {r.kind} inconsistent with generator {r.generator}")
    for r in rows:
        if r.kind == "neg_splice":
            d = r.donor_source_id
            if split_of.get(d) != r.split:  # unknown or missing donor fails too
                errors.append(f"{r.sample_id}: donor {d} not from split {r.split}")
    if errors:
        raise SplitLeakageError("; ".join(errors[:20]) + (" ..." if len(errors) > 20 else ""))


def manifest_hash(rows: Iterable[ManifestRow]) -> str:
    """Order-independent hash of the manifest, logged to W&B with every run."""
    lines = sorted(json.dumps(asdict(r), sort_keys=True) for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()

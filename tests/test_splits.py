from __future__ import annotations

import pytest

from inpaint_guard.data.splits import (
    ManifestRow,
    SplitLeakageError,
    assign_split,
    manifest_hash,
    validate_manifest,
)


def test_assignment_is_deterministic_and_roughly_proportional():
    ids = [f"r{i:05d}" for i in range(5000)]
    a = [assign_split(i, "raise") for i in ids]
    assert a == [assign_split(i, "raise") for i in ids]
    frac_train = a.count("train") / len(a)
    assert 0.77 < frac_train < 0.83


def test_ood_pool_never_lands_in_train():
    assert {assign_split(f"o{i}", "ood_sources") for i in range(500)} == {"test_ood"}


def _row(**kw):
    base = dict(sample_id="s", source_id="a", pool="raise", split="train", kind="positive",
                generator="sd2")
    base.update(kw)
    return ManifestRow(**base)


def test_validator_rejects_source_in_two_splits():
    with pytest.raises(SplitLeakageError, match="both"):
        validate_manifest([_row(sample_id="1"), _row(sample_id="2", split="val")])


def test_validator_rejects_heldout_generator_in_train():
    with pytest.raises(SplitLeakageError, match="flux_fill"):
        validate_manifest([_row(generator="flux_fill")])


@pytest.mark.parametrize("generator", ["sdxl", "lama"])
def test_validator_rejects_train_generator_in_ood(generator):
    with pytest.raises(SplitLeakageError, match=generator):
        validate_manifest([_row(split="test_ood", pool="ood_sources", generator=generator)])


def test_validator_accepts_lama_in_train():
    validate_manifest([_row(generator="lama")])


def test_validator_rejects_cross_split_splice_donor():
    rows = [
        _row(sample_id="1", source_id="a", split="train"),
        _row(sample_id="2", source_id="b", split="val", kind="neg_pristine", generator=None),
        _row(sample_id="3", source_id="a", split="train", kind="neg_splice", generator=None,
             donor_source_id="b"),
    ]
    with pytest.raises(SplitLeakageError, match="donor"):
        validate_manifest(rows)


def test_validator_rejects_source_outside_its_pools_split():
    with pytest.raises(SplitLeakageError, match="ood_sources"):
        validate_manifest([_row(pool="ood_sources")])  # OOD photo placed in train
    with pytest.raises(SplitLeakageError, match="raise"):
        validate_manifest([_row(split="test_ood", generator="flux_fill")])  # RAISE photo in OOD


def test_validator_rejects_donor_missing_from_manifest():
    with pytest.raises(SplitLeakageError, match="donor"):
        validate_manifest([_row(kind="neg_splice", generator=None, donor_source_id="unlisted")])


def test_validator_accepts_clean_manifest_and_hash_is_order_independent():
    rows = [
        _row(sample_id="1", source_id="a"),
        _row(sample_id="2", source_id="r0", kind="neg_splice", generator=None, donor_source_id="a"),
        _row(sample_id="3", source_id="c", split="test_ood", pool="ood_sources",
             generator="kandinsky"),
    ]
    validate_manifest(rows)
    assert manifest_hash(rows) == manifest_hash(list(reversed(rows)))

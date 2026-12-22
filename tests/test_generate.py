"""Dataset generation end to end, with fake models standing in for the real ones."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import textured_image
from PIL import Image
from scipy.ndimage import distance_transform_edt

from inpaint_guard.data import generate as g
from inpaint_guard.data.generators import GEN_RESOLUTION, block_mask
from inpaint_guard.data.inpaint_crop import GenScaleConfig
from inpaint_guard.data.masks import (
    MAX_CONTEXT,
    MAX_MASK_PIXELS,
    MIN_GEN_STROKE,
    MIN_MASK_PIXELS,
    REMOVE_PROMPT,
    blob_wobble,
    clean_object,
    damage_mask,
    pick_outline,
    plan_edits,
    removal_mask,
    split_people,
)


def fake_finder(rgb):
    m = np.zeros(rgb.shape[:2], bool)
    m[60:200, 80:260] = True
    return [("car", m, 0.9)]


def fake_model(rgb, mask, prompt, seed, **_):
    return (255 - rgb).astype(np.uint8)  # changes every pixel, like a VAE


@pytest.fixture
def dataset(tmp_path):
    src, out = tmp_path / "src", tmp_path / "ds"
    src.mkdir()
    for i in range(6):
        img = textured_image(np.random.default_rng(i), 300, 400)
        Image.fromarray(img).save(src / f"p{i}.png")
    assert g.prepare(out, g.list_sources(src), "raise", fake_finder) == 0
    return src, out


def _records(out):
    return [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]


def test_full_run_rebuilds_samples_with_no_leak(dataset):
    _, out = dataset
    for name in ("none", "sd2", "lama"):
        g.make_samples(out, name, fake_model)
    digest = g.write_manifest(out)  # also validates the splits
    records = _records(out)
    assert {r["kind"] for r in records} >= {"positive", "neg_pristine", "neg_resample"}

    for r in records:
        plan = json.loads((out / "plans" / f"{r['source_id']}.json").read_text())
        src = g.load_source(out, plan)
        img, edit_map = g.load_sample(out, r)
        if r["kind"] == "positive":
            assert edit_map.sum() == r["meta"]["support_pixels"]
            assert np.array_equal(img[edit_map == 0], src[edit_map == 0])
            assert (img != src).any()
        else:
            assert edit_map.max() == 0
            # A resample decoy may equal its source when the crop was only enlarged and shrunk.
            if r["kind"] != "neg_resample":
                assert (img != src).any() == (r["kind"] == "neg_splice")

    # Re-running everything is a no-op: same files, same hash.
    before = {p: p.stat().st_mtime_ns for p in (out / "patches").iterdir()}
    for name in ("none", "sd2", "lama"):
        g.make_samples(out, name, fake_model)
    assert before == {p: p.stat().st_mtime_ns for p in (out / "patches").iterdir()}
    assert g.write_manifest(out) == digest


def test_saved_sample_equals_direct_pipeline_output(dataset, monkeypatch):
    """The RGBA patch must reproduce build_sample() exactly, for every kind."""
    _, out = dataset
    direct = {}
    real_save = g._save_sample

    def spy(out_, row, extra, source=None, sample=None):
        if sample is not None:
            direct[row.sample_id] = sample
        real_save(out_, row, extra, source, sample)

    monkeypatch.setattr(g, "_save_sample", spy)
    g.make_samples(out, "none", None)
    g.make_samples(out, "sd2", fake_model)
    g.write_manifest(out)
    kinds = set()
    for r in _records(out):
        if r["sample_id"] in direct:
            img, edit_map = g.load_sample(out, r)
            assert np.array_equal(img, direct[r["sample_id"]].image)
            assert np.array_equal(edit_map, direct[r["sample_id"]].edit_map)
            kinds.add(r["kind"])
    assert kinds == {"positive", "neg_resample", "neg_splice"}


def test_sharding_gives_the_same_dataset(dataset, tmp_path):
    src, out = dataset
    other = tmp_path / "sharded"
    g.prepare(other, g.list_sources(src), "raise", fake_finder)
    g.make_samples(out, "sd2", fake_model)
    for shard in ("1/2", "0/2"):
        g.make_samples(other, "sd2", fake_model, shard)
    files = [{p.name: p.read_bytes() for p in (d / "patches").iterdir()} for d in (out, other)]
    assert files[0] == files[1]


def test_lama_never_adds_damage_and_heldout_generator_skips_train(dataset):
    _, out = dataset
    g.make_samples(out, "lama", fake_model)
    g.make_samples(out, "kandinsky", fake_model)  # RAISE photos only feed train/val/test_id
    recs = [json.loads(p.read_text()) for p in (out / "samples").iterdir()]
    assert recs and {r["generator"] for r in recs} == {"lama"}
    assert "add" not in {r["edit"] for r in recs}


def test_authentic_pool_keeps_original_bytes_and_makes_no_fakes(tmp_path):
    src, out = tmp_path / "src", tmp_path / "ds"
    src.mkdir()
    Image.fromarray(textured_image(np.random.default_rng(0))).save(src / "a.jpg", quality=80)
    g.prepare(out, g.list_sources(src), "car_damage", None)
    assert (out / "sources" / "a.jpg").read_bytes() == (src / "a.jpg").read_bytes()
    g.make_samples(out, "none", None)
    g.write_manifest(out)
    assert [r["kind"] for r in _records(out)] == ["neg_pristine"]


def test_broken_photo_is_reported_and_retried(tmp_path):
    src, out = tmp_path / "src", tmp_path / "ds"
    src.mkdir()
    (src / "bad.jpg").write_bytes(b"not an image")
    assert g.prepare(out, g.list_sources(src), "raise", fake_finder) == 1
    Image.fromarray(textured_image(np.random.default_rng(0), 300, 400)).save(src / "bad.jpg")
    assert g.prepare(out, g.list_sources(src), "raise", fake_finder) == 0


def test_changed_source_is_detected(dataset):
    _, out = dataset
    plan = json.loads(next((out / "plans").iterdir()).read_text())
    with pytest.raises(RuntimeError, match="decodes differently"):
        g.load_source(out, plan | {"crc": plan["crc"] ^ 1})


def test_raise_csv_links(tmp_path):
    f = tmp_path / "raise.csv"
    f.write_text("File,NEF,TIFF\nr1,x,http://193.205.194.113/RAISE/TIFF/r1.TIF\n")
    assert g.list_sources(f) == [("r1", "http://loki.disi.unitn.it/RAISE/TIFF/r1.TIF")]


@pytest.mark.parametrize("shape", ["scratch", "crack", "blob"])
def test_damage_masks_stay_on_the_object_and_under_the_cap(shape):
    region = np.zeros((2400, 3000), bool)
    region[200:2300, 300:2800] = True
    for seed in range(5):
        m = damage_mask(region, shape, np.random.default_rng(seed))
        assert MIN_MASK_PIXELS <= m.sum() <= MAX_MASK_PIXELS
        assert not (m & ~region).any()


def test_edit_mix_and_background_fallback():
    obj = np.zeros((300, 400), bool)
    obj[50:200, 50:250] = True
    edits = [
        e for seed in range(300)
        for e in plan_edits((300, 400), [("car", obj)], 1, np.random.default_rng(seed))
    ]
    share = sum(e.edit == "remove" for e in edits) / len(edits)
    assert 0.22 < share < 0.38
    rng = np.random.default_rng(0)
    background = plan_edits((300, 400), [], 10, rng)
    assert {(e.obj, e.edit, e.prompt) for e in background} == {("background", "retouch", "")}


@pytest.mark.parametrize("shape", ["scratch", "crack"])
@pytest.mark.parametrize("hw", [(3000, 4000), (600, 800)])
def test_strokes_stay_two_latent_blocks_wide_at_the_worst_generation_scale(shape, hw):
    """Thin strokes came out as a blurred line: the generator had < 2 blocks to draw in."""
    region = np.ones(hw, bool)
    for seed in range(5):
        m = damage_mask(region, shape, np.random.default_rng(seed))
        ys, xs = np.nonzero(m)
        extent = max(np.ptp(ys), np.ptp(xs)) + 1
        side = min(extent * MAX_CONTEXT, max(min(hw), extent))
        scale = min(GEN_RESOLUTION.values()) / max(side, GenScaleConfig.min_crop)
        width = 2 * distance_transform_edt(m).max()
        assert width * scale >= MIN_GEN_STROKE - 2  # -2: line rasterisation


def test_block_mask_survives_nearest_8x_downsampling():
    m = np.zeros((64, 64), bool)
    m[:, 13:15] = True  # a 2 px scratch that nearest sampling would miss
    assert not m[::8, ::8].any()
    assert block_mask(m)[::8, ::8].any(axis=1).all()
    assert block_mask(m)[m].all()


def test_people_are_cut_out_and_block_removals():
    hw = (400, 600)
    car, person = np.zeros(hw, bool), np.zeros(hw, bool)
    car[100:300, 100:400] = True
    person[50:350, 380:450] = True  # stands in front of the car's right end
    objects, exclude, stats = split_people([("car", car), ("person", person)], hw)
    assert [o for o, *_ in objects] == ["car"] and objects[0][2] is None
    assert not (objects[0][1] & exclude).any() and exclude[person].all()
    assert stats == {"people": 1, "objects_dropped": 0, "objects_trimmed": 1,
                     "removals_blocked": 1}
    rng = np.random.default_rng(0)
    edits = plan_edits(hw, objects, 50, rng, exclude) + plan_edits(hw, [], 20, rng, exclude)
    assert edits and "remove" not in {e.edit for e in edits}
    assert not any((e.mask & exclude).any() for e in edits)


def test_removal_mask_has_a_wide_margin():
    car = np.zeros((1000, 1000), bool)
    car[300:700, 300:700] = True
    grown = removal_mask(car)
    assert grown[car].all()
    assert grown[500, 300 - 18] and not grown[500, 300 - 24]  # 5% of 400 = 20 px, +-coarse grid


def test_settings_reach_the_model_per_edit_type(dataset):
    _, out = dataset
    calls = []

    def spy(rgb, mask, prompt, seed, guidance=None, negative="", strength=None):
        calls.append((prompt, guidance, negative, strength))
        return fake_model(rgb, mask, prompt, seed)

    g.make_samples(out, "sd2", spy, add_guidance=10.0, add_strength=0.7)
    recs = [json.loads(p.read_text()) for p in (out / "samples").iterdir()]
    by_edit = {r["edit"]: r for r in recs}
    assert by_edit["add"]["guidance"] == 10.0 and by_edit["hide"]["guidance"] is None
    assert by_edit["add"]["strength"] == 0.7 and by_edit["hide"]["strength"] is None
    for prompt, guidance, negative, strength in calls:
        is_add = prompt.startswith("close-up")
        assert (guidance == 10.0) == is_add and (strength == 0.7) == is_add
        assert (negative == "car") == (prompt == REMOVE_PROMPT)


def test_only_and_context_options(dataset, tmp_path):
    _, out = dataset
    g.make_samples(out, "sd2", fake_model, context=(1.2, 1.2), only=("add",))
    recs = [json.loads(p.read_text()) for p in (out / "samples").iterdir()]
    assert recs and {r["edit"] for r in recs} == {"add"}
    assert all(r["context"] == [1.2, 1.2] for r in recs)


def test_sample_fails_loudly_without_plans(tmp_path):
    with pytest.raises(FileNotFoundError, match="run prepare first"):
        g.make_samples(tmp_path / "missing", "sd2", fake_model)


def test_walls_are_never_removed_and_objects_only_once():
    hw = (300, 400)
    wall, car = np.zeros(hw, bool), np.zeros(hw, bool)
    wall[:, :150] = True
    car[100:200, 250:350] = True
    for seed in range(50):
        edits = plan_edits(hw, [("wall", wall), ("car", car)], 6, np.random.default_rng(seed))
        removed = [e.obj for e in edits if e.edit == "remove"]
        assert "wall" not in removed and len(removed) == len(set(removed))


def test_raise_never_looks_for_phones():
    assert "phone" in g.SKIP_LABELS["raise"]


def test_detector_score_reaches_plan_and_sample(dataset):
    _, out = dataset
    plan = json.loads(next((out / "plans").glob("*.json")).read_text())
    assert plan["edits"] and {e["score"] for e in plan["edits"]} == {0.9}
    g.make_samples(out, "sd2", fake_model)
    assert {json.loads(p.read_text())["score"] for p in (out / "samples").iterdir()} == {0.9}


def test_clean_object_keeps_largest_piece_and_fills_holes():
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True
    m[30:35, 30:35] = False  # hole
    m[80:85, 80:85] = True  # stray fragment
    c = clean_object(m)
    assert c[30:35, 30:35].all() and not c[80:85, 80:85].any()


def test_strokes_stay_mostly_on_the_object():
    region = np.zeros((1000, 1000), bool)
    region[300:700, 300:700] = True
    for shape in ("scratch", "crack", "blob"):
        for seed in range(10):
            m = damage_mask(region, shape, np.random.default_rng(seed))
            assert m is None or not (m & ~region).any()


def test_small_objects_get_no_damage_but_can_be_removed():
    hw = (1000, 1000)
    tiny = np.zeros(hw, bool)
    tiny[500:550, 500:550] = True  # 0.25% of the photo
    edits = [e for s in range(100)
             for e in plan_edits(hw, [("chair", tiny, 0.5)], 1, np.random.default_rng(s))]
    assert {e.edit for e in edits} == {"remove", "retouch"}
    assert {e.score for e in edits if e.edit == "remove"} == {0.5}


def test_blob_outline_is_smooth_not_spiky():
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for seed in range(20):
        r = blob_wobble(t, np.random.default_rng(seed))
        assert 0.75 < r.min() and r.max() < 1.25
        assert np.abs(np.diff(r, append=r[:1])).max() < 0.1  # old per-corner noise: up to 0.4


def test_pick_outline_largest_for_walls_and_drops_things_inside_the_box():
    whole, part, speck = (np.zeros((100, 100), bool) for _ in range(3))
    whole[10:90, 10:90] = True
    part[40:60, 40:60] = True
    speck[45:50, 45:50] = True
    c, box = np.stack([part, whole, speck]), [10, 10, 90, 90]
    assert np.array_equal(pick_outline(c, np.array([0.9, 0.5, 0.1]), box, surface=True), whole)
    assert np.array_equal(pick_outline(c, np.array([0.1, 0.9, 0.2]), box, surface=False), whole)
    assert pick_outline(c, np.array([0.9, 0.5, 0.1]), box, surface=False) is None  # 6% of box

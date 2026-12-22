# PROGRESS — inpaint-guard

Running log of what's done, newest phase at the bottom. Claude appends here after each completed step.
Decisions live in [DESIGN.md](DESIGN.md), and standing rules in [CLAUDE.md](CLAUDE.md). This file records **what was built and verified**.

**Current status:** Phase 1b: all pre-trial-#5 fixes made · **Next:** Kaggle trial #5 (SDXL strength 1.0 / 0.75 / 0.6 + removal and people check)

---

## Phase 0: Design ✅
**2026-12-13**
- Created `CLAUDE.md` with the workflow rules (no git/GitHub actions, role split, phased gates) and the full project spec.
- Drafted `DESIGN.md`, a one-page design covering problem/user, non-goals, I/O contract, threat model, data and splits, metrics, and architecture. It raised 9 open issues for the owner.

**2026-12-16: owner decisions locked into DESIGN.md (approved)**
1. Patch = fixed 16×16 px at native resolution; the heatmap is resized to 32×32 for display only.
2. The edit region is the blend support (α > 0, including the feather band). It drives both the labels and the zero-diff assertion.
3. Non-goals: manual real-photo splicing, fully synthetic images. Real-on-real negatives are kept as seam decoys.
4. Soft per-patch edited-fraction targets (BCE). The >30% cutoff is applied only at eval, with a 20/30/50% sensitivity check.
5. Phone-like JPEG/HEIC pre-encode of RAISE sources before inpainting. τ is calibrated on real smartphone and car-damage photos.
6. Randomized generation scale, plus resized-real decoy negatives.
7. Top-k = top 1% of patches (floor 4). Ablate 0.5/1/2%/max.
8. Flux Fill test set generated on Kaggle/Colab or cloud GPU. The public demo uses only CC0 or self-captured photos.
9. Object-overlap detector deferred to v2.
- Cache key = SHA-256 + `model_version` + `preprocess_version`.
- Metric targets set (in-domain F1 ≥ 0.75 / IoU ≥ 0.60 / AUC ≥ 0.90; cross-generator 0.60 / 0.45 / 0.80; FPR ≤ 5%; p95 latency < 1.5 s GPU, < 4 s CPU).
- `CLAUDE.md` synced to match the approved DESIGN.md.

---

## Phase 1a: Repo skeleton + pixel pipeline ✅ (awaiting owner review)
**2026-12-16**

**Skeleton**
- `pyproject.toml` (uv + hatchling, `src/` layout, deps: numpy, scipy, pillow, pillow-heif; dev: pytest, ruff), `.python-version` (3.12), `.gitignore` (data/weights/wandb excluded for licensing), `README.md`.
- `versions.py`: `PREPROCESS_VERSION`, `PATCH_SIZE = 16`.

**Data pipeline (`src/inpaint_guard/data/`)**
| Module | What it does |
|---|---|
| `imageio.py` | Decodes JPEG/PNG/HEIC to uint8 RGB, applying EXIF orientation first |
| `blending.py` | Hard paste; truncated-Gaussian feather (support = mask dilated by r exactly); custom sparse Poisson solver |
| `compositing.py` | Writes pixels only inside the support; `LeakageError` check (survives `python -O`) |
| `inpaint_crop.py` | Context crop → resize to generator res → inpaint → resize back; identity generator produces resampling decoys |
| `negatives.py` | Real-on-real splice decoys through the same compositor |
| `degradations.py` | Phone pre-encode, JPEG/resize contract, social-media sim; image and edit map resized together |
| `labels.py` | Per-16 px-patch edited fraction (partial edge patches handled); eval binarisation |
| `pipeline.py` | `build_sample()`: one sample end to end (positive / pristine / splice / resample) |
| `splits.py` | Salted-hash split by source ID; validator for source, generator and donor leakage; manifest hash |

**Tests (`tests/`)**: 93 passing
- Zero diff outside the support for every blend mode × 10 seeds × interior and border masks, with a "generated" image that differs at every pixel.
- The leakage check catches a single 1-LSB change.
- Feather support exactly equals the square dilation by the radius. Hard and Poisson support equal the mask.
- Negatives have all-zero targets. Degraded labels stay aligned, and area is preserved after resize.
- Split validator rejects source overlap, held-out generators in train, train generators in OOD, and cross-split donors.

**Environment**
- `uv` installed. `uv sync` created `.venv` (Python 3.12.3, numpy 2.5.5, pillow 13.0.0, scipy 1.18.1, pillow-heif 1.9.0) and `uv.lock`.
- `uv run pytest`: 93 passed.
- Pylance strict mode reverted to default in VS Code user settings.

**Open for Phase 1b (owner decisions pending)**
- [x] Car-damage dataset for Test-FP/Calib: CarDD (2026-12-20)
- [x] Source photos for Test-OOD: CC0 photos, no own phone photos (2026-12-20); exact collection to be chosen
- [x] Mask strategy (approved 2026-12-20: ~70% damage-shaped inside object masks, ~30% removal)
- [x] RAISE-1k, not 8k (2026-12-20) (adds `rawpy` for raw decoding)

**2026-12-17: audit fix — split validator leakage holes**
- `validate_manifest` now rejects a row whose split differs from `assign_split(source_id, pool)` (previously an OOD photo could sit in `train`, or a RAISE photo in `test_ood`).
- Splice donors must appear in the manifest in the same split (previously an unlisted donor passed).
- Tests: +2 (`test_validator_rejects_source_outside_its_pools_split`, `test_validator_rejects_donor_missing_from_manifest`); clean-manifest fixture now uses a source that hashes to `train`. `uv run pytest`: 95 passed.
- Still open from the audit: thin-mask label noise (#2), Poisson cost (#3), long-scratch crop (#4, owner decision), HEIC fallback (#5), feather-band labels (#6, owner decision), decoder tests (#7).

**2026-12-19: audit fixes #2, #3, #5, #7–#10**
- #2 `inpaint_crop.py`: mask shrunk to generator res with BOX + `> 0` (any coverage), not NEAREST. Thin scratches no longer vanish; un-repainted-but-labelled mask pixels went 19% → 0% on a 4 px × 1000 px scratch. New test `test_thin_scratch_is_fully_repainted_at_low_generation_scale` (fails on the old code).
- #3 `blending.py`: Poisson `splu` uses `permc_spec="MMD_AT_PLUS_A"`, 2–2.5× faster (1M px: 17.6 s → 7.2 s; 2.25M px: 65 s → 33 s). Still superlinear; marked `shortcut:`. A mask-size cap was not added, since it would change the blend mix.
- #5: `pillow-heif` imported unconditionally (it's a required dep). Removed `HEIF_AVAILABLE`, the silent JPEG fallback, and the test skip.
- #7 `imageio.py`: 16-bit PNGs are scaled to 8-bit, not clipped to white. `PREPROCESS_VERSION` 0.1.0 → 0.1.1. New `tests/test_imageio.py` (EXIF orientation, 16-bit).
- #8: ruff clean (long lines wrapped, imports sorted, `ContractConfig` marked immutable for B008 in `pyproject.toml`).
- #9: `_pick` reused in `inpaint_crop.py` and `blending.py` (same RNG draws, so determinism is unchanged).
- #10: deleted the no-op `test_leakage_error_survives_python_O`.
- `uv run pytest`: 97 passed. `uv run ruff check .`: clean.
- Owner decided #4 and #6 the same day (both recorded in DESIGN.md §5):
  - #4 rectangular crops: `context_box` returns `(y0, x0, h, w)`. It is square when the mask fits (same RNG draws as before). A mask longer than the short side gets a crop spanning the short side. `generate_full` feeds the generator ~r² px at the crop aspect, sides multiples of 64. `InpaintFn` is now any HxW, and meta `crop` is `[y0, x0, h, w]` plus `gen_size`. A 3200 px scratch on 4000×3000 used to raise; now the crop is 3000×3230 and the generator input 960×1088. New test `test_scratch_longer_than_short_side_gets_rectangular_crop`.
  - #6 feather: outside the mask, alpha < `FEATHER_MIN_ALPHA` (0.05) is set to 0, while mask pixels keep any alpha, so an isolated mask pixel stays in the support. Unchanged-but-labelled band pixels went 2,792 → 0 (colour diff 20, r = 15). The feather-support test was rewritten, and `test_isolated_mask_pixel_stays_in_feather_support` was added.
- Final: `uv run pytest`: 99 passed. `uv run ruff check .`: clean.

---

## Phase 1b: Generators, masks, dataset scripts ⏳
**2026-12-20: LaMa added as a training generator (owner decision); fourth generator shortlisted**
- Why: SD2 and SDXL are close relatives, so the detector could learn Stable Diffusion traces instead of AI edits in general.
- `splits.py`: `lama` allowed in train / val / test_id and rejected in test_ood. DESIGN.md §5-6 and CLAUDE.md §4 updated.
- `uv run pytest` equivalent in `.venv`: 101 passed. Ruff clean. The LaMa wrapper itself is not written yet.
- Shortlist, judged by image decoder (a shared decoder means shared traces):
  - Qwen-Image + InstantX inpainting ControlNet: own decoder, Apache-2.0, takes prompts. ~41 GB transformer, so it needs 4-bit on 16 GB; untested.
  - SD3-medium + alimama inpainting ControlNet: 16-channel decoder, takes prompts, ~4 GB transformer + ~4 GB ControlNet. Gated, non-commercial research licence.
  - Rejected: Kolors (decoder file identical to SDXL's), Z-Image (decoder config names flux-dev), FLUX.2 (Flux family), Moebius (decoder config matches SDXL's, no prompt).
- [x] Fourth generator: skipped by owner. Training uses SD2, SDXL and LaMa.
- [x] All GPU work moves to Kaggle (this laptop has no NVIDIA GPU). DESIGN.md updated.
- `.gitignore`: `data/` also matched `src/inpaint_guard/data/`, so the pipeline could be missing from GitHub. Now `/data/`. Also ignores `.playwright-mcp/`.

**2026-12-20: dataset generation code**
- Owner decision: calibrate on CarDD only and limit the FPR claim to cars.
- `masks.py`: OWLv2 + SAM object finder; scratch / crack / blob masks; ~70% damage-shaped, ~30% removal; background fallback.
- `generators.py`: SD2, SDXL, LaMa and Kandinsky behind one call. The mask sent to diffusion models is grown to 8x8 blocks so thin scratches are repainted.
- `generate.py`: resumable `prepare` / `sample` / `manifest` CLI with `--shard` for two GPUs, plus `load_sample()` for training.
- `degradations.py`: `phone_preencode` now returns the encoded file, so the exact file can be stored.
- Checked on this laptop (CPU): real LaMa on PyTorch 2.6 and 2.16; diffusion and detector wrappers with tiny random models. About 2-3 s of CPU work per 12 MP sample, excluding the model.
- Not checked yet: real SD2 / SDXL / Kandinsky / OWLv2 / SAM weights, anything on a GPU, and the real RAISE CSV and TIFFs.
- [ ] Flux Fill wrapper (gated, needs quantization)
- [ ] Choose the CC0 photo collection for Test-OOD
- [ ] Review the trial's fakes by eye before generating the full set

**2026-12-21: SD2 trial #1 reviewed; masks reworked (owner chose option A, "make it a convincing AI edit")**
- What the trial showed: every edit fell back to "surface" (no object found), so prompts asked for dents on blossoms and people. Scratches came out as a blurred line, because a 20-30 px stroke shrank to 4-14 px at SD2's 512 px, only 1-2 of SD2's 8 px blocks. The prompt also read "surface surface".
- `masks.py`: strokes are now brush bands, 3-8% of the object's size, and at least `stroke_width()`, which keeps >= 16 px (2 blocks) at the smallest generator resolution and widest crop. The generator draws the scratch inside the band; the whole band is the label. Cracks use 2-4 branches (was 3-6). Edits cover ~1-5% of a 12 MP photo.
- No object found: only a `retouch` edit (empty prompt, content-aware fill) on the background; no damage drawn on sky or leaves. This replaces the "surface" fallback.
- Finder cutoff 0.3 -> 0.1 by default, with `prepare --min-score`. prepare prints edits per object.
- `generators.py`: diffusion prompts get ", realistic photo" plus a negative prompt (painting, cartoon, text, watermark, smudge, deformed).
- New test: strokes stay >= 2 blocks wide at the worst generation scale. `uv run pytest`: 118 passed. Ruff clean.
- Kaggle: the first trial's data was lost because persistence was off.
- Not checked: whether SD2 now draws convincing scratches, and whether 0.1 finds real objects or junk on RAISE photos. Trial #2 answers both.
- [ ] Trial #2: check the edits-per-object count and view the fakes before the full run

**2026-12-21: SD2 trial #2 reviewed; fixes 1-4 (owner approved)**
- Trial #2: 99 edits (21 add, 22 hide, 18 remove, 38 retouch); objects found for 62%. Wall hides and one car removal looked convincing. Problems: "add" edits rarely showed the damage, and edits were 2-6x blurrier than the photo. SD2 repainted a removed black car as a white car. "Phone" detections at 0.1 were people (a face, a hand, an umbrella).
- Cause of the blur: crops were 1.5-4x the mask, shrunk to SD2's 512 px and scaled back up. With the band only a small part of the crop, SD2 copied the surroundings and ignored the prompt.
- Fix 1: crop 1.2-2x the mask by default, with `sample --context LO HI`. Mask stroke width now uses a fixed worst case (`MAX_CONTEXT = 4`), so changing `--context` never changes the masks.
- Fix 2: `sample --add-guidance` (prompt strength for 'add' edits only). Default stays the model's own (7.5 for SD2) until trial #3 decides.
- Fix 3: removal masks add ~5% of the object's size (was 8 px); the object's name goes in the negative prompt.
- Fix 4: the finder also detects people. `split_people` cuts them (plus 1% of the short side) out of every object and background mask; objects whose removal mask touches a person are not removed. prepare prints "people rule" counts.
- `sample --only add ...` limits a run to some edit types, for quick comparisons. Samples record `context` and `guidance`.
- Speed: margins use a coarse grid for large radii (error < radius/8 px). Planning a 12 MP photo with a person went 6.3 s -> 1.3 s on this laptop.
- New tests: people rule, removal margin, per-edit settings reaching the model, `--only`/`--context`. `uv run pytest`: 122 passed. Ruff clean.
- Not checked: real OWLv2 "person" detection quality, and whether guidance 10 or tighter crops make SD2 draw believable damage. Trial #3 answers this.
- [ ] Trial #3: pick crop range and guidance by eye. If no setting gives believable damage, leave 'add' edits mainly to SDXL.

**2026-12-21: SD2 trial #3 reviewed (crop 1.5-4 vs 1.2-2, guidance 7.5 vs 10, same 21 'add' edits and seeds)**
- Guidance 7.5 vs 10: no visible difference in any of the ~21 rows. Keep the model default.
- Crop: no consistent winner. Only ~4 of 21 edits showed damage: a chipped hole in stone (old crop), rubble in bricks and a crack in a fresco (new crop), and cartoonish white stripes on wood (old crop). New crops are sharper; old crops are blockier on large masks. Keep the 1.2-2 default.
- Exit rule met: SD2 does not draw believable damage at any setting. Its 'add' samples remain valid positives (the pixels were regenerated), but convincing damage must come from SDXL. Not yet tested.
- "Phone" at a 0.1 cutoff is still junk (an umbrella handle between two people); the people rule did not catch it.
- Removal check inconclusive: the one image shown was a background edit (my viewer hard-coded "remove" in the title).
- [ ] Trial #4: SDXL on the same 'add' edits; removal-only viewer; owner to decide on "phone" for RAISE
- Trial #4 attempt: `/kaggle/working/ds3` was gone after a restart, so `sample` found no plans and silently did nothing. `make_samples` now raises "no plans ... run prepare first". New test; `uv run pytest`: 123 passed. Ruff clean.

**2026-12-23: trial #4 reviewed (SD2 vs SDXL on the same 20 'add' edits; SD2 removals)**
- prepare: 50 of 50 photos. Edits: background 46, wall 24, car 13, table 8, chair 5, phone 4. People rule: 218 people in 27 photos; 6 objects dropped, 29 trimmed, 30 removals blocked.
- SDXL 'add': about 2 of 20 visible, and both look wrong: flat fills in the exact mask shape (a dark "stain", a grey band on a table). Others show nothing or speckle artifacts. SD2 again gave the best two (hole in stone, rubble in bricks). Exit rule: the generator is not the problem.
- Removals (13, SD2): mostly convincing (cars by the fence, at the hotel, in the row; a table). Bad: removing a "wall" (ruins) hallucinates new buildings, and a drainpipe labelled "wall" left a dark blob. One wall removal was planned twice with the same mask.
- People rule misses partial people: a "phone" stain landed on a hand, and an edit sat on a stroller next to a child. All 4 phone edits were again junk.
- Saved as trial4.tar (241 MB).
- [ ] Owner: how to handle 'add' edits; drop "phone" for RAISE; no removal of walls

**2026-12-23: SDXL strength experiment (option B) + four fixes (owner approved)**
- `sample --add-strength S`: 'add' edits only. Below 1, the generator starts from the noised original instead of pure noise, so damage builds on the real surface and the flat mask-shaped fills from trial #4 should not appear.
- 'add' prompts now describe the whole crop ("close-up photo of a wall with a large dent").
- Fixes: "phone" is not searched for in RAISE (`SKIP_LABELS`); walls are never removed (`NOT_REMOVABLE`); each object is removed at most once per photo; the people rule also detects "hand" and "child".
- Tests: walls/once-only removal, phone skip, strength reaching the model for 'add' only. Removal-share test now plans one edit per photo. `uv run pytest`: 125 passed. Ruff clean.
- Exit rule for trial #5: if no strength gives believable damage, fall back to option A (keep 'add' edits as subtle regenerations).
- [ ] Trial #5 on Kaggle

**2026-12-23: label and mask-quality fixes (owner approved, before trial #5)**
- Owner's finding: objects labelled where none exist, and masks too small or oddly shaped.
- Per-label detector cutoffs (`MIN_SCORE`): wall and people 0.1, objects 0.3. Replaces `prepare --min-score`. Each edit stores the detector score in the plan and sample.
- `clean_object`: largest piece, holes filled. Strokes must lie >= 80% on the object (`MIN_INSIDE`). Damage only on objects >= 1% of the photo; smaller ones can still be removed.
- SAM outlines are enlarged smoothly (bilinear, then threshold) instead of nearest-neighbour, which left ~4 px steps.
- Tests: score reaches plan and sample, outline cleanup, strokes stay on the object, small objects get no damage. `uv run pytest`: 129 passed. Ruff clean. Planning a 12 MP photo: ~1.0 s.
- Deeper review of trials #2-#4 (not fixed yet): SAM on a large "wall" box segments a thing inside it (drainpipe, fresco ornament); blob masks have spiky star outlines (per-vertex random radius); empty-prompt retouches still get "realistic photo" appended, which can invite new objects (the fin on the water); SD2 swaps one texture for another (cobbles -> bricks); RAISE gives few claim-like objects (walls 24, cars 13 of 54; 46 background edits; no phones).
- [ ] Owner: extra fixes (SAM wall masks, smooth blobs, empty retouch prompt) and whether to add a claim-like photo source later

**2026-12-23: SAM, blob and retouch fixes (owner approved)**
- SAM returns 3 candidate outlines per box. `pick_outline` keeps the largest for surfaces (wall) and the best-scored one otherwise, and drops any outline filling < 25% of its box (SAM picked a thing inside the box, like the drainpipe).
- Blob masks: smooth radius from 3 low harmonics on 64 corners (`blob_wobble`), instead of independent noise per corner (spiky stars).
- Empty prompts (background retouch) stay empty; "realistic photo" is only added to real prompts.
- Checked SAM multi-outline shapes with a tiny random SAM in a throwaway environment: candidates boxes x 3 x H x W, scores boxes x 3.
- `uv run pytest`: 131 passed. Ruff clean.

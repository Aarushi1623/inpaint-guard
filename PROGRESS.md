# PROGRESS — inpaint-guard

Running log of what's done, newest phase at the bottom. Claude appends here after each completed step.
Decisions live in [DESIGN.md](DESIGN.md), and standing rules in [CLAUDE.md](CLAUDE.md). This file records **what was built and verified**.

**Current status:** Phase 1a done, awaiting owner review · **Next:** Phase 1b (generators, masks, dataset scripts)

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
- [ ] Car-damage dataset for Test-FP/Calib (CarDD vs alternatives)
- [ ] Source photos for Test-OOD (separate raw dataset / own phone photos / CC0)
- [ ] Mask strategy (proposed: ~70% damage-shaped inside object masks, ~30% removal)
- [ ] RAISE-1k vs RAISE-8k (adds `rawpy` for raw decoding)

---

## Phase 1b: Generators, masks, dataset scripts ⏳
_Not started._

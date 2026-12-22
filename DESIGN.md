# inpaint-guard — Phase 0 Design

**Status:** Approved by owner 2026-12-16 · **Next gate:** Phase 1a review (pixel pipeline + leakage assertions)

## 1. Problem & user
Insurance and marketplace claims increasingly include real photos where generative inpainting has **added damage** (dents, scratches, cracks, water stains), **hidden damage**, or **changed scene context**. Adjusters can't spot this by eye, and auto-rejecting is legally and commercially risky.

**User:** a claims adjuster triaging a queue.
**Job:** "Tell me whether this photo was locally AI-edited, and *where*, so I can decide whether to ask for live verification."
**Action on flag:** step-up verification (a live video walkthrough or an in-app live capture). The system never rejects a claim. It reports where the edit is, and the human judges intent. Background edits are reported like any other edit.

## 2. Non-goals
- Auto-rejecting claims or inferring intent.
- Active adversarial evasion (anti-forensic attacks, adversarial noise).
- Crops, screenshots, screen recaptures, and photos of printed or displayed images.
- **Manual real-photo splicing / copy-move.** Real-on-real pastes are deliberately trained as *negatives*.
- **Fully synthetic (100% AI-generated) images.** The scope is local generative inpainting inside real camera photos.
- Video, multi-image consistency, and EXIF/metadata forensics beyond C2PA.
- **v1:** object detection / object-overlap reporting (deferred to v2).

## 3. I/O contract
**Input:** one still image (JPEG/PNG/HEIC, ≤12 MP). EXIF orientation is applied before anything else.
**Patch definition:** a fixed **16×16 px patch at the analysed image's native resolution**. The model's heatmap is therefore ⌈H/16⌉ × ⌈W/16⌉.

**Output (JSON):**
| Field | Definition |
|---|---|
| `c2pa` | `{status: absent \| invalid \| valid, source: camera \| software \| unknown, edit_actions: [...], fast_path: bool}` |
| `heatmap` | native ⌈H/16⌉×⌈W/16⌉ per-patch edit probabilities; resized to **32×32 for display only** |
| `tamper_score` | mean of the top **1%** of patch probabilities (k = max(4, ⌈0.01·N⌉)) |
| `flag` | `tamper_score ≥ τ`, with τ calibrated for full-image FPR ≤ 5% |
| `model_version`, `preprocess_version`, `sha256` | for audit and caching |

## 4. Threat model & robustness contract
**Adversary:** a benign-pipeline fraudster. They use off-the-shelf inpainting tools, then the photo passes through normal handling. We assume no deliberate evasion.
**Must hold across:** JPEG q60–95 · resize 0.5–1.0× · social-media sim (longest edge 1080/1600 px, 4:2:0, q70–85, light unsharp mask; validated once against a real WhatsApp round-trip).
**Known gap we accept:** detection of small edits degrades at 0.5× + q60. Degradation curves report this openly.

## 5. Data & splits
**Pipeline order (per sample):**
1. **Phone-like source pre-encode.** RAISE raw → mild sharpening → JPEG q90–97 4:2:0, or HEIC. This closes the DSLR→phone domain gap.
2. **Inpaint at a randomized generation scale.** The context crop around the mask is resized to the generator's native resolution, then resized back. The crop is square when it fits. A mask longer than the photo's short side (a long scratch) gets a rectangular crop, which is fed to the generator at ~r² pixels with sides in multiples of 64 *(owner decision 2026-12-19)*. The crop is 1.2–2× the mask *(owner decision 2026-12-21; was 1.5–4×, which made edits 2–6× blurrier than the photo and let SD2 ignore the damage prompt)*. `sample --context` and `--add-guidance` are options so trials can compare settings.
3. **Composite only the blend support** back onto the pre-encoded source.
4. **Assertion:** `composite[~support] == source[~support]` bit-exact.
5. **Global degradation** (contract augmentations) applied to the whole image.
6. **Labels:** the support mask is resampled with the image, then reduced to a per-patch *edited fraction*.

**Blend support** is the set of pixels with α > 0, including feathered transition pixels. It drives both the labels and the zero-diff assertion. Outside the mask, feather α < 0.05 is set to 0, because those pixels round back to the source value and are not really edited *(owner decision 2026-12-19)*.
**Blending** is randomized across hard paste, feather (truncated-Gaussian radius 2–15 px), and Poisson.
**Negatives:**
- pristine pre-encoded photos;
- real-on-real pastes through the *same* compositing code and blend modes (a seam decoy);
- real patches resized through the same down/up-sampling path as generated ones (a resampling decoy).

| Split | Generators | Sources | Purpose |
|---|---|---|---|
| Train / Val | SD2-inpaint, SDXL-inpaint, LaMa | RAISE-1k subset A | Fit, early stopping, top-k ablation |
| Test-ID | SD2, SDXL, LaMa | RAISE-1k subset B (disjoint) | In-distribution ceiling |
| **Test-OOD** | **Flux Fill, Kandinsky** | Disjoint CC0 photos (not RAISE) | Headline generalization number |
| Test-FP / Calib | none (authentic) | Held-out real car-damage photos (CarDD) | FPR on real damage; set τ |

- **LaMa** *(owner decision 2026-12-20)* adds a non-diffusion training generator, so the detector cannot rely on Stable Diffusion traces alone. It takes no prompt, so it only hides damage or removes objects. SD2 and SDXL make those edits too, so an edit type never identifies a generator.
- Masks are object-anchored (cars, phones, furniture, walls), with damage/removal prompts: ~70% damage-shaped (half add damage, half hide it), ~30% removal. OWLv2 + SAM find the object (cutoff per label: 0.1 for walls and people, 0.3 for objects; each edit records the detector score). SAM keeps its largest candidate outline for walls and its best-scored one otherwise, and outlines filling < 25% of their box are dropped. Outlines are cleaned (largest piece, holes filled); blob masks have smooth outlines; strokes must lie >= 80% on the object; damage only on objects covering >= 1% of the photo; if none is found, a random background region gets a prompt-free retouch instead of damage. Damage masks are brush bands, not exact outlines: the prompt makes the generator draw the damage inside the band, and every band is wide enough to cover >= 2 latent blocks (16 px) at the generator's resolution. The whole band is the label. Removal masks add a margin of ~5% of the object's size, and the object's name goes in the negative prompt, so diffusion does not repaint the object. Walls get damage but are never removed (they are surfaces), and each object is removed at most once per photo. "Phone" is not searched for in RAISE (every detection in trials #2-#4 was a false positive). **People are never edited:** the finder also detects people, hands and children; they (plus a margin) are cut out of every mask, and objects touching a person are not removed. Masks are capped at 1M pixels.
- Samples are stored as source file + edited-pixel patch, before degradation. Training applies a fresh contract augmentation each time.
- Splits are assigned **by source image ID** via a salted hash, and a validator rejects any source or generator leakage.
- The split-manifest hash is logged to W&B.
- All generation and training runs on Kaggle GPUs *(owner decision 2026-12-20)*. Flux Fill may need quantization or a short cloud GPU burst.
- **Known gap, accepted by owner 2026-12-20:** τ is calibrated on car-damage photos only, so the ≤5% FPR claim covers **cars only**, not phones, furniture or walls.

**Licensing:** RAISE and Flux-dev are research/non-commercial. The public HF Space shows only CC0 or self-captured photos.

## 6. Metrics & targets
Raw accuracy is not reported because of class imbalance.

| Set | Patch F1 | Patch IoU | Image ROC-AUC |
|---|---|---|---|
| In-domain (SD2/SDXL/LaMa) | ≥ 0.75 | ≥ 0.60 | ≥ 0.90 |
| Cross-generator (Flux Fill/Kandinsky) | ≥ 0.60 | ≥ 0.45 | ≥ 0.80 |

- **Calibration constraint:** full-image FPR ≤ 5.0% on held-out real car-damage photos. At 1,000 claims/day this is 50 extra live captures/day.
- **Binary patch metrics** use the >30% edited-fraction cutoff. The eval report includes a sensitivity check at 20% / 30% / 50%.
- **Robustness:** AUC and patch-F1 degradation curves versus JPEG quality, resize scale, and the social-media sim.
- **Ablations:**
  - RGB vs. RGB + SRM residual;
  - top-k pooling: top 0.5% / 1% / 2% / max, chosen on Val.
- **Baselines (same test sets):** TruFor or CAT-Net, and a VLM (yes/no + region).
- **Latency** (warm, cache miss, 12 MP, server-side preprocess + inference, excluding upload): **p95 < 1.5 s on GPU, < 4 s on CPU.**

## 7. System architecture
```
upload ─► decode (Pillow + pillow-heif, EXIF transpose) ─► SHA-256 ─► cache hit? ──► return
                                                              │ miss
                                                              ▼
                                         C2PA check (c2pa-python)
                       valid sig ∧ camera capture ∧ no edit actions? ── yes ─► return (fast_path)
                                                              │ no
                                                              ▼
                   tiled SegFormer-B1 (512 tiles, overlap, native res ≤12 MP)
                     ─► stitch ─► 16 px patch probabilities ─► top-1% score ─► τ
                                                              ▼
                     JSON + heatmap ─► cache[sha256 + model_version + preprocess_version]
```
- **Model:** SegFormer-B1 (ImageNet init), 512 px crops = 32×32 patches per crop, trained on a Kaggle 16 GB GPU.
- **Loss:** BCE against **soft per-patch edited-fraction targets** in [0, 1]. This keeps thin scratches from being labelled all-negative.
- **Fast-path:** rarely triggers today because few devices sign C2PA at capture. Its value is high-trust verification, not GPU savings.
- **Cache:** exact SHA-256 + `model_version` + `preprocess_version`, so retraining or tiling/resize changes invalidate stale results. No pHash, because local edits can leave the global pHash unchanged.
- **Stack:** `uv`, PyTorch, FastAPI, W&B, HF Spaces.
- **Latency risk:** the < 4 s CPU target for 12 MP (~48 tiles) is tight for HF Spaces' free CPU tier. Phase 3 will benchmark it, with ONNX/int8 export as the fallback.

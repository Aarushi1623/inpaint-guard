# CLAUDE.md — inpaint-guard

Standing rules and project spec. Read this at the start of every session.
`DESIGN.md` is the living design doc. If `DESIGN.md` (once approved) and this file disagree, stop and ask the owner which one is right. Do not pick one yourself.

---

## 1. Workflow & version control rules (strict)

- **Role split:** Claude writes docs, scaffolding, and code. The owner makes the key architectural and ML decisions.
  - Before implementing any non-trivial choice, explain **why** we're doing it and lay out the **trade-offs**, so the owner can defend every decision in SDE/ML interviews.
  - Push back directly if an idea has flaws. Don't silently "fix" the spec; raise the issue and let the owner decide.
- **No Git / GitHub actions (MANDATORY):** NEVER run `git commit`, `git push`, `gh`, or any other git/GitHub command (including `git add`, `git init`, `git checkout`, `git stash`, `git reset`). Only create and edit local files. The owner reviews, commits, and pushes everything.
- **Step-by-step execution:** Never dump the whole codebase at once. Follow the phased roadmap and **stop at each decision gate** for review.
- **Progress log:** after completing any step, append what was built and verified (with date, test results, and pending owner decisions) to `PROGRESS.md`, and update its "Current status" line.

### Phased roadmap
| Phase | Scope | Gate |
|---|---|---|
| 0 | `DESIGN.md`: one-page design doc | Owner approves DESIGN.md |
| 1 | Repo skeleton (`uv`) + data pipeline (compositing, leakage tests, splits) | Owner reviews pipeline + leakage assertions |
| 2+ | Model training, evaluation, baselines, service, deployment | Set at end of Phase 1 |

---

## 2. Project scope & product framing

- **Goal:** Content-provenance and spatial AI-inpainting localization service for **insurance and marketplace claims triage**.
- **User & workflow:** A human-in-the-loop triage tool, **not** an auto-reject judge. Input is a single still photo (JPEG, PNG, or HEIC, up to 12 MP, possibly recompressed) in which someone may have used AI to add or hide damage (dents, scratches, cracks, water stains) or alter scene context.
- **Action on flag:** When the heatmap lights up, the adjuster does **not** auto-reject. They trigger low-cost step-up verification (a live video walkthrough or an in-app live camera capture).
- **Do NOT** build a rule that ignores background edits; fraudsters alter backgrounds too. The system reports **where** the edit is and how much it **overlaps the object**. Intent is left to the human.
- **Adversary:** Benign only (normal recompression and resizing). Active adversarial evasion, crops, and screenshots are out of scope.

---

## 3. I/O & evaluation contract

### Outputs
1. **C2PA provenance status.**
2. **Coarse spatial heatmap:** fixed **16×16 px patches at native resolution** (heatmap is ⌈H/16⌉×⌈W/16⌉), resized to **32×32 for display only**.
   - **Training:** BCE against **soft targets**, the per-patch edited fraction in [0, 1].
   - **Evaluation:** a patch counts as positive if **>30%** of its pixels were edited. The eval report includes a sensitivity check at 20/30/50%.
3. **Image-level tamper score:** mean of the top **1%** of patch probabilities, k = max(4, ⌈0.01·N⌉). Ablate top 0.5/1/2% and max pooling on Val.

**Non-goals:** manual real-photo splicing, fully synthetic images, and object-overlap detection (deferred to v2).

### Robustness contract
- JPEG quality **60–95**.
- Resize **0.5×–1.0×**.
- **Social-media recompression simulation:** resize longest edge to **1080 px or 1600 px**, **4:2:0** chroma subsampling, JPEG quality **70–85**, light unsharp mask. Validate once against a real WhatsApp upload/download.

### Metrics & threshold calibration
- Patch-level **F1 / IoU**, image-level **AUC**, and **degradation curves** across JPEG and resize levels.
- **Baselines:** a published forensics model (e.g. TruFor or CAT-Net) and a **VLM baseline**, both on the same test set.
- **Threshold calibration:** tune on a held-out set of full-size real images so the **full-image FPR is ≤ 5%**.
  - Business justification: at 1,000 claims/day, 5% FPR means 50 extra live captures/day, which is cheap.

---

## 4. Data pipeline & leakage prevention

- **Strict compositing rule:** Never use raw VAE-reconstructed outputs directly; they leak global generator fingerprints outside the mask. Paste **only** the masked region back onto the original so pixels outside the edit region stay **bit-identical**.
  - Include an **automated assertion test** that checks for zero pixel diff outside the edit region.
  - **Edit region = blend support (α > 0)**, including feathered transition pixels. The same support drives the training labels.
  - Source photos get a **phone-like pre-encode** (mild sharpening + JPEG q90–97 or HEIC) *before* inpainting.
  - Generation scale is randomized. Negatives include resized real patches as well as real-on-real pastes.
- **Anti-shortcut measures:**
  - Randomize blending across hard paste, feathered edges (blur radius 2–15 px), and Poisson blending.
  - Include **negative** samples: real-only images with hard-pasted **real** patches, so the model can't cheat by learning edge/seam detection.
  - Apply uniform JPEG recompression to the **entire image after compositing**, so compression history is uniform.
- **Datasets & splits (zero generator/source leakage):**
  - **Train generators:** SD2 inpainting, SDXL inpainting, LaMa (hide/remove edits only: it takes no prompt).
  - **Held-out test generators:** Flux Fill, Kandinsky. These are never seen in training and run on **completely separate source photos**.
  - **Domain alignment:** uncompressed **RAISE** photos for clean backgrounds, plus object-anchored masks on cars, phones, furniture, and walls with damage/removal prompts (e.g. "deep scratch", "cracked screen", "repair dent").
  - Add a **real-world public car-damage dataset** to test false positives on authentic damage.

---

## 5. Model & system architecture

- **Model:** `SegFormer-B1` (ImageNet-pretrained), trained on **512 px crops** with contract augmentations (on a Kaggle 16 GB GPU; the owner's laptop has no NVIDIA GPU). **Native-resolution tiled inference** up to 12 MP.
- **Ablation:** RGB-only vs. RGB + **SRM high-pass noise-residual branch**, to test whether high-frequency noise features survive JPEG 60.
- **Stack:** Python (`uv`), PyTorch, FastAPI, Weights & Biases, Hugging Face Spaces deployment.
- **C2PA fast-path:** check provenance first via `c2pa-python`. Bypass the ML model **only** when all three hold:
  1. the signature is cryptographically valid,
  2. the source is a hardware camera capture,
  3. the manifest shows zero post-capture edit actions.

  Otherwise, run the model. Document that this path triggers rarely today and exists for **high-trust verification**, not for major GPU savings.
- **Caching:** key = exact **SHA-256 + model_version + preprocess_version**. No perceptual hash, because local edits can leave the global pHash unchanged.

---

## Conventions
- Package/env management: `uv` only.
- Every data-pipeline transform that touches pixels has a unit test. The outside-edit-region zero-diff assertion is non-negotiable.
- Experiments are logged to W&B with the config, data-split hash, and a code version identifier. Claude never reads or writes git state to get it; the owner handles commits.

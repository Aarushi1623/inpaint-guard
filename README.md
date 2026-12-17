# inpaint-guard

Localizes local generative-AI inpainting in real claims photos (insurance and marketplace triage).
It produces a C2PA provenance status, a 16-px patch heatmap, and an image-level tamper score.
See [DESIGN.md](DESIGN.md) for the design.

## Dev setup
```bash
uv sync            # creates .venv, installs deps + dev group
uv run pytest      # runs the pipeline + leakage tests
```

## Layout
```
src/inpaint_guard/
  versions.py            # PREPROCESS_VERSION (part of the cache key)
  data/
    imageio.py           # decode: EXIF transpose, HEIC, -> uint8 RGB
    blending.py          # hard / truncated-Gaussian feather / sparse Poisson
    compositing.py       # support-only paste + LeakageError assertion
    inpaint_crop.py      # randomized generation-scale crop -> generate -> resize back
    negatives.py         # real-on-real splice decoys
    degradations.py      # phone pre-encode, JPEG/resize contract, social-media sim
    labels.py            # edit map -> per-16px-patch edited fraction
    pipeline.py          # build_sample(): one training/eval sample end to end
    splits.py            # salted-hash split assignment + leakage validator
tests/
```

# inpaint-guard

Localizes local generative-AI inpainting in real claims photos (insurance and marketplace triage).
It produces a C2PA provenance status, a 16-px patch heatmap, and an image-level tamper score.
See [DESIGN.md](DESIGN.md) for the design.

## Dev setup
```bash
uv sync            # creates .venv, installs deps + dev group
uv run pytest      # runs the pipeline + leakage tests
```

## Generate the dataset (GPU machine)
```bash
pip install ".[gen]"
python -m inpaint_guard.data.generate prepare  --out DS --sources RAISE_1k.csv --pool raise --limit 50
python -m inpaint_guard.data.generate sample   --out DS --generator none   # all negatives
python -m inpaint_guard.data.generate sample   --out DS --generator sd2    # then sdxl, lama
python -m inpaint_guard.data.generate manifest --out DS                    # leakage check + counts
```
Run the same command again to resume. `--shard 0/2` and `--shard 1/2` split the work over two GPUs.
`sample` options for comparing settings: `--context LO HI` (crop size vs mask, default 1.2 2.0), `--add-guidance G` (prompt strength for "add" edits), `--only add` (make only some edit types).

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
    masks.py             # find objects (OWLv2 + SAM), draw damage / removal masks
    generators.py        # SD2, SDXL, LaMa, Kandinsky behind one call (GPU)
    generate.py          # dataset CLI: prepare -> sample -> manifest
    pipeline.py          # build_sample(): one training/eval sample end to end
    splits.py            # salted-hash split assignment + leakage validator
tests/
```

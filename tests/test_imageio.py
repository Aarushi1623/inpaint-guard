from __future__ import annotations

import io

import numpy as np
from PIL import Image

from inpaint_guard.data.imageio import load_rgb


def test_exif_orientation_applied_before_anything_else():
    """Phones store portrait shots sideways + an EXIF tag; heatmaps must match what users see."""
    img = np.zeros((10, 20, 3), np.uint8)  # H=10, W=20 as stored
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees CW on display
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", exif=exif)
    assert load_rgb(buf.getvalue()).shape == (20, 10, 3)


def test_16bit_png_is_scaled_not_clipped():
    a = np.full((8, 8), 32768, np.uint16)  # mid-grey in 16 bit
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    rgb = load_rgb(buf.getvalue())
    assert rgb.dtype == np.uint8 and rgb.shape == (8, 8, 3)
    assert (rgb == 128).all()

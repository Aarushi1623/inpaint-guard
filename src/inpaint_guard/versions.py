"""Version identifiers that participate in the result-cache key.

Bump PREPROCESS_VERSION whenever decoding, EXIF handling, tiling, resizing or patch
pooling changes. Any of those can change the output for the same bytes, so cached
results computed under the old logic must not be served (DESIGN.md §7).
"""

PREPROCESS_VERSION = "0.1.0"
PATCH_SIZE = 16  # px at the analysed image's native resolution (DESIGN.md §3)

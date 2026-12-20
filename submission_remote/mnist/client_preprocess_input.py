"""Stage 5: lay out the batch as the model's input. The model normalizes the pixels on the client at encryption."""
import sys

import numpy as np
import torch

import submission_utils

PIXELS = 28 * 28

paths = submission_utils.init(sys.argv)

# One image per line: 784 pixels in [0, 1], row by row
pixels = torch.from_numpy(np.loadtxt(paths.TEST_PIXELS_PATH, dtype=np.float64, ndmin=2))
if pixels.shape != (paths.NUM_IMAGES, PIXELS):
    raise ValueError(f"expected {paths.NUM_IMAGES} images of {PIXELS} pixels, got {tuple(pixels.shape)}")
# The model's input: [images, 1, 1, pixels]
images = pixels.reshape(paths.NUM_IMAGES, 1, 1, PIXELS)

paths.PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(images, paths.PREPROCESSED_PATH)

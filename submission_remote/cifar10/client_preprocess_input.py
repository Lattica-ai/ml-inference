"""Stage 5: lay out each image as the slot vector the model reads."""
import sys

import numpy as np
import torch

import submission_utils

SIDE = 32          # the image's height and width
CHANNELS = 16      # the model reads RGB zero-padded to 16 channels

paths = submission_utils.init(sys.argv)

# One image per line: 3 * 32 * 32 pixels in [0, 1], channel by channel
pixels = torch.from_numpy(np.loadtxt(paths.TEST_PIXELS_PATH, dtype=np.float64, ndmin=2))
# The model takes raw 0-255 pixels: its client block normalizes them at encryption
images = 255 * pixels.reshape(-1, 3, SIDE, SIDE)

# Channel c of the pixel at (row, column) is slot (row * 32 + column) * 16 + c
slots = torch.zeros(len(images), SIDE, SIDE, CHANNELS, dtype=torch.float64)
slots[..., :3] = images.permute(0, 2, 3, 1)

paths.PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(slots.reshape(len(images), -1), paths.PREPROCESSED_PATH)

"""Stage 5: lay out each image as the slot vector the model reads.

The model's first map has 16 channels of 32 x 32 pixels, of which the first nine hold the image: copy 3 c + d is color
c shifted by d - 1 pixels along x, with zeros shifted in, so its pixel (y, x) is the image's (y, x + d - 1). The map
is cut into slices of 128 slots, one per channel, row parity and column remainder mod 4. Slice (2 k + y mod 2) 4 +
x mod 4 holds channel k's pixels with that parity and remainder as 16 rows of 8, so pixel (y, x) of channel k is slot
((2 k + y mod 2) 4 + x mod 4) 128 + 8 floor(y / 2) + floor(x / 4)."""
import sys

import numpy as np
import torch

import submission_utils

SIDE = 32           # the image's height and width
COPIES = 9          # three shifted copies of each of the three colors
CHANNELS = 16       # the channels of the model's first map
SLICE = 128         # slots per slice
ROW_PHASES = 2      # rows split by parity
COLUMN_PHASES = 4   # columns split by their remainder mod 4

paths = submission_utils.init(sys.argv)

# One image per line: 3 * 32 * 32 pixels in [0, 1], channel by channel
pixels = torch.from_numpy(np.loadtxt(paths.TEST_PIXELS_PATH, dtype=np.float64, ndmin=2))
# The model takes raw 0-255 pixels: its client block normalizes them at encryption
images = 255 * pixels.reshape(-1, 3, SIDE, SIDE)

wide = torch.nn.functional.pad(images, (1, 1))
copies = torch.stack([wide[:, c, :, d:d + SIDE] for c in range(3) for d in range(3)], dim=1)
k, y, x = torch.meshgrid(torch.arange(COPIES), torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
slot = ((k * ROW_PHASES + y % ROW_PHASES) * COLUMN_PHASES + x % COLUMN_PHASES) * SLICE \
    + (y // ROW_PHASES) * (SIDE // COLUMN_PHASES) + x // COLUMN_PHASES
slots = torch.zeros(len(images), CHANNELS * SIDE * SIDE, dtype=torch.float64)
slots[:, slot] = copies

paths.PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(slots, paths.PREPROCESSED_PATH)

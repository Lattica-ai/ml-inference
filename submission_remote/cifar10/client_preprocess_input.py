"""Stage 5: lay out the batch as the model's input. The model normalizes the pixels on the client at encryption."""
import sys

import numpy as np
import torch

import submission_utils

SIDE = 32           # the image's height and width
PIXELS = 3 * SIDE * SIDE
TAPS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))   # the stem kernel's taps (dy, dx): its center row and column
COPIES = 3 * len(TAPS)
CHANNELS = 16       # the channels of the model's first map
ROW_PHASES = 2      # rows split by parity
COLUMN_PHASES = 4   # columns split by their remainder mod 4

paths = submission_utils.init(sys.argv)

# One image per line: 3 * 32 * 32 pixels in [0, 1], channel by channel
pixels = torch.from_numpy(np.loadtxt(paths.TEST_PIXELS_PATH, dtype=np.float64, ndmin=2))
if pixels.shape != (paths.NUM_IMAGES, PIXELS):
    raise ValueError(f"expected {paths.NUM_IMAGES} images of {PIXELS} pixels, got {tuple(pixels.shape)}")
images = pixels.reshape(paths.NUM_IMAGES, 3, SIDE, SIDE)

# The model's first map has 16 channels of 32 x 32 pixels, of which the first fifteen hold the image, one copy per
# color and tap of the stem's plus-shaped kernel: copy 5 c + t is color c shifted by tap t = (dy, dx), with zeros
# shifted in, so its pixel (y, x) is the image's (y + dy, x + dx). The stem's convolution is then a 1 x 1 convolution
# of the copies.
wide = torch.nn.functional.pad(images, (1, 1, 1, 1))
# Write each tap directly to its channel in the packed tensor. Moving the row and column remainders
# before the two quotients gives the 2 x 4 slices of 16 x 8 pixels in the model's order.
rows, cols = SIDE // ROW_PHASES, SIDE // COLUMN_PHASES
slots = torch.empty((paths.NUM_IMAGES, CHANNELS, ROW_PHASES, COLUMN_PHASES, rows, cols), dtype=images.dtype)
for c in range(3):
    for t, (dy, dx) in enumerate(TAPS):
        shifted = wide[:, c, 1 + dy:1 + dy + SIDE, 1 + dx:1 + dx + SIDE]
        phased = shifted.view(paths.NUM_IMAGES, rows, ROW_PHASES, cols, COLUMN_PHASES)
        slots[:, c * len(TAPS) + t] = phased.permute(0, 2, 4, 1, 3)
slots[:, COPIES:].zero_()
slots = slots.flatten(1)
# The one-image model takes the image's slot vector, a batched model [images, slots]
model_input = slots.squeeze(0)

paths.PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(model_input, paths.PREPROCESSED_PATH)

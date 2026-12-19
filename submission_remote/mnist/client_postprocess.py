"""Stage 9: write each image's most probable class as the harness's prediction, one line per image in the images'
order."""
import sys

import torch

import submission_utils

CLASSES = 10

paths = submission_utils.init(sys.argv)

probabilities = torch.load(paths.DECRYPTED_PATH, weights_only=True)   # [images, CLASSES]
if tuple(probabilities.shape) != (paths.NUM_IMAGES, CLASSES):
    raise ValueError(f"expected {paths.NUM_IMAGES} x {CLASSES} probabilities, got {tuple(probabilities.shape)}")
paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in probabilities.argmax(dim=-1).tolist()))

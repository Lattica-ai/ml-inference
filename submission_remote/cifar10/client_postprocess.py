"""Stage 9: read the images' class scores from the decrypted result and write each image's highest class as the
harness's prediction, one line per image in the images' order.

The one-image model's result is the image's ten scores. A batched model's result holds the values of all n slots of
the ring and mixes its images' scores: with w_j = exp(2 pi i 5**j / (4 n)), value PERIOD k + c is the sum over the
images b of w_(PERIOD k + c)**b times image b's score for class c. For each class these are n / PERIOD equations
whose matrix has orthogonal columns of norm sqrt(n / PERIOD), so image b's score for class c is the sum over k of
conj(w_(PERIOD k + c)**b) times value PERIOD k + c, divided by n / PERIOD."""
import math
import sys

import torch

import submission_utils

PERIOD = 16         # the ten classes, padded to a power of 2
CLASSES = 10


def separate(result: torch.Tensor, images: int) -> torch.Tensor:
    """The images' class scores [images, CLASSES] from a batched model's result."""
    n = result.numel()   # the ring's slots, all of which the result holds
    # powers[b, k, c] = w_(PERIOD k + c)**b, with the exponents b 5**j reduced mod 4 n as integers
    roots = torch.tensor([pow(5, j, 4 * n) for j in range(n)])
    exponents = torch.arange(images)[:, None] * roots[None, :] % (4 * n)
    powers = torch.exp(2j * math.pi * exponents.double() / (4 * n)).reshape(images, n // PERIOD, PERIOD)
    mixed = result.to(torch.complex128).reshape(n // PERIOD, PERIOD)
    return torch.einsum("bkc,kc->bc", powers.conj(), mixed).real[:, :CLASSES] * PERIOD / n


paths = submission_utils.init(sys.argv)

result = torch.load(paths.DECRYPTED_PATH, weights_only=True)
scores = result.real[None] if paths.NUM_IMAGES == 1 else separate(result, paths.NUM_IMAGES)   # [images, 10]
if tuple(scores.shape) != (paths.NUM_IMAGES, CLASSES):
    raise ValueError(f"expected {paths.NUM_IMAGES} x {CLASSES} scores, got {tuple(scores.shape)}")
paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in scores.argmax(dim=-1).tolist()))

"""Stage 9: read the images' class scores from the decrypted result and write each image's highest-scoring class
as the harness's prediction, one line per image in the images' order."""
import sys

import torch

import submission_utils

PERIOD = 16         # the ten classes, padded to a power of 2
CLASSES = 10


def separate(result: torch.Tensor, images: int) -> torch.Tensor:
    """The images' class scores [images, CLASSES] from a batched model's result.

    The result's n slot values mix the images' scores: value PERIOD k + c is the sum over the images b of w^b times
    image b's score for class c, with w = exp(2 pi i 5^(PERIOD k + c) / (4 n)). For each class these columns are
    orthogonal, so image b's score is the sum over k of the values times conj(w^b), divided by n / PERIOD."""
    n = result.numel()   # the ring's slots, all of which the result holds
    # powers[b, k, c] = w_(PERIOD k + c)^b, with the exponents b 5^j reduced mod 4 n as integers
    roots = torch.tensor([pow(5, j, 4 * n) for j in range(n)])
    exponents = torch.arange(images)[:, None] * roots[None, :] % (4 * n)
    powers = torch.exp(2j * torch.pi * exponents.double() / (4 * n)).reshape(images, n // PERIOD, PERIOD)
    mixed = result.to(torch.complex128).reshape(n // PERIOD, PERIOD)
    return torch.einsum("bkc,kc->bc", powers.conj(), mixed).real[:, :CLASSES] * PERIOD / n


paths = submission_utils.init(sys.argv)

result = torch.load(paths.DECRYPTED_PATH, weights_only=True)
scores = result.real[None] if paths.NUM_IMAGES == 1 else separate(result, paths.NUM_IMAGES)   # [images, 10]
if tuple(scores.shape) != (paths.NUM_IMAGES, CLASSES):
    raise ValueError(f"expected {paths.NUM_IMAGES} x {CLASSES} scores, got {tuple(scores.shape)}")
paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in scores.argmax(dim=-1).tolist()))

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
    length = n // PERIOD
    if not 0 < images <= length:
        raise ValueError(f"expected between 1 and {length} images, got {images}")

    # For class c, the exponents 5^(PERIOD k + c) mod 4n have one residue r_c mod 4 PERIOD.
    # Their quotients by 4 PERIOD permute 0 .. length-1. In this order the mixture is an inverse
    # Fourier series, with coefficient b multiplied by exp(2 pi i r_c b / (4n)).
    device = result.device
    step = pow(5, PERIOD, 4 * n)
    rows = torch.tensor([pow(step, k, 4 * n) for k in range(length)], device=device)
    classes = torch.arange(CLASSES, device=device)
    roots = 5 ** classes
    frequencies = (rows[:, None] * roots % (4 * n)) // (4 * PERIOD)
    ordered = torch.empty((length, CLASSES), dtype=torch.complex128, device=device)
    ordered[frequencies, classes] = result.reshape(length, PERIOD)[:, :CLASSES].to(torch.complex128)
    scores = torch.fft.fft(ordered, dim=0, norm="forward")[:images]
    phase = torch.arange(images, dtype=torch.float64, device=device)[:, None] * (roots % (4 * PERIOD))
    return (scores * torch.exp((-2j * torch.pi / (4 * n)) * phase)).real


paths = submission_utils.init(sys.argv)

result = torch.load(paths.DECRYPTED_PATH, weights_only=True)
scores = result.real[None] if paths.NUM_IMAGES == 1 else separate(result, paths.NUM_IMAGES)   # [images, 10]
if tuple(scores.shape) != (paths.NUM_IMAGES, CLASSES):
    raise ValueError(f"expected {paths.NUM_IMAGES} x {CLASSES} scores, got {tuple(scores.shape)}")
paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in scores.argmax(dim=-1).tolist()))

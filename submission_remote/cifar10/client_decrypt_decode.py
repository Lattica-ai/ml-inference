"""Stage 8: decrypt each query's result and write each image's highest class as the harness's prediction, one line
per image in the images' order.

The one-image model's result is the image's ten scores. A batched model's result is a vector of SLOTS values that
mixes its images' scores: with w_j = exp(2 pi i 5**j / (4 SLOTS)), value PERIOD k + c is the sum over the images b
of w_(PERIOD k + c)**b times image b's score for class c. For each class these are SLOTS / PERIOD equations whose
matrix has orthogonal columns of norm sqrt(SLOTS / PERIOD), so image b's score for class c is the sum over k of
conj(w_(PERIOD k + c)**b) times value PERIOD k + c, divided by SLOTS / PERIOD."""
import math
import sys

import torch

import submission_utils

SLOTS = 2 ** 14     # the values of a batched result
PERIOD = 16         # the ten classes, padded to a power of 2
CLASSES = 10

paths = submission_utils.init(sys.argv)

if paths.QUERY_IMAGES > 1:
    # powers[b, k, c] = w_(PERIOD k + c)**b, with the exponents b 5**j reduced mod 4 SLOTS as integers
    roots = torch.tensor([pow(5, j, 4 * SLOTS) for j in range(SLOTS)])
    exponents = torch.arange(paths.QUERY_IMAGES)[:, None] * roots[None, :] % (4 * SLOTS)
    powers = torch.exp(2j * math.pi * exponents.double() / (4 * SLOTS)).reshape(-1, SLOTS // PERIOD, PERIOD)

labels = []
with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    for query in range(paths.NUM_QUERIES):
        result = torch.as_tensor(client.query.decrypt(paths.ct_download_path(query).read_bytes(), key=key))
        if paths.QUERY_IMAGES == 1:
            scores = result.real.reshape(1, -1)
        else:
            mixed = result.to(torch.complex128).reshape(SLOTS // PERIOD, PERIOD)
            scores = torch.einsum("bkc,kc->bc", powers.conj(), mixed).real[:, :CLASSES] * PERIOD / SLOTS
        labels += scores.argmax(-1).tolist()

paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in labels))

"""Stage 6: encrypt the whole batch as one query. The client normalizes each image's slots as the model's first step,
then encrypts each image as one ciphertext."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

images = torch.load(paths.PREPROCESSED_PATH, weights_only=True)

with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    submission_utils.write_bytes(paths.QUERY_PATH, client.query.encrypt(images, key=key))

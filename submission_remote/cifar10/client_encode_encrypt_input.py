"""Stage 6: encrypt each image as one query."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

images = torch.load(paths.PREPROCESSED_PATH, weights_only=True)

with submission_utils.get_lattica_client() as client:
    key = client.keys.load(paths.KEY_DIR)
    for image, query in enumerate(images):
        submission_utils.write_bytes(paths.ct_upload_path(image), client.query.encrypt(query, key=key))

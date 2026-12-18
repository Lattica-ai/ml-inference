"""Stage 8: decrypt the batch's result. Stage 9 reads the images' class scores from it."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    result = client.query.decrypt(paths.RESULT_PATH.read_bytes(), key=key)

paths.DECRYPTED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(result, paths.DECRYPTED_PATH)

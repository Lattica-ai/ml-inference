"""Stage 8: decrypt the batch's class probabilities and write each image's most probable class as the harness's
prediction, one line per image in the images' order."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    probabilities = client.query.decrypt(paths.RESULT_PATH.read_bytes(), key=key)   # [images, 10]

if tuple(probabilities.shape) != (paths.NUM_IMAGES, 10):
    raise ValueError(f"expected {paths.NUM_IMAGES} x 10 probabilities, got {tuple(probabilities.shape)}")
paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in probabilities.argmax(dim=-1).tolist()))

"""Stage 8: decrypt each image's class scores and write the highest class as the harness's prediction, one line per
image in the images' order."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client() as client:
    key = client.keys.load(paths.KEY_DIR)
    labels = [int(client.query.decrypt(paths.ct_download_path(image).read_bytes(), key=key).argmax())
              for image in range(paths.NUM_IMAGES)]

paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in labels))

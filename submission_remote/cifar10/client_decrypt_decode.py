"""Stage 8: decrypt each query's result and write each image's highest class as the harness's prediction, one line
per image in the images' order."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

labels = []
with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    for query in range(paths.NUM_QUERIES):
        scores = torch.as_tensor(client.query.decrypt(paths.ct_download_path(query).read_bytes(), key=key)).real
        if paths.QUERY_IMAGES > 1:
            # the batched model's result is one vector: image i's ten scores are at slots [16 i, 16 i + 10)
            scores = scores[:paths.QUERY_IMAGES * 16].reshape(paths.QUERY_IMAGES, 16)[:, :10]
        labels += scores.reshape(paths.QUERY_IMAGES, -1).argmax(-1).tolist()

paths.PREDICTIONS_PATH.write_text("".join(f"{label}\n" for label in labels))

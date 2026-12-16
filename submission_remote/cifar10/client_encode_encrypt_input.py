"""Stage 6: encrypt the images as queries of QUERY_IMAGES images each. The single image's query is its slot vector;
a batched query is the encryption of the (QUERY_IMAGES, slots) tensor of its images' slot vectors."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

images = torch.load(paths.PREPROCESSED_PATH, weights_only=True)
with submission_utils.get_lattica_client(paths) as client:
    key = client.keys.load(paths.KEY_DIR)
    for query in range(paths.NUM_QUERIES):
        batch = images[query * paths.QUERY_IMAGES:(query + 1) * paths.QUERY_IMAGES]
        submission_utils.write_bytes(paths.ct_upload_path(query),
                                     client.query.encrypt(batch[0] if paths.QUERY_IMAGES == 1 else batch, key=key))

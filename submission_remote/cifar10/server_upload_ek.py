"""Stage 2.3: upload the evaluation key to the remote worker, which preprocesses it."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client(paths) as client:
    # Registers the key that stage 2.2 left pending
    client.keys.ensure(paths.KEY_DIR)

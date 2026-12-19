"""Stage 2.2: generate the key locally, for the context that stage 2.1 fetched."""
import os
import sys

import lattica_fhe_core as fhe_core
from lattica_query import QueryInitialization

import submission_utils

paths = submission_utils.init(sys.argv)

# The backend sends the context compact: key generation needs its lookup tables rebuilt
initialization = QueryInitialization.from_bytes(
    fhe_core.expand_client_data(paths.CONTEXT_PATH.read_bytes(), include_keygen=True))

with submission_utils.get_lattica_client(paths) as client:
    client.keys.generate(paths.KEY_DIR, initialization=initialization, register=False)
    # The harness measures the evaluation key in the public keys folder: a hard link, not a second copy
    paths.PUBLIC_KEYS_DIR.mkdir(parents=True, exist_ok=True)
    os.link(client.keys.evaluation_key_path(paths.KEY_DIR), paths.PUBLIC_KEYS_DIR / "evaluation-key.bin")

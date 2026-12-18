"""Stage 2.1: get an access token for the size's model and its cryptographic context from the remote backend."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

context = submission_utils.fetch_context(submission_utils.get_demo_token(paths))
submission_utils.write_bytes(paths.CONTEXT_PATH, context)

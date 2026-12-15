"""Stage 2.1: get an access token and the model's cryptographic context from the remote backend."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

context = submission_utils.fetch_context(submission_utils.get_demo_token())
submission_utils.write_bytes(paths.CONTEXT_PATH, context)

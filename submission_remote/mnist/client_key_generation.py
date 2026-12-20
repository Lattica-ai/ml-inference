"""Stage 2.2: generate the key locally, for the context that stage 2.1 fetched."""
import sys

import submission_utils

submission_utils.generate_keys(submission_utils.init(sys.argv))

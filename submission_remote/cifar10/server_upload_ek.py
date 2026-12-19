"""Stage 2.3: upload the evaluation key to the remote worker."""
import sys

import submission_utils

submission_utils.upload_key(submission_utils.init(sys.argv))

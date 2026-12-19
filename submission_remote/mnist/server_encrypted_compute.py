"""Stage 7: run the batch's query on the remote worker."""
import sys

import submission_utils

submission_utils.compute(submission_utils.init(sys.argv))

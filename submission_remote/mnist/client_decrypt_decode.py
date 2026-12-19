"""Stage 8: decrypt the batch's class probabilities. Stage 9 picks each image's most probable class."""
import sys

import submission_utils

submission_utils.decrypt(submission_utils.init(sys.argv))

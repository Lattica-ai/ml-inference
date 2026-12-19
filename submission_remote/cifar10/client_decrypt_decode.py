"""Stage 8: decrypt the batch's result. Stage 9 reads the images' class scores from it."""
import sys

import submission_utils

submission_utils.decrypt(submission_utils.init(sys.argv))

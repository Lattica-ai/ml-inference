"""Stage 6: encrypt the whole batch as one query. The client normalizes each image's slots as the model's first step,
then encrypts each image as one ciphertext."""
import sys

import submission_utils

submission_utils.encrypt(submission_utils.init(sys.argv))

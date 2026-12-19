"""Stage 6: encrypt the whole batch as one query. The client normalizes, crops and averages each image as the
model's first steps, then encrypts each of its 100 features as one ciphertext, the images along its slots."""
import sys

import submission_utils

submission_utils.encrypt(submission_utils.init(sys.argv))

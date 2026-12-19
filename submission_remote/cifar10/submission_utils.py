"""CIFAR-10's models on the worker. The code that the stages share with the MNIST submission is in
../lattica_submission.py, which this module passes the models to."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattica_submission import (LocalFilePaths, compute, decrypt, encrypt, generate_keys,  # noqa: E402,F401
                                get_params, upload_key)
import lattica_submission  # noqa: E402

# The model the remote worker runs for each size, the size's whole batch as one query: the one-image network for
# Single, and the batched network for 100 and for 1,000 images for Small and Medium
MODEL_IDS = ["PrismaNet5", "PrismaNet5-100", "PrismaNet5-1000"]


def init(argv: list[str]) -> LocalFilePaths:
    """The files of the instance a stage was started for."""
    return lattica_submission.init(argv, MODEL_IDS, Path(__file__).resolve().parent)

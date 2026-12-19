"""MNIST's models on the worker. The code that the stages share with the CIFAR-10 submission is in
../lattica_submission.py, which this module passes the models to."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattica_submission import (LocalFilePaths, compute, decrypt, encrypt, generate_keys,  # noqa: E402,F401
                                get_params, upload_key)
import lattica_submission  # noqa: E402

# The model the remote worker runs for each size: the batched MNIST network, the size's whole batch as one query
MODEL_IDS = ["mnistBatch1", "mnistBatch100", "mnistBatch1000", "mnistBatch10000"]


def init(argv: list[str]) -> LocalFilePaths:
    """The files of the instance a stage was started for."""
    return lattica_submission.init(argv, MODEL_IDS, Path(__file__).resolve().parent)

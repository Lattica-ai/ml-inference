"""MNIST's model IDs; the stages' shared code is in ../lattica_submission.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattica_submission import (LocalFilePaths, compute, decrypt, encrypt, generate_keys,  # noqa: E402,F401
                                get_params, upload_key)
import lattica_submission  # noqa: E402

MODEL_IDS = ["mnistBatch1", "mnistBatch100", "mnistBatch1000", "mnistBatch10000"]   # per size


def init(argv: list[str]) -> LocalFilePaths:
    return lattica_submission.init(argv, MODEL_IDS, Path(__file__).resolve().parent)

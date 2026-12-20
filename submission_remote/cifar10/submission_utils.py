"""CIFAR-10's model IDs; the stages' shared code is in ../lattica_submission.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattica_submission import (LocalFilePaths, compute, decrypt, encrypt, generate_keys,  # noqa: E402,F401
                                get_params, upload_key)
import lattica_submission  # noqa: E402

MODEL_IDS = ["PrismaNet5", "PrismaNet5-100", "PrismaNet5-1000"]   # per size


def init(argv: list[str]) -> LocalFilePaths:
    return lattica_submission.init(argv, MODEL_IDS, Path(__file__).resolve().parent)

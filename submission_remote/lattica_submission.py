"""The code that the MNIST and CIFAR-10 submissions share: the instance's files, the access token, the client, the
server's timing, and the stages that do not depend on the dataset. Each dataset's submission_utils.py names its models
and passes them on."""
import base64
import json
import os
import secrets
import sys
import time
from pathlib import Path

import lattica_fhe_core as fhe_core
import requests
import torch
from lattica_query import QueryClient, QueryInitialization, QueryToken
from lattica_query.client.worker import WorkerGateway
from lattica_query.logging import QUERY_THEME
from lattica_query.transport.backend import BackendAPI
from lattica_query.transport.settings import ClientInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "harness"))
from params import InstanceParams  # noqa: E402

# A new token is fetched a day before it expires.
TOKEN_MIN_VALIDITY = 24 * 3600   # seconds

# The 1,000-image CIFAR-10 query (1.25 GB) needs longer to upload than lattica-query's default timeout.
QUERY_TIMEOUT = (600.0, 600.0)   # seconds: (connect and send, read)


class LocalFilePaths:
    def __init__(self, params: InstanceParams, model_ids: list[str], folder: Path) -> None:
        io_dir = params.iodir()

        self.DATASET            = folder.name
        self.MODEL_ID           = model_ids[params.get_size()]
        self.NUM_IMAGES         = params.get_batch_size()
        self.TEST_PIXELS_PATH   = params.get_test_input_file()
        self.TOKEN_PATH         = folder / f".access_token_{self.MODEL_ID}"
        self.CONTEXT_PATH       = io_dir / "client_data" / "initialization.bin"   # as the backend sends it
        self.KEY_DIR            = io_dir / "secret_key" / "bundle"   # the client's key, the secret key included
        self.PUBLIC_KEYS_DIR    = io_dir / "public_keys"             # the evaluation key the worker gets
        self.PREPROCESSED_PATH  = params.io_intermediate_dir() / "images.pt"
        # The whole batch is one query, with one encrypted result
        self.QUERY_PATH         = io_dir / "ciphertexts_upload" / "query.bin"
        self.RESULT_PATH        = io_dir / "ciphertexts_download" / "result.bin"
        self.DECRYPTED_PATH     = params.io_intermediate_dir() / "result.pt"   # stage 8's output, stage 9's input
        self.SERVER_REPORT_PATH = io_dir / "server_reported_steps.json"
        self.PREDICTIONS_PATH   = params.get_encrypted_model_predictions_file()


def init(argv: list[str], model_ids: list[str], folder: Path) -> LocalFilePaths:
    """The files of the instance a stage was started for, with the dataset's models and its submission folder."""
    return LocalFilePaths(InstanceParams(int(argv[1]), rootdir=REPO_ROOT), model_ids, folder)


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# The token and the client

def _token_expiry(token: str) -> float:
    """The token's expiry time (the JWT's exp claim), in seconds since the epoch."""
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]


def get_demo_token(paths: LocalFilePaths) -> str:
    """A query token for the size's model: the saved one, unless it expires within TOKEN_MIN_VALIDITY."""
    if paths.TOKEN_PATH.exists():
        token = paths.TOKEN_PATH.read_text()
        if _token_expiry(token) - time.time() > TOKEN_MIN_VALIDITY:
            return token

    with BackendAPI(client_info=ClientInfo.from_package("lattica_query"), theme=QUERY_THEME) as backend:
        response = backend.call("api/token/generate_token_demo", {
            "modelId": paths.MODEL_ID,
            "tokenName": f"ml-inference-{paths.DATASET}-{secrets.token_hex(4)}",
        })
    paths.TOKEN_PATH.write_text(response["token"])
    return response["token"]


def get_lattica_client(paths: LocalFilePaths) -> QueryClient:
    """The model's client, with the token that stage 2.1 took."""
    return QueryClient(QueryToken(paths.TOKEN_PATH.read_text()))


def fetch_context(token: str) -> bytes:
    """The model's cryptographic context and client model, as the backend sends them."""
    with requests.Session() as session:
        worker = WorkerGateway(token, client_info=ClientInfo.from_package("lattica_query"), session=session)
        return worker.fetch_initialization()


def server_timing(client: QueryClient) -> dict:
    """The server's timing of the client's last query, in seconds. The backend reports
    logic > upload > worker > compute, each including the next; the client returns each one's own share."""
    components = client.query.last_server_timing
    return {
        "Encrypted computation": components.get("compute", 0),   # the homomorphic pipeline on the GPU
        "Backend overhead": components.get("worker", 0) + components.get("logic", 0),
        "Upload time": components.get("upload", 0),               # the query to the worker and the result back
    }


# The stages that do not depend on the dataset

def get_params(paths: LocalFilePaths) -> None:
    """Stage 2.1: get an access token for the size's model and its cryptographic context from the remote backend."""
    write_bytes(paths.CONTEXT_PATH, fetch_context(get_demo_token(paths)))


def generate_keys(paths: LocalFilePaths) -> None:
    """Stage 2.2: generate the key locally, for the context that stage 2.1 fetched."""
    # The backend sends the context compact: key generation needs its lookup tables rebuilt
    initialization = QueryInitialization.from_bytes(
        fhe_core.expand_client_data(paths.CONTEXT_PATH.read_bytes(), include_keygen=True))

    with get_lattica_client(paths) as client:
        client.keys.generate(paths.KEY_DIR, initialization=initialization, register=False)
        # The harness measures the evaluation key in the public keys folder: a hard link, not a second copy
        paths.PUBLIC_KEYS_DIR.mkdir(parents=True, exist_ok=True)
        os.link(client.keys.evaluation_key_path(paths.KEY_DIR), paths.PUBLIC_KEYS_DIR / "evaluation-key.bin")


def upload_key(paths: LocalFilePaths) -> None:
    """Stage 2.3: upload the evaluation key to the remote worker."""
    with get_lattica_client(paths) as client:
        # Registers the key that stage 2.2 left pending
        client.keys.ensure(paths.KEY_DIR)


def encrypt(paths: LocalFilePaths) -> None:
    """Stage 6: encrypt the batch that stage 5 laid out as one query."""
    images = torch.load(paths.PREPROCESSED_PATH, weights_only=True)

    with get_lattica_client(paths) as client:
        key = client.keys.load(paths.KEY_DIR)
        write_bytes(paths.QUERY_PATH, client.query.encrypt(images, key=key))


def compute(paths: LocalFilePaths) -> None:
    """Stage 7: run the batch's query on the remote worker and save the server's timing."""
    with get_lattica_client(paths) as client:
        client._worker._transport.request_timeout = QUERY_TIMEOUT
        result = client.query.execute(paths.QUERY_PATH.read_bytes())
        server_report = server_timing(client)
    write_bytes(paths.RESULT_PATH, result)

    # Six digits, as MNIST's computation takes less than 0.1 ms
    report = {step: round(seconds, 6) for step, seconds in server_report.items()}
    paths.SERVER_REPORT_PATH.write_text(json.dumps(report))


def decrypt(paths: LocalFilePaths) -> None:
    """Stage 8: decrypt the batch's result, which stage 9 reads."""
    with get_lattica_client(paths) as client:
        key = client.keys.load(paths.KEY_DIR)
        result = client.query.decrypt(paths.RESULT_PATH.read_bytes(), key=key)

    paths.DECRYPTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, paths.DECRYPTED_PATH)

"""Shared by the submission's stages: the instance's files, the model each instance runs, the access token, the
client and the server's timing."""
import base64
import json
import secrets
import sys
import time
from pathlib import Path

import requests
from lattica_query import QueryClient, QueryToken
from lattica_query.client.worker import WorkerGateway
from lattica_query.logging import QUERY_THEME
from lattica_query.transport.backend import BackendAPI
from lattica_query.transport.settings import ClientInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "harness"))
from params import InstanceParams  # noqa: E402

HERE = Path(__file__).resolve().parent

# The images of one query at each instance size (Single, Small, Medium): each size is one query. The single image
# runs the one-image model, and each batched size its own batched model.
QUERY_IMAGES = (1, 100, 1000)
# The public models the remote worker runs, by the number of images in a query
MODEL_IDS = {1: "cifar10-w3wqg", 100: "cifar10-w3wqg-100", 1000: "cifar10-w3wqg-1000"}

# Runs reuse one token per model, so each run replaces its key on the worker instead of adding one.
# A new token is fetched a day before it expires.
TOKEN_MIN_VALIDITY = 24 * 3600   # seconds


class LocalFilePaths:
    def __init__(self, params: InstanceParams) -> None:
        io_dir = params.iodir()

        self.SIZE               = params.get_size()
        self.NUM_IMAGES         = params.get_batch_size()
        self.QUERY_IMAGES       = QUERY_IMAGES[self.SIZE]
        self.NUM_QUERIES        = self.NUM_IMAGES // self.QUERY_IMAGES
        self.MODEL_ID           = MODEL_IDS[self.QUERY_IMAGES]
        self.TOKEN_PATH         = HERE / f".access_token-{self.MODEL_ID}"
        self.TEST_PIXELS_PATH   = params.get_test_input_file()
        self.CONTEXT_PATH       = io_dir / "client_data" / "initialization.bin"   # as the backend sends it
        self.KEY_DIR            = io_dir / "secret_key" / "bundle"   # the client's key, the secret key included
        self.PUBLIC_KEYS_DIR    = io_dir / "public_keys"             # the evaluation key the worker gets
        self.PREPROCESSED_PATH  = params.io_intermediate_dir() / "images.pt"
        self.CT_UPLOAD_DIR      = io_dir / "ciphertexts_upload"
        self.CT_DOWNLOAD_DIR    = io_dir / "ciphertexts_download"
        self.SERVER_REPORT_PATH = io_dir / "server_reported_steps.json"
        self.PREDICTIONS_PATH   = params.get_encrypted_model_predictions_file()

    # Query q holds images q * QUERY_IMAGES to (q + 1) * QUERY_IMAGES - 1, and has its own encrypted query and result
    def ct_upload_path(self, query: int) -> Path:
        return self.CT_UPLOAD_DIR / f"query-{query:05d}.bin"

    def ct_download_path(self, query: int) -> Path:
        return self.CT_DOWNLOAD_DIR / f"result-{query:05d}.bin"


def init(argv: list[str]) -> LocalFilePaths:
    """The files of the instance a stage was started for."""
    return LocalFilePaths(InstanceParams(int(argv[1]), rootdir=REPO_ROOT))


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# The token and the client

def _token_expiry(token: str) -> float:
    """The token's expiry time (the JWT's exp claim), in seconds since the epoch."""
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]


def get_demo_token(paths: LocalFilePaths) -> str:
    """A query token for the instance's public model: the one at paths.TOKEN_PATH, unless it expires within
    TOKEN_MIN_VALIDITY."""
    if paths.TOKEN_PATH.exists():
        token = paths.TOKEN_PATH.read_text()
        if _token_expiry(token) - time.time() > TOKEN_MIN_VALIDITY:
            return token

    with BackendAPI(client_info=ClientInfo.from_package("lattica_query"), theme=QUERY_THEME) as backend:
        response = backend.call("api/token/generate_token_demo", {
            "modelId": paths.MODEL_ID,
            "tokenName": f"ml-inference-cifar10-{secrets.token_hex(4)}",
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

"""Exercise the CIFAR-10 client stages without an account or a worker."""
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def run_stage(monkeypatch, name, **paths):
    client = SimpleNamespace(init=lambda argv: SimpleNamespace(**paths))
    monkeypatch.setitem(sys.modules, "submission_utils", client)
    return runpy.run_path(str(Path(__file__).with_name(name + ".py")))


@pytest.mark.parametrize("count", [1, 100, 1000])
def test_packing(monkeypatch, tmp_path, count):
    pixels = np.arange(count * 3072, dtype=np.float64).reshape(count, 3072)
    monkeypatch.setattr(np, "loadtxt", lambda *args, **kwargs: pixels)
    output = tmp_path / "packed.pt"
    run_stage(monkeypatch, "client_preprocess_input", NUM_IMAGES=count, TEST_PIXELS_PATH=None,
              PREPROCESSED_PATH=output)
    packed = torch.load(output, weights_only=True)
    assert packed.shape == ((16384,) if count == 1 else (count, 16384))
    slots = packed.reshape(count, 16, 1024)
    images = torch.from_numpy(pixels).reshape(count, 3, 32, 32)
    padded = torch.nn.functional.pad(images, (1, 1, 1, 1))
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    index = ((y % 2) * 4 + x % 4) * 128 + (y // 2) * 8 + x // 4
    for c in range(3):
        for tap, (dy, dx) in enumerate(((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))):
            expected = padded[:, c, 1 + dy:33 + dy, 1 + dx:33 + dx]
            assert torch.equal(slots[:, 5 * c + tap, index], expected)
    assert not slots[:, 15].any()


@pytest.mark.parametrize("count", [100, 1000])
def test_batched_scores(monkeypatch, tmp_path, count):
    # Include the last image to catch truncation, phase and ordering mistakes.
    n = 16384
    roots = torch.tensor([pow(5, j, 4 * n) for j in range(n)]).reshape(-1, 16)
    scores = torch.zeros(count, 10, dtype=torch.float64)
    mixture = torch.zeros_like(roots, dtype=torch.complex128)
    for b in (0, 1, count // 2, count - 1):
        scores[b] = torch.roll(torch.arange(10, dtype=torch.float64), b)
        phase = (b * roots[:, :10] % (4 * n)).double() * (2j * torch.pi / (4 * n))
        mixture[:, :10] += phase.exp() * scores[b]
    decrypted = tmp_path / "decrypted.pt"
    torch.save(mixture.flatten(), decrypted)
    result = run_stage(monkeypatch, "client_postprocess", NUM_IMAGES=count, DECRYPTED_PATH=decrypted,
                       PREDICTIONS_PATH=tmp_path / "predictions.txt")
    torch.testing.assert_close(result["scores"], scores, rtol=0, atol=1e-12)

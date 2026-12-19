"""PrismaNet5 in the clear: the network that Lattica's CIFAR-10 submission evaluates under encryption, with the same
weights and activations, so the harness's plaintext predictions are the encrypted model's up to the encryption's
noise. submission_remote/cifar10/README.md describes the architecture and its training.

prismanet5.pt holds the trained weights and prismanet5.json the activations' coefficients. They are the files of
Lattica Studio's cifar10_w3wqg example, which the submission's worker runs."""
import json
import math
import os
import types

import torch

# Per conv, its output channels and stride: the stem's, then layers 1 to 3
CONVS = ((16, 1), (64, 2), (256, 2), (256, 1))
# Layer 1's conv is in 16 groups: output channel o reads input channel o // 4
GROUPS = 16
# The activations, after the stem and layers 1 and 2
NAMES = ("stem", "L1", "L2")
# The activations that read their input directly. Layer 2's reads it through the bootstrap's sine (see Net).
LEVELED = (0, 1)
# Per activation's map, how many rows down a conv's read past a row's end lands (see _wrap)
PHASES = (4, 2, 1)
# The head reads each channel's 8 x 8 map as a polynomial of 64 coefficients
SLICE = 64

# Layer 2's conv reads layer 1's 16 x 16 map with these pixels zeroed in every channel: the bottom row, and the last
# pixel of the two rows above it. The encrypted conv would otherwise move them out of the ciphertext's map.
GUARD_PIXELS = torch.zeros(16, 16, dtype=torch.bool)
GUARD_PIXELS[15, :] = True
GUARD_PIXELS[13:15, 15] = True

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prismanet5.pt")
ACTIVATIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prismanet5.json")


def load_activations(path=ACTIVATIONS):
    """The activations' coefficients. deltas[name]: per channel, the scale delta_c of the activation's input.
    stem and blocks[name]: per channel, the activation's Chebyshev coefficients [channels, 5]. log_delta and s_max:
    the period 2**log_delta of layer 2's sine and the range of its output."""
    with open(path) as f:
        table = json.load(f)
    tensor = lambda values: torch.tensor(values, dtype=torch.float64)
    return types.SimpleNamespace(
        deltas={name: tensor(d) for name, d in table["deltas"].items()}, stem=tensor(table["stem"]),
        blocks={name: tensor(c) for name, c in table["blocks"].items()}, log_delta=table["log_delta"],
        s_max=table["s_max"])


def _chebyshev(x, coefs):
    """sum_k coefs[c, k] T_k(x) on a map x [..., C, H, W]."""
    terms = [torch.ones_like(x), x]
    for _ in range(2, coefs.shape[1]):
        terms.append(2 * x * terms[-1] - terms[-2])
    return sum(coefs[:, k, None, None] * terms[k] for k in range(coefs.shape[1]))


def _wrap(x, rows):
    """The map x [n, C, h, w] with one pixel around it as a 3 x 3 conv in the encrypted layout reads it, complex
    [n, C, h + 2, w + 2]: one column past a row's end is the first pixel `rows` rows down, and one before its start
    the last pixel `rows` rows up. A read that is then above the map is i times the pixel h rows down, and one below
    it -i times the pixel h rows up: each channel's map is a polynomial in Y with Y**64 = i, so a shift moves a term
    past the map's end to its start times i, and one before its start to its end times -i."""
    h, w = x.shape[-2:]
    row, col = torch.meshgrid(torch.arange(-1, h + 1), torch.arange(-1, w + 1), indexing="ij")
    row = row + rows * (col == w) - rows * (col == -1)
    factor = torch.ones(row.shape, dtype=torch.complex128)
    factor[row < 0], factor[row >= h] = 1j, -1j
    return x[..., row % h, col % w] * factor


class Net(torch.nn.Module):
    """PrismaNet5, with the activations as the encrypted model evaluates them: after the stem and layer 1, a degree-4
    Chebyshev series in u = delta_c y; after layer 2, which a bootstrap follows, a series in s / s_max with
    s = D sin(2 pi u / D) / (2 pi), what the bootstrap's modular reduction returns (D = 2**log_delta). Each activation's
    output is divided by delta_c. The head takes, per channel c, |Z_c(y)|**2 / 64 at the 64 roots y of Y**64 = i, where
    Z_c is the polynomial whose coefficients are layer 3's 8 x 8 map, read row by row."""

    def __init__(self, activations):
        super().__init__()
        channels = (3,) + tuple(out for out, _ in CONVS)
        # layers 2 and 3's convs read the map that forward pads (_wrap)
        self.convs = torch.nn.ModuleList(
            torch.nn.Conv2d(cin, cout, 3, stride, padding=1 if i < 2 else 0, groups=GROUPS if i == 1 else 1,
                            bias=False)
            for i, (cin, (cout, stride)) in enumerate(zip(channels, CONVS)))
        self.norms = torch.nn.ModuleList(torch.nn.BatchNorm2d(out) for out, _ in CONVS)
        self.head = torch.nn.Module()
        self.head.norm = torch.nn.BatchNorm1d(channels[-1] * SLICE)
        self.head.fc = torch.nn.Linear(channels[-1] * SLICE, 10)
        self.activations = activations

    def forward(self, x):
        """Class scores [n, 10] of normalized images [n, 3, 32, 32]."""
        x = x.double()
        act = self.activations
        d = 2.0 ** act.log_delta
        for i, (conv, norm, name) in enumerate(zip(self.convs, self.norms, NAMES)):
            delta = act.deltas[name][:, None, None]
            # The bootstrap after layer 2's conv drops the imaginary parts, which hold its reads past the map
            y = norm(conv(x if i in LEVELED else _wrap(x, PHASES[i - 1]).real))
            coefs = act.stem if i == 0 else act.blocks[name]
            if i in LEVELED:
                x = _chebyshev(delta * y, coefs) / delta
            else:
                s = d * torch.sin(2 * math.pi * delta * y / d) / (2 * math.pi)
                x = _chebyshev(s / act.s_max, coefs) / delta
            if i == 1:
                x = x * ~GUARD_PIXELS
        # layer 3's map with its reads past the map as the imaginary part: the batch norm scales them and shifts only
        # the map
        conv, norm = self.convs[-1], self.norms[-1]
        padded = _wrap(x, PHASES[-1])
        gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        z = torch.complex(norm(conv(padded.real)), conv(padded.imag) * gain[:, None, None])
        # points[a, k] = y_a**k, y_a = exp(2 pi i (4 a + 1) / (4 SLICE)) the roots of Y**SLICE = i
        k = torch.arange(SLICE, dtype=torch.float64)
        points = torch.exp(2j * math.pi * (4 * k[:, None] + 1) * k[None, :] / (4 * SLICE))
        power = (z.flatten(2) @ points.T).abs() ** 2 / SLICE
        return self.head.fc(self.head.norm(power.flatten(1)))


def load_model():
    """PrismaNet5 with its trained weights, in evaluation mode on the CPU."""
    model = Net(load_activations()).double()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()

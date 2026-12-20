"""SquareMLP in the clear: the network that Lattica's MNIST submission evaluates under encryption, with the same
weights. submission_remote/mnist/README.md describes it.

squaremlp.pt holds the trained weights: the file of Lattica Studio's mnist_fc example, which the submission's worker
runs. The weights are multiples of 2**-8, so the encrypted model computes this network exactly, up to the
encryption's noise."""
import os

import torch
import torch.nn as nn

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "squaremlp.pt")


class SquareMLP(nn.Module):
    """The 20 x 20 centre of the normalized image, averaged over 2 x 2 blocks into 100 values, then a fully connected
    layer of 32 units, x -> x**2, and a fully connected layer of 10 units. Neither layer has a bias."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(100, 32, bias=False)
        self.l2 = nn.Linear(32, 10, bias=False)

    def forward(self, x):
        """Class scores [n, 10] of normalized images [n, 784] or [n, 1, 28, 28]."""
        x = x.double().view(-1, 1, 28, 28)[..., 4:24, 4:24]
        x = nn.functional.avg_pool2d(x, 2).flatten(1)
        return self.l2(self.l1(x) ** 2)


def load_model():
    """SquareMLP with its trained weights, in evaluation mode on the CPU."""
    model = SquareMLP().double()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()

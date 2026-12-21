## SquareMLP: the Plaintext Model for MNIST Classification

The directory `harness/mnist` holds the plaintext model that the harness runs next to the encrypted one: SquareMLP,
the network of Lattica's MNIST submission (see `submission_remote/mnist/README.md`). `model.py` defines it and
loads its trained weights, `squaremlp.pt`. It reaches 97.08% accuracy on the 10,000 test images.

### Getting Started

To run the code, you'll first need to install the necessary Python packages. It uses the `torch` and `torchvision` modules, which are listed in the `requirements.txt` file.

1. **Install dependencies:** It is recommended to use a virtual environment to manage project dependencies.

```
pip install -r requirements.txt
```

2. **Run the script:**

```
python3 harness/mnist/mnist.py
```

**How it works**

The `mnist.py` script loads SquareMLP with its weights and evaluates it on the MNIST test set. The weights come
with the submission, so nothing is trained. The harness calls `run_predict` for the plaintext model's predictions
on a batch, and `export_test_pixels_labels` for the batch's images and labels.

**Example output**

```
❯ python3 harness/mnist/mnist.py

Evaluating model on test data...
Accuracy on test data: 97.08%
```

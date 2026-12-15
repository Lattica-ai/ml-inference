# Lattica CIFAR-10 Submission

This is Lattica's submission to the CIFAR-10 workload of the FHE benchmarking suite's ML inference benchmark. It
runs ResNet20 under RNS-CKKS on a remote Lattica worker with a GPU. The client is this folder's code with the
[`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the execution environment, the cryptographic
parameters, the circuit with its level management, the measured performance, and how to run the submission.

---

## Workload configuration

* **Mode:** SINGLE (size `0`), the single image. This submission covers no batched size.
* **Query:** one image
* **Model input:** a 32x32 RGB image
* **Result:** the image's ten class scores. The prediction is the class with the highest score.

---

## The model

The model has the harness's ResNet20 architecture (`harness/cifar10/resnet20.py`): a first convolution, three
stages of three residual blocks with 16, 32 and 64 channels, a 1x1 convolution on the shortcut of the two blocks
that change the map's size, average pooling and a fully connected layer.

Two things differ from the harness's model:

* **Weights:** the public pretrained `cifar10_resnet20` of
  [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) (92.6% test accuracy in the
  clear), not weights trained by the harness.
* **Activations:** each ReLU is a polynomial, as described under [The circuit](#the-circuit).

---

## Execution environment

**Client**

* AWS EC2 c8a.8xlarge, in the server's region (us-east-1)
* AMD EPYC 9R45: 32 vCPUs, 64 GB RAM

**Server**

* AWS EC2 g7e.2xlarge
* One NVIDIA GB202 GPU (96 GB)
* 8 vCPUs, 64 GB RAM

The client reaches the server through Lattica's public API, so the evaluation key's upload and the harness's
encrypted computation stage include that network.

---

## Cryptographic parameters and security

The submission uses the following parameters:

* **Ring dimension:** 2**16 = 65536
* **Total modulus size:** ~1497 bits (210 compute levels + 738 bootstrapping + 549 GHS)
* **Secret key distribution:** sparse ternary, Hamming weight 1024

With this secret key distribution, the ring dimension supports a modulus of up to ~1721 bits at the 128-bit
security target. The ~1497-bit modulus used here is below that bound, so the parameters are at least 128-bit
secure.

---

## Stages

| Stage | Script | What it does |
|------:|--------|--------------|
| 2.1 | `server_get_params` | Takes an access token for the model and fetches the model's cryptographic context from the backend. |
| 2.2 | `client_key_generation` | Rebuilds the context's lookup tables and generates the key locally. |
| 2.3 | `server_upload_ek` | Uploads the evaluation key, which the worker preprocesses. |
| 3 | none | Nothing to run: the model is already deployed on the worker. |
| 5 | `client_preprocess_input` | Scales the image's pixels to 0-255 and lays them out as the model's input. |
| 6 | `client_encode_encrypt_input` | Normalizes and encrypts the image as one query of one ciphertext. |
| 7 | `server_encrypted_compute` | Sends the query to the worker, which computes the image's encrypted class scores. Saves the worker's timing. |
| 8 | `client_decrypt_decode` | Decrypts the class scores and writes the highest class to the harness's predictions file. |
| 9 | none | Nothing to run. |

The secret key never leaves the client: the worker gets the evaluation key, the encrypted query and nothing
else. The worker returns one ciphertext, and the class scores are the only values the client decrypts.

---

## The circuit

The client sends the image as one ciphertext of 2**14 slots: channel `c` of the pixel at `(row, column)` is slot
`(row * 32 + column) * 16 + c`. RGB is zero-padded to 16 channels, so the first convolution reads the layout the
first stage works in.

The worker runs the whole network on that ciphertext:

* **Convolutions.** A feature map stays in one ciphertext through all three stages. Each convolution has its
  batch norm folded in and takes one level.
* **Activations.** ReLU(x) = (x + |x|) / 2, with |x| as a polynomial of degree 63. Each activation is scaled to
  [-1, 1] first, by a constant folded into the convolution before it. The polynomial takes six levels.
* **Bootstraps.** A bootstrap sits before every ReLU, 19 per image. The ReLU takes six of the seven levels a
  bootstrap restores and the next convolution the seventh, so every convolution runs at the bottom of the chain.
* **Head.** The average pooling is a sum over each channel's slots, and its factor is folded into the fully
  connected layer, which takes the last level.

---

## Pipeline levels breakdown

### 2D moduli chain

We are using a technique that we call a *2D modulus chain*, which allows us to decouple optimizations related to
plaintext scaling via mod-switching, and optimizations related to the machine register size.

Each ROW of our 2D chain is a single int64 number, which is the product of one or more "good" primes.
Conceptually, each element in the 2D chain can be consumed as a level (in the context of mod-switching), so the
overall number of levels is the sum of the number of COLs in each ROW. However, the size and computational
overhead grows with the number of ROWS rather than with the number of levels.

### Moduli chain structure
```python
full_q_list_precision=(
                    (60, 30),  # two levels
                    (60, 30),
                    (60, 30),
                    (30,),     # one level
                ),             # seven 30-bit levels in four rows, restored by each bootstrap
q0_precision        = 53       # plus q0, the bootstrap's base prime, under these rows
ghs_keyswitch_scale = 9*(61,)  # scale-up by additional 549 bits

input_pt_scale    = 2**30
n_slots           = 2**14      # per ciphertext: a 32x32 map with 16 channels
```

### Scale management and level consumption

* Every level is a 30-bit prime: a convolution takes one, and a ReLU's polynomial takes six.
* A bootstrap restores seven levels, and the ReLU and the convolution after it spend all seven.
* An image takes 19 bootstraps: one after the first convolution and two in each of the nine residual blocks.

---

## Performance characteristics

These are the single image's numbers, from the three runs in `measurements/cifar10/single`.

* Evaluation key: 5.1 GB
* Encrypted query: 2.5 MB
* Encrypted result: 1.0 MB
* Total inference time: 1.08 - 1.13 s (**includes network time**, of which 0.05 - 0.09 s are the backend's
  overhead and the transfer to and from the worker)
* Compute inference time: 180 ms (**compute time only**)

---

## Comparative reference

Relative to the reference implementation provided with the benchmark suite, ResNet-20 with FHEON's diagonal
primitives on OpenFHE, a CPU run: the averages of its three runs in the suite's
[`measurements/cifar10/single`](https://github.com/fhe-benchmarking/ml-inference/tree/main/measurements/cifar10/single).

| **Stage** | **Lattica** | **Reference** |
| --- | --- | --- |
| **Key Generation** | 13.4 s, plus 14.6 s to upload the evaluation key and preprocess it on the worker | 16.8 s |
| **Encrypted model preprocessing** | 0 s (the model is on the worker) | 5.5 ms |
| **Input encryption** | 1.14 - 1.16 s | 0.34 - 0.41 s |
| **Encrypted computation** | 0.180 s computing on the worker; 0.21 - 0.25 s for the whole backend, without the query's upload and the result's download | 140.0 - 142.8 s |
| **Result decryption** | 1.08 - 1.10 s | 0.30 - 0.49 s |
| **Public & evaluation keys** | 5.1 G | 26.8 G |
| **Encrypted input** | 2.5 M | 22.0 M |
| **Encrypted result** | 1.0 M | 4.0 M |

* The encrypted computation is about **780x faster** in the worker's computation alone, and about **625x** with the
  whole backend's time, against the reference's local encrypted computation stage. Neither includes the network.
* The keys, the encrypted input and the encrypted result are **5.3x, 8.8x and 4x smaller**, respectively.

---

## Running the submission

Install the harness's dependencies as the top-level README describes, then run the single image from the
repository root. The harness installs this folder's `requirements.txt` (`lattica-query`) itself.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
python3 harness/run_submission.py 0 --dataset cifar10 --remote --num_runs 3
```

The submission needs no account: the model is public, and stage 2.1 takes a demo token for it.

Notes on what the harness reports:

* **Server Reported.** `Encrypted computation` is the worker's own time for the homomorphic pipeline on the GPU,
  `Backend overhead` the backend's own time around it, and `Upload time` the query's way to the worker and the
  result's way back. The harness's `Encrypted computation` stage is the query's whole round trip: its upload,
  the backend and the result's download included.
* **Encrypted model preprocessing** reads zero: the model is compiled on Lattica's backend and stays on the
  server.
* **Key Generation** is local. The evaluation key's upload and the worker's preprocessing of it are the
  harness's `Communication: Upload evaluation key` step.
* **Public and evaluation keys** is the evaluation key, the part of the key the worker gets.
* **Input encryption**, **Encrypted computation** and **Result decryption** each include about 0.8 s of
  starting the stage's script and loading the client. The encryption itself takes 0.31 s, the query's round trip
  0.30 - 0.35 s and the decryption 0.25 s.

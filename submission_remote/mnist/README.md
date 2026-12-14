# Lattica MNIST Submission

This is Lattica's submission to the MNIST workload of the FHE benchmarking suite's ML inference benchmark. It runs
a batched neural network under RNS-CKKS on a remote Lattica worker with a GPU. The client is this folder's code
with the [`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the execution environment, the cryptographic
parameters, the circuit, and how to run the submission.

---

## Workload configuration

* **Modes:** all four sizes: SINGLE (`0`, 1 image), SMALL (`1`, 100 images), MEDIUM (`2`, 1,000 images) and
  LARGE (`3`, 10,000 images).
* **Query:** the size's whole batch is one query, computed in one pass. Each size has its own model on the
  worker, compiled for its batch.
* **Model input:** a batch of 28x28 grayscale images
* **Result:** each image's ten class probabilities. The prediction is the most probable class.

---

## The model

A two-layer network with a square activation:

1. On the client, before encryption: normalization with the training set's mean and standard deviation, then
   the 20x20 centre of the image, averaged over 2x2 blocks into 100 values.
2. A fully connected layer of 32 units, without bias.
3. x -> x^2.
4. A fully connected layer of 10 units, without bias.
5. On the client, after decryption: a softmax.

The weights are our own, trained on the MNIST training set, and stored as multiples of 2^-8, so the network
computed under encryption is the one evaluated in the clear: 97.08% accuracy on the 10,000 test images.

The network, its weights and its cryptographic parameters are public, as the `mnist_fc` example of Lattica Studio:
[`mnist_fc.py`](https://github.com/Lattica-ai/lattica-studio/blob/main/lattica_build_src/lattica_build/examples/advanced/mnist_fc.py)
and its weights,
[`mnist_fc_model.pt`](https://github.com/Lattica-ai/lattica-studio/blob/main/lattica_build_src/lattica_build/examples/advanced/data/mnist_fc_model.pt).
The submission runs that example: it takes the harness's pixels in [0, 1] and normalizes them in its client step.

---

## Execution environment

**Client**

* AWS EC2 c8a.8xlarge (us-east-1)
* AMD EPYC 9R45: 32 vCPUs, 64 GB RAM

**Server**

* One NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB), at a 400 W power limit
* A Lattica worker on that GPU, with this submission's four models

The client reaches the worker over the internet, so the evaluation key's upload and the harness's encrypted
computation stage include that network.

---

## Cryptographic parameters and security

The submission uses the following parameters for all four sizes:

* **Ring dimension:** 2**12 = 4096
* **Modulus:** one 61-bit prime
* **Secret key distribution:** uniform ternary; error standard deviation 3.19
* **Key switching:** BV decomposition in base 2^22, 4 digits

At this ring dimension the HE standard allows a modulus of up to 109 bits for 128-bit security with a ternary
secret. The 61-bit modulus is below that bound, so the parameters are at least 128-bit secure.

---

## Stages

| Stage | Script | What it does |
|------:|--------|--------------|
| 2.1 | `server_get_params` | Takes an access token for the size's model and fetches the model's cryptographic context from the backend. |
| 2.2 | `client_key_generation` | Rebuilds the context's lookup tables and generates the key locally. |
| 2.3 | `server_upload_ek` | Uploads the evaluation key. |
| 3 | none | Nothing to run: the models are already deployed on the worker. |
| 5 | `client_preprocess_input` | Lays out the images as the model's input. |
| 6 | `client_encode_encrypt_input` | Normalizes, crops and averages each image, then encrypts the batch as one query. |
| 7 | `server_encrypted_compute` | Sends the query to the worker, which computes the batch's encrypted class scores. Saves the worker's timing. |
| 8 | `client_decrypt_decode` | Decrypts the class probabilities and writes each image's most probable class to the harness's predictions file. |
| 9 | none | Nothing to run. |

The secret key never leaves the client: the worker gets the evaluation key, the encrypted query and nothing
else.

---

## The circuit

**Layout.** Each of an image's 100 features is one ciphertext, and the batch's images lie along its slots: the
query is 100 ciphertexts per 2,048 images. A batch smaller than 2,048 repeats to fill a power of two of slots.
The 10,000-image batch takes five groups of 2,048.

**Computation.** With the images along the slots, every weight is a scalar shared by all the images:

* The first layer multiplies the 100 input ciphertexts by scalar weights and sums them into 32 ciphertexts.
* The activation squares each of the 32. The square's relinearization is the circuit's only key switch.
* The second layer multiplies the 32 squares by scalar weights and sums them into the 10 result ciphertexts.

There are no rotations, so the evaluation key is the relinearization key alone.

**Scales.** The input is encoded at 2^14 and the weights at 2^8. The result reaches 2^52 with no rescaling, inside
the 61-bit modulus.

---

## Performance characteristics

These are the averages of the three runs per size in `measurements/mnist`.

| | Single | Small | Medium | Large |
|---|---|---|---|---|
| Compute inference time (**compute time only**) | 0.065 ms | 0.066 ms | 0.065 ms | 0.141 ms |
| Total inference time (**includes network time**) | 0.97 s | 0.96 s | 0.96 s | 1.26 s |
| Encrypted query | 3.1 MB | 3.1 MB | 3.1 MB | 15.6 MB |
| Encrypted result | 640 KB | 640 KB | 640 KB | 3.1 MB |
| Evaluation key | 128 KB | 128 KB | 128 KB | 128 KB |
| Accuracy | correct in all 3 runs | 98 / 100 | 981 / 1,000 | 9,704 / 10,000 |

* **Most stage times are Python start-up.** The harness runs each stage as a new Python process, and starting
  one with its imports (PyTorch and the client) takes 0.79 s on the client machine. The stages the client runs
  take 0.8 - 1.3 s (1.8 s for the large batch's preprocessing, which parses 10,000 lines of text), so these times
  measure mostly that launch: the stage's own work (key generation, encryption, the query's round trip,
  decryption) is the remaining 0.01 - 0.5 s.
* The total inference time is the harness's encrypted computation stage: 0.79 s of it is the launch, and the
  query's way to the worker and the result's way back take 0.07 s (0.23 s for the large batch).
* The medium and large batches' accuracy is 982, 980 and 981, and 9,706, 9,703 and 9,704, in the three runs: the
  scheme's noise flips a few predictions where the network's two most probable classes are nearly equal.

---

## Comparative reference

Relative to the reference implementation provided with the benchmark suite, a CPU run, from its measurements of
February 2026 in the suite's `measurements/mnist` (single, small and medium; it has no large run). Each cell is
Lattica / reference:

| **Stage** | **Single** | **Small** | **Medium** |
| --- | --- | --- | --- |
| **Key Generation** | 0.82 s, plus 0.84 s to upload the key / 0.98 s | 0.85 s, plus 0.85 s / 0.97 s | 0.83 s, plus 0.86 s / 0.97 s |
| **Encrypted model preprocessing** | 0 s (the model is on the worker) / 4 ms | 0 s / 4 ms | 0 s / 4 ms |
| **Input encryption** | 0.83 s / 0.09 s | 0.82 s / 3.06 s | 0.85 s / 35.9 s |
| **Encrypted computation** | 0.97 s end-to-end, 0.065 ms of it on the worker / 7.63 s | 0.96 s, 0.066 ms / 645.8 s | 0.96 s, 0.065 ms / 6,512.7 s |
| **Result decryption** | 0.79 s / 0.08 s | 0.79 s / 2.54 s | 0.79 s / 24.7 s |
| **Public & evaluation keys** | 128.2 K / 1.0 G | 128.2 K / 1.0 G | 128.2 K / 1.0 G |
| **Encrypted input** | 3.1 M / 5.0 M | 3.1 M / 500.3 M | 3.1 M / 4.9 G |
| **Encrypted result** | 640.1 K / 1.0 M | 640.1 K / 100.2 M | 640.1 K / 1001.6 M |
| **Accuracy** | correct / not recorded | 98 / 96 of 100 | 981 / 974 of 1,000 |

* The encrypted computation stage is about **7.9x, 670x and 6,800x faster** end-to-end for the single, small
  and medium sizes.
* The keys are about **8,000x smaller**; the encrypted input and result are about **1.6x, 160x and 1,600x
  smaller**.

---

## Running the submission

Install the harness's dependencies as the top-level README describes, set `LATTICA_BE_URL` to the worker's address
(given separately), then run the sizes from the repository root. The harness installs this folder's
`requirements.txt` itself.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
export LATTICA_BE_URL=<the worker's address>
python3 harness/run_submission.py 0 --dataset mnist --remote --num_runs 3
python3 harness/run_submission.py 1 --dataset mnist --remote --num_runs 3
python3 harness/run_submission.py 2 --dataset mnist --remote --num_runs 3
python3 harness/run_submission.py 3 --dataset mnist --remote --num_runs 3
```

The submission needs no account: stage 2.1 takes a demo token for the size's model.

Notes on what the harness reports:

* **Server Reported.** `Encrypted computation` is the worker's own time for the homomorphic pipeline on the GPU,
  `Backend overhead` the backend's own time around it, and `Upload time` the query's way to the worker and the
  result's way back. The harness's `Encrypted computation` stage is the query's whole round trip: its upload,
  the backend and the result's download included.
* **Encrypted model preprocessing** reads zero: the models are compiled on the server and stay there.
* **Key Generation** is local. The evaluation key's upload is the harness's `Communication: Upload evaluation key`
  step.
* **Public and evaluation keys** is the evaluation key, the part of the key the worker gets.
* The client stages' times are mostly the launch of their Python process (see
  [Performance characteristics](#performance-characteristics)).

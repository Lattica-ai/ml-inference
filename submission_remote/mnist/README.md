# Lattica MNIST Submission

This is Lattica's submission to the MNIST workload of the FHE benchmarking suite's ML inference benchmark. It runs
SquareMLP, a batched neural network, under RNS-CKKS on a remote Lattica worker with a GPU. The client is this
folder's code and the shared `../lattica_submission.py`, with the
[`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the cryptographic parameters, the circuit, the execution
environment, the measured performance, the stages, and how to run the submission.

---

## Workload configuration

* **Sizes:** SINGLE (`0`, 1 image), SMALL (`1`, 100 images), MEDIUM (`2`, 1,000 images) and LARGE (`3`, 10,000
  images). Each size's batch is sent as one query.
* **Result:** one ciphertext per class for every 2,048 images: 10 ciphertexts for a batch of up to 2,048 images and
  50 for 10,000. The prediction for an image is the class with the highest of its ten scores.

---

## The model

SquareMLP is a two-layer network with a square activation:

1. On the client, before encryption: normalization with the training set's mean and standard deviation, then
   the 20x20 centre of the image, averaged over 2x2 blocks into 100 values.
2. A fully connected layer of 32 units, without bias.
3. x -> x^2.
4. A fully connected layer of 10 units, without bias.
5. On the client, after decryption: a softmax.

The weights are our own, trained on the MNIST training set, and stored as multiples of 2^-8, so the network
computed under encryption is the one evaluated in the clear: 97.08% accuracy on the 10,000 test images
(`python3 harness/mnist/mnist.py`). It replaces the harness's MLP, also as the plaintext model that the harness
compares the encrypted one with: [`harness/mnist/model.py`](../../harness/mnist/model.py) runs it in the clear with
the same weights.

The worker runs this network as the `mnist_fc` example of Lattica Studio,
[`mnist_fc.py`](https://github.com/Lattica-ai/lattica-studio/blob/main/lattica_build_src/lattica_build/examples/advanced/mnist_fc.py),
which also sets the cryptographic parameters below.

---

## Cryptographic parameters and security

The submission uses the following parameters for all four sizes:

* **Ring dimension:** 2^12 = 4096
* **Slots per ciphertext:** 2048
* **Modulus:** one 61-bit prime
* **Secret key distribution:** uniform ternary; error standard deviation 3.19
* **Key switching:** BV decomposition in base 2^22, 4 digits (no special primes)

For a uniform ternary secret at this ring dimension, Table 5.2 of the
[HE security guidelines](https://doi.org/10.62056/anxra69p1) (Bossuat et al., 2024), which the workload page cites,
allows a modulus of up to 106 bits for 128-bit security. The 61-bit modulus is below that bound, so the parameters
are at least 128-bit secure.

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

## Execution environment

**Client**

* AWS EC2 c8a.8xlarge (32 vCPUs, 64 GB RAM)

**Server**

* One NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB)

The client reaches the worker over the internet, so the harness's encrypted computation stage includes the query's
round trip.

---

## Performance characteristics

These are the averages of the three runs per size in `measurements/mnist`.

| | Single | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Correct, encrypted | 1 of 1 | 98 of 100 | 981 of 1,000 | 9,707 of 10,000 |
| Correct, SquareMLP in the clear | 1 of 1 | 98 of 100 | 981 of 1,000 | 9,708 of 10,000 |
| **GPU compute time** | **64 µs** | **65 µs** | **65 µs** | **144 µs** |
| Compute time per image | 64 µs | 0.65 µs | 65 ns | 14 ns |
| Server total | 2.3 ms | 2.0 ms | 2.3 ms | 3.3 ms |
| Encrypted query | 3.1 MB | 3.1 MB | 3.1 MB | 15.6 MB |
| Encrypted result | 640.1 KB | 640.1 KB | 640.1 KB | 3.1 MB |
| Evaluation key | 128.2 KB | 128.2 KB | 128.2 KB | 128.2 KB |
| GPU memory of the worker process | 0.8 GiB | 0.8 GiB | 0.8 GiB | 0.9 GiB |

* **Server total:** the sum of two `Server Reported` times in the results files: the compute (`Encrypted computation`)
  and the backend's handling of the request around it (`Backend overhead`: checking the token, loading the query
  onto the GPU and serializing the result). It leaves out the network: the query's way to the worker and back
  (`Upload time`) takes about 0.3 s (0.5 s for the large batch).
* **GPU memory:** each worker process's, from `nvidia-smi` after the runs, its CUDA context included.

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
| 8 | `client_decrypt_decode` | Decrypts the class probabilities. |
| 9 | `client_postprocess` | Writes each image's most probable class to the harness's predictions file. |

The secret key never leaves the client: the worker gets the evaluation key, the encrypted query and nothing
else.

Each stage runs as a new Python process, so about 0.8 s of each stage's time is start-up.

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
python3 harness/run_submission.py 0 --dataset mnist --model SquareMLP --remote --num_runs 3
python3 harness/run_submission.py 1 --dataset mnist --model SquareMLP --remote --num_runs 3
python3 harness/run_submission.py 2 --dataset mnist --model SquareMLP --remote --num_runs 3
python3 harness/run_submission.py 3 --dataset mnist --model SquareMLP --remote --num_runs 3
```

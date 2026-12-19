# Lattica CIFAR-10 Submission

This is Lattica's submission to the CIFAR-10 workload of the FHE benchmarking suite's ML inference benchmark. It
runs PrismaNet5, a CIFAR-10 network that Lattica trained for this benchmark, under RNS-CKKS on a remote Lattica
worker with a GPU. The client is this folder's code with the
[`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the cryptographic parameters, the circuit, the execution
environment, the measured performance with a comparison to the suite's reference, the stages, and how to run the
submission.

---

## Workload configuration

This submission covers three instance sizes, each as one query:

* **Single (size 0):** one image, on the one-image model.
* **Small (size 1):** 100 images in one query, on the batched model for 100 images.
* **Medium (size 2):** 1,000 images in one query, on the batched model for 1,000 images.
* **Query:** an image is one ciphertext of 2^14 slots. A batched query is the encryption of the (images, 16384)
  tensor of its images' slot vectors, one ciphertext per image.
* **Result:** one ciphertext per query, from which the client reads each image's ten class scores. The prediction
  is the class with the highest score.

---

## The model

The model, PrismaNet5, is a convolutional network built to take one bootstrap per image. It replaces the harness's
ResNet20, also as the plaintext model that the harness compares the encrypted one with:
[`harness/cifar10/prismanet5.py`](../../harness/cifar10/prismanet5.py) runs it in the clear with the same weights.

| Layer | Operation | Output |
|-------|-----------|--------|
| Stem | 3x3 convolution with a plus-shaped kernel, batch norm, activation | 16 channels, 32x32 |
| Layer 1 | 3x3 convolution with stride 2 in 16 groups, batch norm, activation | 64 channels, 16x16 |
| Layer 2 | 3x3 convolution with stride 2, batch norm, activation | 256 channels, 8x8 |
| Layer 3 | 3x3 convolution, batch norm | 256 channels, 8x8 |
| Head | squared spectrum of each channel, then a fully connected layer | 10 class scores |

* **Activations.** Each activation is a polynomial of degree 4 with its own coefficients per channel.
* **Plus-shaped stem.** The stem's kernel keeps the center row and column of a 3x3 kernel, five taps per color;
  its corners are zero.
* **Grouped convolution.** In layer 1, each output channel reads one of the stem's 16 channels: output channel o
  reads channel o / 4, rounded down.
* **Row ends.** Layers 2 and 3 read, past the end of a row of the 8x8 map, the first pixel of the next row, and
  zeros above and below the map.
* **Zeroed pixels.** Layer 2 reads layer 1's 16x16 map with 18 pixels of every channel set to zero: the bottom row,
  and the last pixel of the two rows above it. Without these zeros, layer 2's convolution would write part of its
  output outside the 2^14 coefficients that hold its map (see [The circuit](#the-circuit)). The network is trained
  with these convolutions and these zeros.
* **Head.** Channel c's 8x8 map, read row by row, is a sequence of 64 values, and Z_c(Y) is the polynomial with
  these coefficients. The head takes |Z_c(y)|^2 at the 64 roots y of Y^64 = i, which is 16,384 values for the 256
  channels, and applies a fully connected layer to them. The trained layer uses five combinations of them per
  channel: the sums of the products of two of the sequence's values at distances 0, 1, 7, 8 and 9. For a pixel
  away from the map's edges these are the pixel with itself, with the next pixel in its row and with the three
  pixels under it.

**Training.** The network is distilled from two ReLU networks of the same shape. Teachers and student are trained
on the 50,000 CIFAR-10 training images mixed with generated images: 70% of every batch comes from the one million
CIFAR-10 images of [Wang et al., 2023](https://arxiv.org/abs/2302.04638)
(`cifar10/1m.npz` of [`P2333/DM-Improves-AT`](https://huggingface.co/datasets/P2333/DM-Improves-AT)).

**Accuracy in the clear.** 90.23% on the 10,000 test images (`python3 harness/cifar10/cifar10.py`). On the
benchmark's subsets: the Single image right, 95 of 100 on Small and 905 of 1,000 on Medium.

---

## Cryptographic parameters and security

All three models use the same parameters:

* **Ring dimension:** 2^15 = 32768
* **Slots per ciphertext:** 2^14
* **Secret key distribution:** sparse ternary, Hamming weight 1024
* **Total modulus size:** 828.3 bits in 23 primes, the special primes included

| Primes | Bits |
|--------|-----:|
| Ten of 31 bits | 310.0 |
| Six of 26 bits | 156.3 |
| The base q0: one of 26 bits and one of 31 bits | 57.0 |
| Five special primes of 61 bits, for key switching | 305.0 |

No key or ciphertext has a larger modulus than these 828.3 bits. The model's keys and its fresh ciphertext have
these moduli:

| Key or ciphertext | log2 of its modulus |
|-------------------|--------------------:|
| Relinearization, rotation and conjugation keys | at most 828.3 |
| Level-conserving CoeffsToSlots key | 645.3 |
| Dense-to-sparse key (under the bootstrap's sparse secret) | 31.0 |
| Fresh ciphertext | 244.3 |

With this secret key distribution, the ring dimension supports a modulus of up to 836 bits at the 128-bit security
target. The bound comes from the cheapest attack we know, the dual hybrid attack with a Meet-LWE guess that also
tries the ring's rotations of the secret, in the MATZOV cost model: it crosses 128 bits at about 838 bits. The
828.3-bit modulus is below the bound.

The dense-to-sparse key is an RLWE sample at q0's 31-bit prime alone, under the bootstrap's sparse secret of Hamming
weight 30. That secret has nonzero coefficients only at even powers of X, so the key splits into two RLWE samples of
dimension 2^14 with the same secret. The same attack, counting the ring's rotations, puts them at 131.1 bits.

---

## The circuit

**Client, before the query**

1. **Pack.** The 3x32x32 image becomes fifteen copies, one per color and stem tap: copy 5c + t is color c shifted
   by tap t, which is no shift or one pixel either way along x or along y, with zeros shifted in. They fill the
   first 15 of the 16 channels of a 32x32 map, laid out over the 2^14 slots.
2. **Normalize and encrypt.** On the image's slots, the client block multiplies by 1 / std and adds
   -mean / std. The shifted-in pixels and the empty channel stay zero, so the zero padding holds after
   normalization. The client encrypts at scale 2^26. The fresh ciphertext has a 244.3-bit modulus: the base q0
   (57 bits), six 26-bit primes and one 31-bit prime.

**On the worker, one image**

3. **Stem convolution (0.16 ms).** The plus-shaped convolution to 16 channels at 32x32, with batch norm folded in.
   Each copy is one of the kernel's taps, so it is a 1x1 convolution over the copies, with 16 diagonals.
4. **Stem activation (0.11 ms).** A degree-4 polynomial per channel, in two levels.
5. **Layer 1 convolution (0.18 ms).** 3x3, stride 2, to 64 channels at 16x16, in 16 groups (each output reads one
   of the 16 inputs), with zero padding. It runs in the slot domain with 32 diagonals.
6. **Layer 1 activation (0.10 ms).** Degree 4 per channel.
7. **Fused SlotsToCoeffs (0.37 ms), two levels.** S1 in one level, then layer 2's convolution (3x3, stride 2, to
   256 channels at 8x8) as one more. The output is coefficient-encoded at the bootstrap's input scale. Past a row's
   end, the convolution reads the first pixel 2 rows down in layer 1's 16x16 map. S1's matrix also zeroes the 18
   pixels per channel that the convolution would move past the end of a channel's 64 coefficients. With them at
   zero, the output's first 2^14 coefficients hold the map and the other 2^14 hold nothing.
8. **Bootstrap (2.09 ms),** on the real parts only:
   * ModRaise (0.06 ms).
   * CoeffsToSlots (0.80 ms): a 32-rotation sum, then 63- and 31-diagonal levels.
   * EvalMod (0.63 ms): the sine.
   * Layer 2's activation (0.11 ms): degree 4 on the sine's output.
   * SlotsToCoeffs with S1 only, in two levels, then layer 3's convolution as a third (0.49 ms). The convolution is
     3x3, stride 1, 256 channels, with batch norm and no activation. The last transform stage (S2) is skipped, so
     slot 64 c + t holds Z_c(z_t): the head's polynomial Z_c (see [The model](#the-model)) at the root
     z_t = exp(2 pi i 5^t / 256) of Y^64 = i.
   * The bootstrap keeps two levels for the head.
9. **Head (0.33 ms).**
   * One conjugation (0.04 ms) and one product v conj(v) (0.04 ms) give |Z_c(z_t)|^2 in every slot.
   * One linear map (0.25 ms) takes the 16,384 values to the 10 class scores, repeated with period 16. The head's
     five combinations per channel and its batch norm are folded into this matrix.
10. **Result.** One ciphertext. The client decrypts it, keeps the first 10 values and takes the largest.

The step times are from a profile of the one-image model. They add up to 3.34 ms, within the 3.3 - 3.4 ms compute
time in [Performance characteristics](#performance-characteristics).

**Batched queries (100 or 1,000 images)**

* **Input.** The client encrypts one ciphertext per image and sends them as one query, of at most 1,024 images.
  The client block holds one copy of the two normalization vectors, which broadcasts over the query's images.
* **Pairs.** For a query of n images, the worker joins image p and image n/2 + p as one complex ciphertext a + i b
  for the stem's convolution, and one conjugation splits them before the stem's activation. They are joined again
  for layer 1's convolution and split again before layer 1's activation, so both convolutions run on half as many
  ciphertexts. The convolutions' weights are halved, and their biases move into the activations' polynomials.
* **Pairs through the bootstrap's first half.** After layer 1's activation the two images are joined a third time,
  for the fused SlotsToCoeffs, ModRaise and CoeffsToSlots, which also run on half as many ciphertexts. Layer 2's
  convolution writes each image's map on its own half of the coefficients, because the zeroed pixels leave the
  other half empty: image a's map is in the first 2^14 coefficients and image b's in the other 2^14. The
  conjugation that ends CoeffsToSlots returns the two maps as its real and imaginary parts, and EvalMod and
  everything after it run on each image.
* **Batch axes.** From layer 1's activation on, every operation takes the batch as axes and works on a few
  ciphertexts at a time, which bounds its GPU memory.
* **Gather.** After the head, image b's ten scores repeat with period 16 over its ciphertext's slots, so its
  plaintext is a polynomial in X^1024. One matrix multiply over the batch multiplies it by X^b, an exact plaintext
  at scale 1 that takes no level, and adds the products into one ciphertext. With 16,384 slots and period 16 there
  are 1,024 positions per class, which caps a query at 1,024 images.
* **Client.** For each class, the 1,024 decrypted values are a 1,024 x n matrix times the images' scores. The matrix
  is 32 times one with orthonormal columns, so its conjugate transpose, divided by 1,024, recovers the scores.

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

These numbers are from three harness runs of each size, in `measurements/cifar10`.

| | Single | Small | Medium |
|---|---:|---:|---:|
| Images in the query | 1 | 100 | 1,000 |
| Correct predictions | 1 of 1 | 95 of 100 | 905, 906 and 905 of 1,000 |
| Harness's plaintext model (PrismaNet5 in the clear) | | 95 of 100 | 905 of 1,000 |
| **GPU compute time** | **3.3 - 3.4 ms** | **132.6 - 132.8 ms** | **1.357 - 1.358 s** |
| Server total | 0.24 s | 2.4 - 3.3 s | 20.7 - 27.8 s |
| Key generation | 2.6 s | 2.6 s | 2.5 s |
| Evaluation key upload | 3.0 s | 2.7 s | 2.7 s |
| Input encryption stage | 0.94 - 0.96 s | 1.25 - 1.46 s | 4.2 - 5.3 s |
| Result decryption stage | 0.93 - 0.94 s | 0.94 s | 0.93 - 0.99 s |
| Evaluation key | 401.5 MB | 401.5 MB | 401.5 MB |
| Cryptographic context | 277.5 KB | 277.3 KB | 277.3 KB |
| Encrypted query | 1.3 MB | 125.0 MB | 1.2 GB |
| Encrypted result | 512.1 KB | 512.1 KB | 512.1 KB |
| GPU memory of the worker process | 2.8 GiB | 5.7 GiB | 28.8 GiB |

* **Server total:** the sum of the three `Server Reported` times in the results files: the compute
  (`Encrypted computation`), the backend's handling of the request around it (`Backend overhead`: checking the token,
  loading the query onto the GPU and serializing the result), and the query's way to the worker and back
  (`Upload time`). The network dominates it in every size: the query's way to the worker and back takes 0.23 s for one
  image, 2.2 - 3.1 s for 100 images and 19 - 26 s for 1,000.
* **Compute per image:** 3.3 ms for one image, 1.33 ms in the 100-image query and 1.36 ms in the 1,000-image query.
* **The 1,000-image query's upload:** the 1.25 GB query takes 19 - 26 s, so stage 7 allows it 10 minutes instead of
  `lattica-query`'s 10 s.
* **GPU memory:** each worker process's, from `nvidia-smi` after the runs, its CUDA context included.

---

## Comparative reference

Relative to the reference implementation provided with the benchmark suite, ResNet-20 with FHEON's diagonal
primitives on OpenFHE, a CPU run: the three runs of each size in the suite's
[`measurements/cifar10`](https://github.com/fhe-benchmarking/ml-inference/tree/main/measurements/cifar10). The
reference has runs of Single and Small only. Lattica runs its own network, PrismaNet5 (see
[The model](#the-model)), not ResNet-20.

| **Stage** | **Lattica, Single** | **Reference, Single** | **Lattica, Small** | **Reference, Small** |
| --- | --- | --- | --- | --- |
| **Key Generation** | 2.6 s, plus 3.0 s to upload the evaluation key | 16.8 s | 2.6 s, plus 2.7 s to upload the evaluation key | 22.4 s |
| **Encrypted model preprocessing** | 0 s (the model is on the worker) | 5.5 ms | 0 s (the model is on the worker) | 17.1 ms |
| **Input encryption** | 0.94 - 0.96 s | 0.34 - 0.41 s | 1.25 - 1.46 s | 6.35 - 6.70 s |
| **Encrypted computation** | 3.3 - 3.4 ms computing on the GPU; 1.32 - 1.37 s for the whole stage, network included | 140.0 - 142.8 s | 132.6 - 132.8 ms computing on the GPU; 3.5 - 4.4 s for the whole stage, network included | 14,349 - 14,370 s |
| **Result decryption** | 0.93 - 0.94 s | 0.30 - 0.49 s | 0.94 s | 8.45 - 8.65 s |
| **Public & evaluation keys** | 401.5 M | 26.8 G | 401.5 M | 26.8 G |
| **Encrypted input** | 1.3 M | 22.0 M | 125.0 M | 2.1 G |
| **Encrypted result** | 512.1 K | 4.0 M | 512.1 K | 400.3 M |

* The encrypted computation is about **42,000x faster** on Single and **108,000x** on Small in the computation on
  the GPU alone, and about **105x** and **3,600x** in the harness's whole encrypted computation stage, against the
  reference's local stage. Lattica's stage includes the query's round trip over the internet and the stage's
  Python start-up.
* The keys are **68x** smaller, the encrypted input about **17x**, and the encrypted result **8x** on Single and
  **800x** on Small.
* On Small, Lattica gets 95 of the 100 images right and the reference 93.

---

## Stages

| Stage | Script | What it does |
|------:|--------|--------------|
| 2.1 | `server_get_params` | Takes an access token for the size's model and fetches the model's cryptographic context from the backend. |
| 2.2 | `client_key_generation` | Rebuilds the context's lookup tables and generates the key locally. |
| 2.3 | `server_upload_ek` | Uploads the evaluation key. |
| 3 | none | Nothing to run: the model is already deployed on the worker. |
| 5 | `client_preprocess_input` | Lays each image's pixels out as the model's slot vector. |
| 6 | `client_encode_encrypt_input` | Normalizes and encrypts the images as one query of 1, 100 or 1,000 images. |
| 7 | `server_encrypted_compute` | Sends the query to the worker, which computes the encrypted class scores. Saves the worker's timing. |
| 8 | `client_decrypt_decode` | Decrypts the result. |
| 9 | `client_postprocess` | Reads each image's class scores from the decrypted result and writes each image's highest class to the harness's predictions file. |

Single, Small and Medium run three public models, for 1, 100 and 1,000 images per query. The secret key never
leaves the client: the worker gets the evaluation key, the encrypted query and nothing else. The worker returns one
ciphertext per query, and the class scores are the only values the client decrypts.

Each stage runs as a new Python process, so about 0.8 s of each stage's time is start-up. The encrypted computation
stage takes about 1.1 s more than the server total (1.4 s for the 1,000-image query): the 0.8 s start-up and the
client's own work around the request.

---

## Running the submission

Install the harness's dependencies as the top-level README describes, set `LATTICA_BE_URL` to the worker's address
(given separately), then run the sizes from the repository root. The harness installs this folder's
`requirements.txt` (`lattica-query` and `lattica-fhe-core`) itself.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
export LATTICA_BE_URL=<the worker's address>
python3 harness/run_submission.py 0 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 1 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 2 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
```

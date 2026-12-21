# Lattica CIFAR-10 Submission

PrismaNet5 classifies encrypted CIFAR-10 images with one bootstrap per image. The client encrypts the
images using RNS-CKKS and sends them to a GPU worker. The worker returns all ten class scores for
every image in a single ciphertext. Only the client decrypts the scores.

The [harness](#performance-characteristics) measured mean homomorphic computation times of **2.68 ms**
for one image, **93.17 ms** for 100 images and **978.37 ms** for 1,000 images. The diagram shows
a separate GPU profile of the single-image query.

![PrismaNet5 on one image: the network, the time each encrypted step takes, and the modulus it spends](prismanet5_single.png)

---

## Workload configuration

* **Sizes:** SINGLE (`0`, 1 image), SMALL (`1`, 100 images) and MEDIUM (`2`, 1,000 images). Each size's batch is
  sent as one query.
* **Result:** one ciphertext per query. The prediction for an image is the class with the highest of its ten scores.

---

## The model

The harness evaluates [PrismaNet5 in the clear](../../harness/cifar10/prismanet5.py) with the same weights
as the encrypted model. It classifies **9,097 of 10,000 test images correctly (90.97%)**.
Run `python3 harness/cifar10/cifar10.py` from the repository root to reproduce the clear evaluation.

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
* **Head.** Each of the 256 channels contributes 64 spectral features. For a channel c, let Z_c(Y) be
  the polynomial whose coefficients are the values of its 8x8 map in row order. The head computes
  the squared magnitude of Z_c at each of the 64 roots of Y^64 = i. A single linear map combines
  these 16,384 features into ten class scores. Its weights and bias include the batch normalization
  and a ridge calibration fitted on the CIFAR-10 training images and their horizontal reflections.

---

## Cryptographic parameters and security

All three models use the same parameters:

* **Ring dimension:** 2^15 = 32768
* **Slots per ciphertext:** 2^14
* **Secret key distribution:** sparse ternary, Hamming weight 1024
* **Total modulus size:** 828 bits in 23 primes, the special primes included
* **Key switching:** hybrid decomposition with five special primes of 61 bits

| Primes | Bits |
|--------|-----:|
| Ten of 31 bits | 310 |
| Six of 26 bits | 156 |
| The base q0: one of 26 bits and one of 31 bits | 57 |
| Five special primes of 61 bits, for key switching | 305 |

With this secret key distribution, the ring dimension supports a modulus of up to 836 bits at the 128-bit security
target. The bound comes from the cheapest attack we know, the dual hybrid attack with a Meet-LWE guess that also
tries the ring's rotations of the secret, in the MATZOV cost model: it crosses 128 bits at about 838 bits. The
828-bit modulus is below the bound.

The dense-to-sparse key is an RLWE sample at q0's 31-bit prime alone, under the bootstrap's sparse secret of Hamming
weight 30. That secret has nonzero coefficients only at even powers of X, so the key splits into two RLWE samples of
dimension 2^14 with the same secret. The same attack, counting the ring's rotations, puts them at 131 bits.

---

## The circuit

The diagram tracks GPU time and the remaining ciphertext modulus for one image.
Each step time is the median of 16 warm replays profiled separately on the submission GPU.
The step medians sum to 2.695 ms. The harness times the full query independently.

**Client, before the query**

![What the client encrypts, and how each layer's map fills the 16,384 slots](prismanet5_packing.png)

1. **Pack.** Fifteen copies of the image, one per color and stem tap, fill the first 15 of the 16 channels of a
   32x32 map over the 2^14 slots. Copy 5c + t is color c shifted by tap t, with zeros shifted in.
2. **Normalize and encrypt.** On the image's slots, the client multiplies by 1 / std and adds -mean / std. The
   shifted-in pixels and the empty channel stay zero, so the zero padding holds after normalization. The client
   encrypts at scale 2^26. The fresh ciphertext has a 244-bit modulus: the base q0 (57 bits), six 26-bit primes and
   one 31-bit prime.

**On the worker, one image**

SlotsToCoeffs, which moves a ciphertext's values from its slots to its coefficients, runs twice below, each time in
two parts. The first part transforms each channel's values on their own: it takes them to the values of the
channel's polynomial at fixed points, where a convolution is one matrix over the channels per point. The second part
mixes the channels into coefficient order. Running convolutions inside SlotsToCoeffs follows NeuJeans
([Ju et al., 2024](https://arxiv.org/abs/2312.04356)).

3. **Stem convolution (0.121 ms).** The plus-shaped convolution to 16 channels at 32x32, with batch norm folded in.
   Each copy is one of the kernel's taps, so it is a 1x1 convolution over the copies, with 16 diagonals.
4. **Stem activation (0.088 ms).** A degree-4 polynomial per channel, in two levels.
5. **Layer 1 convolution (0.127 ms).** 3x3, stride 2, to 64 channels at 16x16, in 16 groups (each output reads one
   of the 16 inputs), with zero padding. It runs in the slot domain with 32 diagonals.
6. **Layer 1 activation (0.076 ms).** Degree 4 per channel.
7. **SlotsToCoeffs with layer 2's convolution (0.328 ms), two levels.** The first part in one level, then layer 2's
   convolution (3x3, stride 2, to 256 channels at 8x8) together with the second part in one more. The output is
   coefficient-encoded at the bootstrap's input scale. Past a row's end, the convolution reads the first pixel 2
   rows down in layer 1's 16x16 map. The first part's matrix also zeroes the 18 pixels per channel that the
   convolution would move past the end of a channel's 64 coefficients. With them at zero, the output's first 2^14
   coefficients hold the map and the other 2^14 hold nothing.
8. **Bootstrap (1.744 ms),** on the real parts only:
   * ModRaise (0.061 ms).
   * CoeffsToSlots (0.715 ms) returns the features to the slots in three groups of FFT stages.
     The first group preserves its level.
   * EvalMod (0.473 ms) uses a factored degree-12 cosine and four double-angle steps to approximate
     modular reduction in eight levels.
   * Layer 2's activation (0.092 ms): degree 4 on the sine's output.
   * SlotsToCoeffs with layer 3's convolution (0.403 ms): the first part in two levels, then layer 3's convolution as
     a third. The convolution is 3x3, stride 1, 256 channels, with batch norm and no activation. The second part is
     skipped, so slot 64 c + t holds Z_c(z_t): the head's polynomial Z_c (see [The model](#the-model)) at the root
     z_t = exp(2 pi i 5^t / 256) of Y^64 = i.
   * The bootstrap keeps two levels for the head.
9. **Head (0.211 ms).**
   * One conjugation and one product v conj(v) (0.066 ms together) give |Z_c(z_t)|^2 in every slot.
   * One linear map (0.145 ms) takes the 16,384 values to the 10 class scores, repeated with period 16. It combines
     the calibrated classifier and batch normalization. Single keeps the product scale for decryption.
     Batched queries retain the rescale before gathering the scores.
10. **Result.** One ciphertext. The client decrypts it, keeps the first 10 values and takes the largest.

**Batched queries (100 or 1,000 images)**

![Batched queries: two images share a ciphertext, and one ciphertext holds every image's scores](prismanet5_batched.png)

* **Input.** As for Single, the client encrypts one ciphertext per image, and sends them as one query of at most
  1,024 images.
* **Pairs.** For a query of n images, the worker joins image p and image n/2 + p as one complex ciphertext a + i b
  four times. The first three are for the stem's convolution, layer 1's convolution and SlotsToCoeffs with layer 2's
  convolution, ModRaise and CoeffsToSlots. These steps run on half as many ciphertexts. A conjugation splits the
  pair again before the stem's activation, before layer 1's activation and at the end of CoeffsToSlots. The first
  two convolutions' weights are halved, and their biases move into the activations' polynomials.
* **Two maps in one ciphertext.** Layer 2's convolution writes image a's map on the first 2^14 coefficients and
  image b's on the other 2^14, which the zeroed pixels leave empty. CoeffsToSlots then returns image a from the
  real parts and image b from the imaginary parts. EvalMod, the remaining activation, the last convolution and the
  power calculation run on each image separately.
* **Paired classifier.** The power spectra x and y are real, so the worker joins them as x + i y for the fourth
  time. For a classifier with real weights W and bias b, it computes (W / 2)(x + i y) + (1 + i)b / 2. Splitting
  this ciphertext returns twice its real and imaginary parts, giving the two score vectors Wx + b and Wy + b.
  The worker restores the input order before gathering. Small uses 50 classifier projections and Medium
  uses 500.
* **Gather.** After the head, image b's ten scores repeat with period 16 over its ciphertext's slots, so its
  plaintext is a polynomial in X^1024. One matrix multiply over the batch multiplies it by X^b, an exact plaintext
  at scale 1 that takes no level, and adds the products into one ciphertext. With 16,384 slots and period 16 there
  are 1,024 positions per class, which caps a query at 1,024 images.
* **Client.** Multiplying a plaintext by X^b multiplies its value in slot j by w_j^b, where w_j is the root of
  unity at which slot j evaluates the plaintext. So for each class, the 1,024 decrypted values are v = M s, where s
  holds the n images' scores and M is the 1,024 x n matrix with entries w_j^b. M's columns are orthogonal, each with
  squared norm 1,024, so the client recovers the scores as s = M^H v / 1,024, with M^H the conjugate transpose of M.
  The client orders the values by frequency, runs a normalized FFT per class and removes the phase of each
  coefficient. This computes the same scores without materializing the full matrix.

---

## Execution environment

The harness ran in remote-backend mode against the deployed PrismaNet5 workers on one NVIDIA RTX PRO 6000
Blackwell Workstation Edition (96 GB, 600 W power limit). The client ran on the worker host and connected over
loopback. Network timings therefore describe a same-host connection.

The client uses [the shared submission code](../lattica_submission.py) with `lattica-query==2.27.0`
and `lattica-fhe-core==0.40.0`.

---

## Performance characteristics

We ran each size three times with the same seed-42 test subset and a fresh evaluation key per size.
The [benchmark reporting rules](../../measurements/README.md) use the arithmetic mean of all three runs.
The median is included for comparison. Each time covers a complete batch unless marked per image.

| Size | Images | Mean server time | Median server time | Mean per image | Mean Stage 7 | Correct per run |
|---|---:|---:|---:|---:|---:|---|
| Single | 1 | **2.68 ms** | 2.68 ms | 2.6767 ms | 1,135.57 ms | 1, 1, 1 |
| Small | 100 | **93.17 ms** | 93.15 ms | 0.9317 ms | 1,522.37 ms | 94, 94, 94 |
| Medium | 1,000 | **978.37 ms** | 978.40 ms | 0.9784 ms | 4,619.47 ms | 912, 913, 913 |

**Server time** is the worker's `Server Reported` → `Encrypted computation` field. It covers the homomorphic
pipeline and excludes client work, request handling and transfers. **Stage 7** is the harness's wall time for
`server_encrypted_compute`, including process startup, file I/O, the round trip and server execution.

**Correct per run** counts encrypted predictions that matched the test labels. The clear model got 1 of 1,
94 of 100 and 914 of 1,000 on these subsets. The encrypted Medium runs scored 91.2%, 91.3% and 91.3%.

| Data transferred | [Single](../../measurements/cifar10/single/) | [Small](../../measurements/cifar10/small/) | [Medium](../../measurements/cifar10/medium/) |
|---|---:|---:|---:|
| Public and evaluation keys | 444.5 MiB | 477.5 MiB | 477.5 MiB |
| Encrypted query | 1.3 MiB | 125.0 MiB | 1.2 GiB |
| Encrypted result | 512.1 KiB | 512.1 KiB | 512.1 KiB |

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
| 9 | `client_postprocess` | Reads each image's class scores from the decrypted result and writes each image's highest-scoring class to the harness's predictions file. |

The secret key never leaves the client: the worker gets the evaluation key, the encrypted query and nothing
else.

The harness starts a separate Python process for each client stage.

---

## Running the submission

Run the commands below from the repository root. Replace the example URL with the supplied worker address.
The harness installs the [client dependencies](requirements.txt) automatically.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
export LATTICA_BE_URL="https://your-worker.example"
python3 harness/run_submission.py 0 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 1 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 2 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
```

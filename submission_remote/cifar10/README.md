# Lattica CIFAR-10 Submission

This is Lattica's submission to the CIFAR-10 workload of the FHE benchmarking suite's ML inference benchmark. It
runs PrismaNet5, a CIFAR-10 network that Lattica trained for this benchmark, under RNS-CKKS on a remote Lattica
worker with a GPU. The client is this folder's code and the shared `../lattica_submission.py`, with the
[`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the cryptographic parameters, the circuit, the execution
environment, the measured performance with a comparison to the suite's reference, the stages, and how to run the
submission.

The diagrams, per-step timings and archived harness measurements describe the original deployment. The updated
checkpoint requires a matching worker build and fresh evaluation keys. See [Performance characteristics](#performance-characteristics)
for the results measured on the updated stack.

![PrismaNet5 on one image: the network, the time each encrypted step takes, and the modulus it spends](prismanet5_single.png)

---

## Workload configuration

* **Sizes:** SINGLE (`0`, 1 image), SMALL (`1`, 100 images) and MEDIUM (`2`, 1,000 images). Each size's batch is
  sent as one query.
* **Result:** one ciphertext per query. The prediction for an image is the class with the highest of its ten scores.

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
  channels. The original classifier combined five autocorrelation lags per channel (0, 1, 7, 8 and 9).
  The updated classifier adds a linear correction on all 16,384 normalized spectral features. We fitted the
  difference between the one-hot labels and the original softmax predictions by ridge regression. Each training
  image and its mirror stayed together in a 40,000/10,000 training split. The selected penalty was half the mean
  diagonal of the centered feature Gram matrix, with a gain of eight. We refitted on all 50,000 training images
  and their mirrors and folded the correction into the existing weights and bias. The encrypted head still uses
  one linear map.

**Accuracy in the clear.** The updated checkpoint classifies 9,097 of 10,000 test images correctly (90.97%),
up from 9,023 (90.23%). Run `python3 harness/cifar10/cifar10.py` to evaluate it.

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

The figure at the top shows these steps for one image, with their times and the modulus each one spends.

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

3. **Stem convolution (0.16 ms).** The plus-shaped convolution to 16 channels at 32x32, with batch norm folded in.
   Each copy is one of the kernel's taps, so it is a 1x1 convolution over the copies, with 16 diagonals.
4. **Stem activation (0.10 ms).** A degree-4 polynomial per channel, in two levels.
5. **Layer 1 convolution (0.14 ms).** 3x3, stride 2, to 64 channels at 16x16, in 16 groups (each output reads one
   of the 16 inputs), with zero padding. It runs in the slot domain with 32 diagonals.
6. **Layer 1 activation (0.08 ms).** Degree 4 per channel.
7. **SlotsToCoeffs with layer 2's convolution (0.35 ms), two levels.** The first part in one level, then layer 2's
   convolution (3x3, stride 2, to 256 channels at 8x8) together with the second part in one more. The output is
   coefficient-encoded at the bootstrap's input scale. Past a row's end, the convolution reads the first pixel 2
   rows down in layer 1's 16x16 map. The first part's matrix also zeroes the 18 pixels per channel that the
   convolution would move past the end of a channel's 64 coefficients. With them at zero, the output's first 2^14
   coefficients hold the map and the other 2^14 hold nothing.
8. **Bootstrap (1.88 ms),** on the real parts only:
   * ModRaise (0.06 ms).
   * CoeffsToSlots (0.74 ms): a 32-rotation sum, then 63- and 31-diagonal levels.
   * EvalMod (archived at 0.55 ms) approximates the sine. PrismaNet5 now uses a degree-12 cosine at half
     the previous frequency followed by four double-angle steps. This takes the same eight levels as the previous
     degree-24 cosine with three double-angle steps. The shorter fit changes the approximation error. It is an
     option on the fused bootstrap and leaves the standard bootstrap unchanged.
   * Layer 2's activation (0.09 ms): degree 4 on the sine's output.
   * SlotsToCoeffs with layer 3's convolution (0.44 ms): the first part in two levels, then layer 3's convolution as
     a third. The convolution is 3x3, stride 1, 256 channels, with batch norm and no activation. The second part is
     skipped, so slot 64 c + t holds Z_c(z_t): the head's polynomial Z_c (see [The model](#the-model)) at the root
     z_t = exp(2 pi i 5^t / 256) of Y^64 = i.
   * The bootstrap keeps two levels for the head.
9. **Head (0.26 ms).**
   * One conjugation and one product v conj(v) (0.07 ms together) give |Z_c(z_t)|^2 in every slot.
   * One linear map (0.19 ms) takes the 16,384 values to the 10 class scores, repeated with period 16. It combines
     the calibrated classifier and batch normalization. Single keeps the product scale for decryption.
     Batched queries retain the rescale before gathering the scores.
10. **Result.** One ciphertext. The client decrypts it, keeps the first 10 values and takes the largest.

Each step's archived time is its GPU time in the one-image query, the median of 16 queries. The steps add up to 2.97 ms.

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
  The worker restores the original image order before gathering. Small uses 50 classifier projections and Medium
  uses 500. The client and the clear model are unchanged.
* **Gather.** After the head, image b's ten scores repeat with period 16 over its ciphertext's slots, so its
  plaintext is a polynomial in X^1024. One matrix multiply over the batch multiplies it by X^b, an exact plaintext
  at scale 1 that takes no level, and adds the products into one ciphertext. With 16,384 slots and period 16 there
  are 1,024 positions per class, which caps a query at 1,024 images.
* **Client.** Multiplying a plaintext by X^b multiplies its value in slot j by w_j^b, where w_j is the root of
  unity at which slot j evaluates the plaintext. So for each class, the 1,024 decrypted values are v = M s, where s
  holds the n images' scores and M is the 1,024 x n matrix with entries w_j^b. M's columns are orthogonal, each with
  squared norm 1,024, so the client recovers the scores as s = M^H v / 1,024, with M^H the conjugate transpose of M.
  The client now orders the values by frequency, runs a normalized FFT per class and removes the phase of each
  coefficient. This computes the same scores without materializing the full matrix.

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

### Updated worker replay

The table shows median encrypted computation time per query from the compiled worker's synchronized GPU timer.
Both builds used the same RTX PRO 6000 Blackwell Workstation Edition (96 GB, 450 W), EPYC 7642 host and batch
recording fix. We excluded the first replay per size, leaving seven, three and two timed queries respectively.
These measurements exclude network and client work.

| Query | Original | Updated | Time saved | Updated clear | Updated encrypted, including warm-up |
|---|---:|---:|---:|---:|---|
| Single | 3.003 ms | 2.883 ms | 4.0% | 1/1 | 1/1 on all eight runs |
| Small | 134.884 ms | 115.463 ms | 14.4% | 94/100 | 94/100 on all four runs |
| Medium | 1,513.269 ms | 1,389.013 ms | 8.2% | 914/1,000 | 914, 912 and 913 of 1,000 |

The worker processes groups of five batch entries and uses direct rotations for selected diagonal transforms.
The Single evaluation key grew from 401.5 to 444.5 MiB. The client packs shifted pixels directly into their final
slots and decodes batched scores with FFTs. Both client changes are outside the GPU timer.

### Archived harness results

These are the averages of the three runs per size in `measurements/cifar10` for the original checkpoint and
worker. The host differs from the replay machine. The archived Medium time is lower than the new replay time.
A fresh end-to-end run is needed to compare deployments.

| | Single | Small | Medium |
|---|---:|---:|---:|
| Correct, encrypted | 1 of 1 | 95 of 100 | 906 of 1,000 |
| Correct, PrismaNet5 in the clear | 1 of 1 | 95 of 100 | 905 of 1,000 |
| **GPU compute time** | **2.99 ms** | **129.5 ms** | **1.325 s** |
| Compute time per image | 2.99 ms | 1.30 ms | 1.33 ms |
| Server total | 5.3 ms | 139.7 ms | 1.417 s |
| Encrypted query | 1.3 MB | 125.0 MB | 1.2 GB |
| Encrypted result | 512.1 KB | 512.1 KB | 512.1 KB |
| Evaluation key | 401.5 MB | 401.5 MB | 401.5 MB |
| GPU memory of the worker process | 2.9 GiB | 5.8 GiB | 29.1 GiB |

* **Server total:** the sum of two `Server Reported` times in the results files: the compute (`Encrypted computation`)
  and the backend's handling of the request around it (`Backend overhead`: checking the token, loading the query
  onto the GPU and serializing the result). It leaves out the network: the query's way to the worker and back
  (`Upload time`) takes about 0.2 s for one image, 2 s for 100 images and 25 s for 1,000.
* **GPU memory:** each worker process's, from `nvidia-smi` after the runs, its CUDA context included.

---

## Comparative reference (archived harness runs)

Relative to the reference implementation provided with the benchmark suite, ResNet-20 with FHEON's diagonal
primitives on OpenFHE, a CPU run: the averages of the three runs of each size in the suite's
[`measurements/cifar10`](https://github.com/fhe-benchmarking/ml-inference/tree/main/measurements/cifar10). The
reference has runs of Single and Small only. Lattica runs its own network, PrismaNet5 (see
[The model](#the-model)), not ResNet-20.

| | **Lattica, Single** | **Reference, Single** | **Lattica, Small** | **Reference, Small** |
| --- | --- | --- | --- | --- |
| **Encrypted computation** | 2.99 ms GPU compute time, 5.3 ms server total | 141.4 s | 129.5 ms GPU compute time, 139.7 ms server total | 14,356 s |
| **Public & evaluation keys** | 401.5 M | 26.8 G | 401.5 M | 26.8 G |
| **Encrypted input** | 1.3 M | 22.0 M | 125.0 M | 2.1 G |
| **Encrypted result** | 512.1 K | 4.0 M | 512.1 K | 400.3 M |

* The encrypted computation is about **47,000x faster** on Single and **111,000x** on Small in GPU compute time,
  and about **27,000x** and **103,000x** in the server total.
* The keys are **68x** smaller, the encrypted input about **17x**, and the encrypted result **8x** on Single and
  **800x** on Small.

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
python3 harness/run_submission.py 0 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 1 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
python3 harness/run_submission.py 2 --dataset cifar10 --model PrismaNet5 --remote --num_runs 3
```

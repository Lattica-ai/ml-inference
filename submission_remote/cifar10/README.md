# Lattica CIFAR-10 Submission

This is Lattica's submission to the CIFAR-10 workload of the FHE benchmarking suite's ML inference benchmark. It
runs a CIFAR-10 network that Lattica trained for this benchmark under RNS-CKKS on a remote Lattica worker with a
GPU. The client is this folder's code with the [`lattica-query`](https://pypi.org/project/lattica-query/) package.

This document describes the workload structure, the model, the cryptographic parameters, the circuit, the measured
performance, and how to run the submission.

---

## Workload configuration

This submission covers three instance sizes, each as one query:

* **Single (size 0):** one image, on the one-image model.
* **Small (size 1):** 100 images in one query, on the batched model for 100 images.
* **Medium (size 2):** 1,000 images in one query, on the batched model for 1,000 images.
* **Query:** an image is one ciphertext of 2**14 slots. A batched query is the encryption of the (images, 16384)
  tensor of its images' slot vectors, one ciphertext per image.
* **Result:** one ciphertext per query, from which the client reads each image's ten class scores. The prediction
  is the class with the highest score.

---

## The model

The model is a convolutional network built to take one bootstrap per image. It is not the harness's ResNet20.

| Layer | Operation | Output |
|-------|-----------|--------|
| Stem | 3x3 convolution, batch norm, activation | 16 channels, 32x32 |
| Layer 1 | 3x3 convolution with stride 2 in 8 groups, batch norm, activation | 64 channels, 16x16 |
| Layer 2 | 3x3 convolution with stride 2, batch norm, activation | 256 channels, 8x8 |
| Layer 3 | 3x3 convolution, batch norm | 256 channels, 8x8 |
| Head | squared spectrum of each channel, then a fully connected layer | 10 class scores |

* **Activations.** Each activation is a polynomial of degree 4 with its own coefficients per channel.
* **Grouped convolution.** In layer 1, each output channel reads 2 of the stem's 16 channels.
* **Row ends.** Layers 2 and 3 read, past the end of a row of the 8x8 map, the first pixel of the next row, and
  zeros above and below the map. The network is trained with these convolutions.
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

**Accuracy in the clear.** 90.60% on the 10,000 test images. On the benchmark's subsets: the Single image right,
94 of 100 on Small and 909 of 1,000 on Medium.

---

## Cryptographic parameters and security

All three models use the same parameters:

* **Ring dimension:** 2**15 = 32768
* **Slots per ciphertext:** 2**14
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
dimension 2**14 with the same secret. The same attack, counting the ring's rotations, puts them at 131.1 bits.

---

## The circuit

**Client, before the query**

1. **Pack.** The 3x32x32 image becomes nine copies: copy 3c + d is color c shifted by d - 1 pixels along x, with
   zeros shifted in. They fill the first 9 of the 16 channels of a 32x32 map, laid out over the 2**14 slots.
2. **Normalize and encrypt.** On the image's slots, the client block multiplies by 1 / (255 std) and adds
   -mean / std. The shifted-in pixels and the seven empty channels stay zero, so the zero padding holds after
   normalization. The client encrypts at scale 2**26. The fresh ciphertext has a 244.3-bit modulus: the base q0
   (57 bits), six 26-bit primes and one 31-bit prime.

**On the worker, one image**

3. **Stem convolution (0.37 ms).** A 3x3 convolution to 16 channels at 32x32, with batch norm folded in. Because of
   the shifted copies it is a 3x1 kernel that reads along y only.
4. **Stem activation (0.12 ms).** A degree-4 polynomial per channel, in two levels.
5. **Layer 1 convolution (0.31 ms).** 3x3, stride 2, to 64 channels at 16x16, in 8 groups (each output reads 2 of
   the 16 inputs), with zero padding. It runs in the slot domain with 80 diagonals.
6. **Layer 1 activation (0.10 ms).** Degree 4 per channel.
7. **Fused SlotsToCoeffs (0.39 ms), two levels.** S1 in one level, then layer 2's convolution (3x3, stride 2, to
   256 channels at 8x8) as one more. The output is coefficient-encoded at the bootstrap's input scale. Past a row's
   end, the convolution reads the first pixel 2 rows down in layer 1's 16x16 map.
8. **Bootstrap (2.14 ms),** on the real parts only:
   * ModRaise (0.06 ms).
   * CoeffsToSlots (0.82 ms): a 32-rotation sum, then 63- and 31-diagonal levels.
   * EvalMod (0.64 ms): the sine.
   * Layer 2's activation (0.11 ms): degree 4 on the sine's output.
   * SlotsToCoeffs with S1 only, in two levels, then layer 3's convolution as a third (0.50 ms). The convolution is
     3x3, stride 1, 256 channels, with batch norm and no activation. The last transform stage (S2) is skipped, so
     slot 64 c + t holds Z_c(z_t): the head's polynomial Z_c (see [The model](#the-model)) at the root
     z_t = exp(2 pi i 5^t / 256) of Y^64 = i.
   * The bootstrap keeps two levels for the head.
9. **Head (0.33 ms).**
   * One conjugation (0.04 ms) and one product v conj(v) (0.04 ms) give |Z_c(z_t)|^2 in every slot.
   * One linear map (0.25 ms) takes the 16,384 values to the 10 class scores, repeated with period 16. The head's
     five combinations per channel and its batch norm are folded into this matrix.
10. **Result.** One ciphertext. The client decrypts it, keeps the first 10 values and takes the largest.

The step times are from a profile of the one-image model. They add up to 3.76 ms, a little above the 3.6 - 3.7 ms
compute time in [Performance characteristics](#performance-characteristics).

**Batched queries (100 or 1,000 images)**

* **Input.** The client encrypts one ciphertext per image and sends them as one query, of at most 1,024 images.
* **Pairs.** For a query of n images, the worker joins image p and image n/2 + p as one complex ciphertext a + i b
  for the stem's convolution, and one conjugation splits them before the stem's activation. They are joined again
  for layer 1's convolution and split again before layer 1's activation, so both convolutions run on half as many
  ciphertexts. The convolutions' weights are halved, and their biases move into the activations' polynomials.
* **Batch axes.** From layer 1's activation on, every operation takes the batch as axes and works on a few images
  at a time, which bounds its GPU memory.
* **Gather.** After the head, image b's ten scores repeat with period 16 over its ciphertext's slots, so its
  plaintext is a polynomial in X^1024. The worker multiplies it by X^b, an exact plaintext at scale 1 that takes no
  level, and adds the products into one ciphertext. With 16,384 slots and period 16 there are 1,024 positions per
  class, which caps a query at 1,024 images.
* **Client.** For each class, the 1,024 decrypted values are a 1,024 x n matrix times the images' scores. The matrix
  is 32 times one with orthonormal columns, so its conjugate transpose, divided by 1,024, recovers the scores.

---

## Performance characteristics

These numbers are from three harness runs of each size, in `measurements/cifar10`.

**How they were measured.** The worker ran on the same machine as the client's stages, which talked to it
directly: the numbers include no network and no backend around the worker. The machine has one NVIDIA RTX PRO 6000
(96 GB) and two AMD EPYC 7642 processors. In these files, `Server Reported` holds the compute time as
`Encrypted computation` and the worker's whole time for the query as `Worker query handling`. The measurements of
the deployed models through `lattica-query`, which add the network, are still to be taken.

| | Single | Small | Medium |
|---|---:|---:|---:|
| Images in the query | 1 | 100 | 1,000 |
| Correct predictions | 1 of 1 | 94 of 100 | 909 of 1,000 |
| Harness model (ResNet20) | | 94 of 100 | 930 of 1,000 |
| **Compute time** (the homomorphic pipeline on the GPU) | **3.6 - 3.7 ms** | **192 - 193 ms** | **2.12 s** |
| Worker time for the query (the compute time, and converting and moving the ciphertexts) | 10 - 27 ms | 0.34 - 0.37 s | 3.4 - 3.7 s |
| Harness encrypted computation stage | 0.08 - 0.09 s | 0.40 - 0.43 s | 3.5 - 3.7 s |
| Key generation | 5.5 s | 5.8 s | 8.6 s |
| Input encryption stage | 3.3 - 3.6 s | 4.2 - 4.4 s | 16.5 - 16.8 s |
| Result decryption stage | 3.1 - 3.3 s | 3.3 - 3.6 s | 5.7 - 6.1 s |
| Evaluation key | 415.5 MB | 415.5 MB | 415.5 MB |
| Cryptographic context | 277.6 KB | 25.0 MB | 250.0 MB |
| Encrypted query | 1.3 MB | 125.0 MB | 1.2 GB |
| Encrypted result | 512.1 KB | 512.1 KB | 512.1 KB |
| Peak GPU memory | 3.8 GiB | 7.5 GiB | 34.9 GiB |

* The compute time per image is 3.7 ms for one image, 1.9 ms in the 100-image query and 2.1 ms in the 1,000-image
  query.
* The input encryption and result decryption stages each include about 3 s of starting the stage's script and
  loading the client.
* A batched model's cryptographic context holds the normalization constants of every image of the query, which is
  why it grows with the query.

---

## Stages

| Stage | Script | What it does |
|------:|--------|--------------|
| 2.1 | `server_get_params` | Takes an access token for the size's model and fetches the model's cryptographic context from the backend. |
| 2.2 | `client_key_generation` | Rebuilds the context's lookup tables and generates the key locally. |
| 2.3 | `server_upload_ek` | Uploads the evaluation key, which the worker preprocesses. |
| 3 | none | Nothing to run: the model is already deployed on the worker. |
| 5 | `client_preprocess_input` | Scales the images' pixels to 0-255 and lays each image out as the model's slot vector. |
| 6 | `client_encode_encrypt_input` | Normalizes and encrypts the images as one query of 1, 100 or 1,000 images. |
| 7 | `server_encrypted_compute` | Sends the query to the worker, which computes the encrypted class scores. Saves the worker's timing. |
| 8 | `client_decrypt_decode` | Decrypts the result, reads each image's class scores from it and writes each image's highest class to the harness's predictions file. |
| 9 | none | Nothing to run. |

Single, Small and Medium run three public models, for 1, 100 and 1,000 images per query. The secret key never
leaves the client: the worker gets the evaluation key, the encrypted query and nothing else. The worker returns one
ciphertext per query, and the class scores are the only values the client decrypts.

---

## Running the submission

Install the harness's dependencies as the top-level README describes, then run an instance size from the repository
root. The harness installs this folder's `requirements.txt` (`lattica-query`) itself.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
python3 harness/run_submission.py 1 --dataset cifar10 --model w3wqg --remote --num_runs 3
```

The submission needs no account: the models are public, and stage 2.1 takes a demo token for the size's model.

Notes on what the harness reports:

* **Server Reported.** `Encrypted computation` is the worker's own time for the homomorphic pipeline on the GPU,
  `Backend overhead` the backend's own time around it, and `Upload time` the query's way to the worker and the
  result's way back. The harness's `Encrypted computation` stage is the query's whole round trip: its upload, the
  backend and the result's download included.
* **Encrypted model preprocessing** reads zero: the model is compiled on Lattica's backend and stays on the
  server.
* **Key Generation** is local. The evaluation key's upload and the worker's preprocessing of it are the
  harness's `Communication: Upload evaluation key` step.
* **Public and evaluation keys** is the evaluation key, the part of the key the worker gets.

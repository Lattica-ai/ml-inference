# Lattica CIFAR-10 Submission: W3wrS

This is Lattica's submission to the CIFAR-10 workload of the FHE benchmarking suite's ML inference benchmark. It
runs Lattica's CIFAR-10 model W3wrS under RNS-CKKS on a remote Lattica worker with a GPU. The client is this folder's
code with the [`lattica-query`](https://pypi.org/project/lattica-query/) package.

---

## Workload configuration

This submission covers two instance sizes:

* **Single (size 0):** one image per query, the one-image model.
* **Small (size 1):** the 100 images in one query, the batched model. The query is one ciphertext of the
  (100, 16384) tensor of the images' slot vectors.
* **Result:** each image's ten class scores. The prediction is the class with the highest score. A batched query's
  result is one ciphertext with image i's scores at slots 16 i to 16 i + 9.

---

## The model

W3wrS is a CKKS-friendly network trained for this benchmark on the 50,000 CIFAR-10 training images (the test set is
used only for evaluation):

* a stem conv and three stages of convs, with a second read of stage 1's map in stage 3;
* each activation is a degree-4 polynomial, distilled from two ReLU teachers of the same shape;
* past a row's end, stages 2 and 3's 8x8 convs read the first pixel of the next row, and above or below the map
  they read zeros; the network is trained with these convs;
* average pooling and a fully connected layer.

In the clear it gets 90.09% on the test set, the Single image right and 92/100 on Small.

---

## The circuit

The client packs an image as one vector of 2**14 slots: nine copies of the image, each shifted by -1, 0 or +1 pixel
along x, as the channels of a 32x32 map. Its client block normalizes the raw 0-255 pixels at encryption.

* **Stem and stage 1 before any bootstrap.** The fresh ciphertext holds enough levels for the stem's conv and
  activation and stage 1's stride-2 conv and activation, all in the slot domain.
* **Two bootstraps.** A SlotsToCoeffs carries stage 2's conv and stage 3's second read as its tails, and each of the
  two bootstraps evaluates the next activation right after EvalMod (NeuJeans-style fused bootstraps). Bootstrap 2's
  SlotsToCoeffs carries stage 3's conv. Stages 2 and 3's 8x8 maps hold one channel per 64-value slice and fill only
  the real parts of the slots, so both bootstraps keep only the real parts.
* **Head.** Average pooling and the fully connected layer as one linear map.

The batched model runs the same circuit once per query. The worker joins image p and image 50 + p as one complex
ciphertext a + i b for the stem and stage 1 (the convs have real weights, so they act on a and b separately) and
splits them before each activation. From the SlotsToCoeffs on, every op takes the batch as leading axes, and the
convs, the SlotsToCoeffs and the bootstraps run four images at a time inside the op, which bounds their GPU memory.
The head's output, 16 slots per image, is gathered into one ciphertext: each image's 16 slots are repeated over
2,048 slots, a 0/1 mask keeps image i's ten scores at slots 16 i to 16 i + 9, and a sum over the images adds the
copies, at the cost of one level.

---

## Cryptographic parameters

* **Ring dimension:** 2**15
* **Slots per ciphertext:** 2**14
* **Secret key:** sparse ternary, Hamming weight 1024
* **Moduli:** the whole prime table, ciphertext and special primes together, is 13 primes, 776.1 bits in all,
  five of them special primes. No key or ciphertext has a larger modulus. The model's keys have these moduli:

| Key | log2 of its modulus |
|-----|--------------------:|
| Square, rotation, ring-switch and sparse-to-dense keys | at most 776.1 |
| Level-conserving CoeffsToSlots key | 593.1 |
| Dense-to-sparse key (under the bootstrap's sparse secret) | 31.0 |
| Fresh ciphertext | 254.1 |

The bound is 836 bits at 2**15 with Hamming weight 1024: below the 128-bit crossing (about 838 bits) of the cheapest
attack, the dual hybrid with a Meet-LWE guess that also tries the ring's rotations of the secret, in the MATZOV cost
model. The whole prime table, 776.1 bits, is 60 bits under it.

The dense-to-sparse key is an RLWE sample at q0 alone (31 bits) under the bootstrap's sparse secret, of Hamming weight
30. That secret has nonzero coefficients only at even powers of X, so the key splits into two RLWE samples of dimension
2**14 with the same secret. The same attack, counting the ring's rotations, puts them at 131.1 bits.

---

## Stages

| Stage | Script | What it does |
|------:|--------|--------------|
| 2.1 | `server_get_params` | Takes an access token for the size's model and fetches the model's cryptographic context from the backend. |
| 2.2 | `client_key_generation` | Rebuilds the context's lookup tables and generates the key locally. |
| 2.3 | `server_upload_ek` | Uploads the evaluation key, which the worker preprocesses. |
| 3 | none | Nothing to run: the model is already deployed on the worker. |
| 5 | `client_preprocess_input` | Scales the images' pixels to 0-255 and lays each image out as the model's slot vector. |
| 6 | `client_encode_encrypt_input` | Normalizes and encrypts the images as queries of 1 or 100 images. |
| 7 | `server_encrypted_compute` | Sends the queries to the worker, which computes their encrypted class scores. Saves the worker's timing. |
| 8 | `client_decrypt_decode` | Decrypts the class scores and writes each image's highest class to the harness's predictions file. |
| 9 | none | Nothing to run. |

Single and Small run two public models, one image per query and 100 images per query. The secret key never leaves
the client: the worker gets the evaluation key, the encrypted queries and nothing else. The worker returns one
ciphertext per query, and the class scores are the only values the client decrypts.

---

## Running the submission

Install the harness's dependencies as the top-level README describes, then run an instance size from the repository
root. The harness installs this folder's `requirements.txt` (`lattica-query`) itself.

```console
python3 -m venv bmenv
source bmenv/bin/activate
pip install -r requirements.txt
python3 harness/run_submission.py 1 --dataset cifar10 --model w3wrs --remote --num_runs 3
```

The submission needs no account: the models are public, and stage 2.1 takes a demo token for the size's model.

Notes on what the harness reports:

* **Server Reported.** `Encrypted computation` is the worker's own time for the homomorphic pipeline on the GPU,
  `Backend overhead` the backend's own time around it, and `Upload time` the queries' way to the worker and the
  results' way back, each summed over the instance's queries. The harness's `Encrypted computation` stage is the
  queries' whole round trip: their upload, the backend and the results' download included.
* **Encrypted model preprocessing** reads zero: the model is compiled on Lattica's backend and stays on the
  server.
* **Key Generation** is local. The evaluation key's upload and the worker's preprocessing of it are the
  harness's `Communication: Upload evaluation key` step.
* **Public and evaluation keys** is the evaluation key, the part of the key the worker gets.

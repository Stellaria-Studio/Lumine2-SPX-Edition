# MP3.5b2 replay on Windows ROCm

[English](BENCHMARKS.md) · [简体中文](BENCHMARKS.zh-CN.md)

## 14 December 2026 · Standalone port

On a Radeon RX 7800M, **median warm latency was 1511.4 ms** for the
incremental build (requests 4–6). The first request took 3353.6 ms, excluding
16.23 s of worker startup. Six requests over three saved images are too few
to establish a speedup over the previous day's 1536 ms.

The default run used joint prefill with auditing off. Each pass replayed
the same three images in order. All six responses matched the reference
token IDs and included the action end token. **Only 2 of 6 proposed actions
met the scene rules.** The test sent no input to a game, so it cannot tell us
whether an action would complete the task.

| Scene | Pass 1 (ms) | Pass 2 (ms) | Proposal in both passes | Rule met |
|---|---:|---:|---|---|
| Cursor far from target | 3353.6 | 1526.5 | Move toward target | Yes |
| Cursor over target | 1431.9 | 1492.1 | No click | No |
| Map already open | 1516.8 | 1511.4 | Move cursor when idle was expected | No |

The converter reproduced the reference SHA-256 digests for both output
files. The worker, CPU runtime and mtmd were built from pinned llama.cpp
b13056. The HIP build recompiled four translation units, including the
B2 dispatcher, and reused 149 cached objects at link time. We checked the
source files, ggml headers and compiler commands after normalizing source paths.
**A full HIP build without cached objects remains unverified.**

## How to read the timings

Follow the [build guide](BUILD.md) and [replay instructions](README.md)
with your own images. The original screenshots are not distributed.

- We started a fresh worker for each configuration. OpenCV 4.10.0 resized
  1920×1080 images to 1280×720 using linear interpolation and encoded
  them as JPEGs with default settings. mtmd aligned each image to 1280×704,
  yielding 880 image tokens.
- In offline timing runs, request 1 computed the 983-token text prefix.
  Requests 2–6 reused only that prefix. The worker encoded every image anew
  with no action history. Joint prefill processed 880 image rows and 7 text
  rows in one batch.
- `wall_ms` runs from submission of the prepared JPEG and prompt over a
  local pipe to receipt of the full response. It includes vision encoding,
  language prefill and decoding. It excludes capture, JPEG preparation, file
  checks, startup and game input. Warm times use the median of requests 4–6.

## 13 December 2026 · Earlier local implementation

This comparison predates the standalone port. Windows performance counters
sampled the worker's dedicated GPU memory every 125 ms. The compact joint
worker took 15.58 s to start.

| Layout and prefill | Peak (GiB) | First request (ms) | Warm request (ms) | Warm image + suffix prefill (ms) |
|---|---:|---:|---:|---:|
| Padded, split | 7.228 | 3283 | 1646 | 967 |
| Compact, split | 5.397 | 3325 | 1668 | 991 |
| Compact, joint | 5.397 | 3443 | 1536 | 817 |

The last column excludes vision encoding. For split prefill, we added the
two stages per request before taking the median. With compact weights,
joint prefill cut warm latency by 7.90% and took longer on the first request.
All three configurations produced the same six token sequences. All parsed
and two met the scene rules.

## Numerical checks

The compact layout preserved all 418 compared tensor payloads byte for byte.
Two separate runs checked sampled projections against a CPU reference.

- On **13 December**, the compact joint worker kept vision weights on the GPU.
- On **14 December**, we ran `--stream-vision --audit` on three saved images with
  no game running. All three token sequences matched the reference. The
  worker recorded 288 transfers totaling 2,192,375,808 bytes.

In each run, the CPU recomputed 16 dot products per captured vector with
FP64 accumulation. All 12,672 points across 792 vectors met
`abs(gpu - cpu) <= 5e-5 + 5e-5 * sum(abs(x_i * w_i))`.
Maximum absolute error was 0.00012125 in both runs. These checks cover
sampled projections only. The scene rules above assess action choice.

## Separate low-memory run with concurrent rendering · 13 December

An experimental worker streamed 96 vision matrices per frame from pinned
host memory while a game rendered on the same GPU. Startup took 16.53 s,
including text prefix priming before request 1. The worker replayed the same
three images twice. Its dedicated GPU memory peaked at 4.788 GiB. The first
request took 3927 ms and the warm median was **3259 ms**.

All six token sequences matched the offline run. This experiment omitted
the CPU audit. Rendering load, transfer pacing and prefix priming changed
together, so the timing cannot isolate the cost of streaming.

## Test environment

- AMD Radeon RX 7800M (`gfx1101`), native Windows x64, ROCm SDK 10.2.0,
  modified llama.cpp b13056.
- `Lumine2-SPX-MP3.5b2.spx` SHA-256
  `c18c2237671dc759b1c2be836e9eb6895ef80eecef423721c53bbfb3623ad138`.
  In single-token decoding, 131 of 201 packed matrices used INT3.
  The rest used other SPX formats.
- Language blocks and vision ran on the GPU. Input embedding lookup used
  CPU-mapped weights. Context 4096, two sequences, batch and microbatch
  1024, Flash Attention enabled, greedy decoding up to 56 tokens, MTP disabled.
- `SPX_B2=1`, `ROCBLAS_USE_HIPBLASLT=1`, `GGML_CUDA_DISABLE_FUSION=1`
  and `GGML_CUDA_DISABLE_GRAPHS=1`.

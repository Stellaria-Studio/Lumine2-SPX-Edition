# MP3.5b2 offline replay on Windows ROCm

This standalone port adapts an earlier local implementation. The measurements
in the first sections come from that implementation on 2026-12-13.
The final section reports a separate run of this source port.

## Setup

- AMD Radeon RX 7800M (`gfx1101`), native Windows x64, ROCm SDK 10.2.0,
  modified llama.cpp b13056 and OpenCV 4.10.0.
- `Lumine2-SPX-MP3.5b2.spx` SHA-256
  `c18c2237671dc759b1c2be836e9eb6895ef80eecef423721c53bbfb3623ad138`.
  Of 201 packed matrices observed during single-token decoding, 131 used INT3.
  The remaining matrices used other SPX formats.
- Language blocks and vision ran on the GPU. Input embedding lookup used
  CPU-mapped weights. Context 4096, two sequences, batch and microbatch 1024,
  Flash Attention enabled, greedy decoding up to 56 tokens, MTP disabled.
- The worker used `SPX_B2=1`, `ROCBLAS_USE_HIPBLASLT=1`,
  `GGML_CUDA_DISABLE_FUSION=1` and `GGML_CUDA_DISABLE_GRAPHS=1`.

## Offline comparison

Run one fresh worker per configuration. Replay three fixed 1920×1080 screenshots
twice in the same order. Use OpenCV linear resizing and default JPEG encoding at
1280×720. mtmd aligned each image to 1280×704, producing 880 image tokens.
Request 1 computed a 983-token text prefix. Requests 2–6 reused only that prefix.
Every request encoded its image again with no action history.

Request time covers local pipe submission of the prepared JPEG and prompt through
receipt of the full response, including vision, language prefill and decoding.
It excludes capture, JPEG preparation, file checks, startup and game input.
The compact joint worker took 15.58 s to start. Warm values are medians over
requests 4–6. Windows performance counters sampled worker dedicated GPU memory
every 125 ms.

| Weight layout and prefill | Peak GiB | First request ms | Warm request ms | Warm image + suffix prefill ms |
|---|---:|---:|---:|---:|
| Padded, split | 7.228 | 3283 | 1646 | 967 |
| Compact, split | 5.397 | 3325 | 1668 | 991 |
| Compact, joint | 5.397 | 3443 | 1536 | 817 |

Joint prefill combined 880 image rows and 7 text rows in one batch. The last
column excludes vision encoding and sums both split stages per request before
taking the median. With compact weights, joint prefill reduced warm request
latency by 7.90%. The first request took longer.

## Correctness checks

- All three configurations generated identical token IDs for each of six
  requests. All outputs parsed. Only two matched the scene rules. It proposed
  movement toward the target, missed the click when already hovering and
  proposed cursor movement when the open map required no input. These are three judgments
  repeated twice. No actions were sent to the game or verified in gameplay.
  The original screenshots are unavailable in this distribution.
- The compact layout preserved all 418 compared tensor payloads byte for byte.
  In a separate compact joint run, a CPU reference recomputed 16 dot products
  for each of 792 captured vectors with FP64 accumulation. All 12,672 sampled
  values met `abs(gpu - cpu) <= 5e-5 + 5e-5 * sum(abs(x_i * w_i))`.
  Maximum absolute error was 0.00012125. This check covers sampled projections only.

## Separate low-memory experiment

An experimental worker streamed 96 vision matrices from pinned host memory per
frame while a game rendered on the same GPU. It primed the text prefix before
request 1 and replayed the same saved screenshots. Startup including priming
took 16.53 s. Dedicated worker memory peaked at 4.788 GiB. First and warm
request times were 3927 ms and 3259 ms. All six token sequences matched the
offline run. The CPU audit was not repeated. Concurrent rendering, transfer
pacing and prefix priming all changed, so this run cannot isolate the cost of
streaming.

## Source port check (2026-12-14)

The standalone converter recreated both files with the reference SHA-256
digests. The worker, CPU runtime and mtmd were built from the pinned b13056
source. The HIP plugin was linked incrementally. Four differing translation
units were recompiled, including the B2 dispatcher. The other 149 objects
came from a local cache after checking matching source, ggml headers and
compiler commands with the source roots normalized. A full cache-free HIP
build remains unverified.

On the same RX 7800M the new worker and plugin reproduced the reference
token IDs on all six saved-image requests. Startup took 16.23 s. With the
default joint path and no audit, request times in order were 3353.6, 1431.9,
1516.8, 1526.5, 1492.1 and 1511.4 ms. The last three had a median of
1511.4 ms. The small sample cannot establish a speedup.

A separate three-image run with `--stream-vision --audit` verified 288
transfers totaling 2,192,375,808 bytes and matched all three token sequences.
The CPU check passed all 12,672 sampled points across 792 vectors. This was
an offline replay with no game running.

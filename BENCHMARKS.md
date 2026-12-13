# Measurements · Build 0B01

These are engineering measurements and release checks with different workloads. No real-time or gameplay result is implied. The units are milliseconds per request and generated tokens per second.

## Packaged services

| Package | Input and interface | Output | Observed wall time |
|---|---|---|---|
| Windows x64 Server ZIP · RTX 5070 | Clean extraction, fresh JIT cache, 887 then 891 prompt tokens | 65 then 19 | Health after 25.58 s. First request 31,304.42 ms, second 512.02 ms |
| Windows x64 desktop ZIP · RTX 5070 | Built-in server in clean extraction, fresh JIT cache, 887 then 891 prompt tokens | 65 then 65 | Health after 24.19 s. First request 31,109.71 ms, second 882.72 ms |
| Windows staging · RTX 5070, b1 plus two draft replacements | Local HTTP, alternating 720p PNGs, 891 prompt tokens | 6 × 65 | First 6,001.67 ms. Median of the next five 1,044.33 ms |
| Windows, same server | Pinned TLS on loopback, 720p | 65-token cap | 4,748.34 ms server time on first request |
| macOS 27.2.1 arm64, M4 Pro 48 GB, b2 | Cleanly unpacked server, local HTTP, 720p, 916 prompt tokens | 2 × 20 | 24,104.46 and 20,995.27 ms |

Both Windows ZIPs were checked after extraction against their manifests, including the separately supplied GPU libraries. The tests reused verified weight and dependency caches. The model and dependency download time is excluded. Health time starts at process launch. Client request times include submission, parsing, initial kernel compilation when required and generation. The desktop ZIP test used its server API, without game input. The variation in response length means the second requests do not establish a relative performance ranking. The six-request staging run used an existing compilation cache. Reported server time excludes client transmission. Separate paired health and image submissions worked on Windows and Metal. These are loopback TLS checks, not measurements across a physical LAN. The Metal service generated repeated zeros in both checks. Never use that output to drive input. No visual or gameplay acceptance was performed.

## Linux SM89 public archive

The [Linux server](LINUX.md) ran on Ubuntu 22.04.5 with an RTX 4090 and driver 595.58.03. Both profiles used one managed worker at a time. Other users shared the device. The observations below used a short neutral prompt and alternating original PNG files. They used 916 prompt tokens, then 919 for the final changed instruction. Times include HTTP submission after service readiness. The first request includes lazy setup. These measurements do not include installation or weight loading.

| Mode | First 20 tokens | Next three requests at 20 tokens | Two 65-token requests |
|---|---:|---|---|
| MP3.5b2 | 3,594.75 ms | 498.97, 526.90, 494.21 ms | 1,119.36, 1,332.43 ms |
| Original weights, BasicX Hybrid | 1,039.66 ms | 381.06, 413.16, 394.74 ms | 602.62, 766.14 ms |

The b2 server also returned two 65-token responses over loopback mutual TLS. Both weight profiles produced repetitive zeros with the idle probe. Successful HTTP requests establish transport and execution only. Do not use these outputs to drive controls.

## Linux 4090 at low competing load

The [Linux archive](LINUX.md) uses the adaD67 execution profile for MP3.5b2. The download has SHA-256 `c02bb092f792d3dbc527112b1bbcc2e07d7523f3dc4b129a69f58e1485881ee2`. [Per-request measurements](linux-sm89-0b01.json) include the transient windows, matched replays, cold environment check and GPU traces. Another GPU process was present. Load was lower than in the shared-device retest.

The released b2 runtime was used to execute the frozen 720p replay. There are 130,165 synthetic history positions, 887 new positions and 20 generated positions. Each run starts a new process and drops one warmup. History priming and restoration are outside the timed region. Median phase times and aggregate Decode speed are reported separately.

| Run | Prefill P50 ms | Decode tok/s | Frame P50 / P95 ms |
|---|---:|---:|---:|
| Previous adaD67 | 317.32 | 106.35 | 539.40 / 592.96 |
| Source control, same lower-load window | 318.78 | 106.90 | 541.84 / 583.09 |
| Export 1 | 318.97 | 107.29 | 539.45 / 587.63 |
| Export 2 | 317.17 | 107.01 | 537.93 / 584.05 |
| Export 3 | 316.77 | 106.32 | 543.51 / 591.22 |
| Export 4 | 321.75 | 106.30 | 541.92 / 592.06 |
| Export 5 | 319.25 | 106.74 | 538.44 / 597.56 |
| Pooled 100 images, 2,000 generated tokens | 319.19 | 106.73 | 539.45 / 597.56 |
| Separate clean install | 322.05 | 106.73 | 537.62 / 592.57 |

The pooled median was within 0.05 ms of the historical run. Only export 2 met all four historical thresholds at once. The pooled P95 was 4.60 ms higher. The clean installation used CPython 3.12.12 instead of the prior 3.12.3. It used the hash-locked runtime from the package and verified local weights. We used a PyPI mirror to finish the dependency installation.

**Local service.** The clean b2 HTTP service returned 20 tokens per request with a 916-token prompt and a 720p image. The first request took 3,244.25 ms after readiness. The following 20 measured 438.12 / 448.89 ms P50 / P95. HTTP timings include loopback transport. These single observations have no synthetic history. A session with 65 generated tokens takes longer.

## Development replays

Two fixed 1280×720 images alternate. One warm-up precedes 20 measured requests. Each request restores a 130,165-token synthetic prefix before processing a frame. The 131,072-position ceiling is a logical capacity. Adaptive runs select a subset of history. The two full-history rows are separate references. The benchmark uses greedy generation with a stop token and a 20-token ceiling. Decode rate is the total emitted tokens divided by total decode time. It includes the first output head. End-to-end includes image preprocessing through device completion, excluding startup, prefix restoration, network and keyboard or mouse execution. Percentiles are per request. Sampled memory is in decimal GB and host-specific accounting differs. A dash indicates missing measurement.

| Device / run | Weights | History | Prefill P50 ms | Decode tok/s | Total tokens | Frame P50 / P95 ms | Sampled peak GB |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 5070 · winProofD71 | b1 + draft overlay | adaptive | 279.65 | 136.65 | 330 | 411.46 / 431.91 | 6.48 |
| RTX 4090 · adaD67 | b2 | adaptive | 317.32 | 106.35 | 400 | 539.40 / 592.96 | 7.85 |
| RTX 4090 · adaD70 | b2 | adaptive | 616.89 | 57.44 | 400 | 1,010.64 / 1,104.81 | 6.28 |
| RTX 4090 · 0B01 repeat | b2 | adaptive | 616.32 | 58.88 | 400 | 942.06 / 1,090.25 | — |
| RTX 4090 · stock59 | Official SASH | full | 254.41 | 143.32 | 320 | 607.66 / 702.64 | — |
| RTX 4090 · hybrid59 | Official Hybrid | full | 259.20 | 112.53 | 320 | 433.45 / 589.50 | — |
| M4 Pro · m4matrix83 | b2 | adaptive | 8,720.67 | 9.65 | 400 | 10,808.69 / 11,166.22 | 10.32 |
| M5 · m5matrix83 | b2 | adaptive | 21,184.12 | 8.27 | 400 | 23,502.05 / 27,092.00 | 10.32 |

Input SHA-256 values are `813a58fb9e39ea4dae9dee1f328817663f4c1d65ec0f54eeb3674b2425b38f39` and `e9b01e3c3ec26055cf89ab4a80aeef69cc68fc63f396a15941c7574cf31e0c27`. Frame medians cannot be reconstructed by summing stage medians. The output lengths and device pressure differ. The Ada repeat did not reproduce its best historical figure. The fastest offline plans use features outside the interactive contract. The release does not claim a universal speedup, 128K semantic recall or a task-quality win.

### Matched shared-GPU retest

For this retest we used the 130,165-position synthetic prefix, 887 new tokens, a maximum of 20 outputs and the same 20 timed images after one warmup. Prefill and Decode use different phase boundaries from end-to-end latency. Compare the two original-weight rows with each other. The b2 rows have a different output count and a different KV policy.

| Execution | Prefill P50 ms | Decode tok/s | Generated | Frame P50 / P95 ms |
|---|---:|---:|---:|---:|
| Original SASH | 275.94 | 125.77 | 320 | 587.31 / 777.03 |
| Original weights, BasicX Hybrid | 293.06 | 114.84 | 320 | 484.39 / 560.66 |
| Original adaD67 script, b2 | 398.13 | 88.10 | 400 | 642.59 / 734.15 |
| b2, compiled archive, newly built history | 402.74 | 82.39 | 400 | 712.06 / 760.97 |
| b2, compiled archive, restored history | 407.71 | 85.12 | 400 | 678.14 / 746.24 |

Hybrid reduced median end-to-end latency by 17.5% on this replay. Standalone Prefill and Decode were slower. For b2, the shared-device runs did not reproduce the historical 539.40 ms median. Independent HTTP observations use the same b2 execution profile with request-specific inputs. The HTTP service does not populate a synthetic history.

See [model quality](QUANTIZATION-QUALITY.md).

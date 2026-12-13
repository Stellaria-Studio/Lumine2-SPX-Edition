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

See [model quality](QUANTIZATION-QUALITY.md).

# Lumine 2 SPX Edition

> [Windows desktop backend testing](WINDOWS.md#windows-客户端后端联调--backend-test) · Developer mode requires the matching SDK and explicit trust. AMD inference remains unsupported by default.

> For backend development, use the [BasicX SDK Developer Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5). [Run the original MP3.5b1 or MP3.5b2 model with your registered backend](sdk/developer/MODEL.md) on Windows x64 or Linux x86-64. macOS includes graph and operator tools. The legacy service does not load developer modules.

**Powered by BasicX 1 UltraFast · SPX 3**

Hardware-aware mixed-precision inference, flexible deployment and extensible compute for [Lumine 2](https://github.com/LumineResearch/Lumine2).

[Download](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · [Models on Hugging Face](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [Integration SDK](sdk/README.md) · [Backend SDK](backend/README.md) · [Benchmarks](BENCHMARKS.md) · [简体中文](README.zh-CN.md)

## News

**2026-12-13 — [Build 0B01](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) is available.** This technical preview introduces two new SPX MP model variants, an optimized SM120 execution path, a Linux SM89 server with optional original-weight Hybrid inference, an experimental Apple Silicon server, model selection, paired LAN previews and a public backend registration ABI. The Windows release also includes calibrated draft tensor replacements and retains compatibility with the earlier MP3.5a model cache.

See [Downloads](#downloads), [Hardware support](#hardware-support) and the [release notes](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) for the actual scope of this build. SM86 remains unvalidated; the Metal preview is not suitable for real-time control.

## Overview

Lumine 2 SPX Edition is an independent adaptation of Lumine Research's vision-language game agent, developed by Stellaria Studio. Our goal is to make interactive multimodal intelligence more accessible on consumer hardware without treating lower weight precision as an end in itself.

The project brings together compact model representations, BasicX Hybrid execution, desktop interaction, standalone inference services and a developer ecosystem. The model weights, application, GPU runtime and SDK can evolve independently.

| Component | Purpose |
| --- | --- |
| Desktop Client | Local game-window capture, task submission, action and thinking display, and input control on supported Windows configurations. |
| BasicX Server | Standalone inference on Windows, Linux and experimental Apple Silicon, with a common HTTP observation interface. |
| Live & Inference SDKs | Native window-session integration and C/C++, Python and HTTP interfaces for applications that own their observations and actions. |
| Backend SDK | Public registration ABI and conformance tools for developing additional compute backends. |
| Community Transition Kit | Open operator implementations, model verification and migration tools, and an independent reference runner. |

The public adapter and SDK interfaces connect to the shared BasicX runtime; this repository does not contain the complete proprietary runtime implementation.

## Technology

### SPX Mixed Precision

SPX MP is BasicX's target-driven mixed-precision optimization technology. Its design considers model quality, activation distributions, numerical sensitivity, hardware capabilities, execution cost and resource budgets. Rather than applying one fixed codec to every layer, it explores different numerical representations and their physical execution options.

The number in **MP3.5** denotes an approximate average packed weight precision, not a single 3.5-bit arithmetic format. The model may contain several low-precision encodings and retained high-precision tensors. Storage precision, activation precision, accumulation precision and the actual compute implementation need not be the same.

The published 0B01 packs are activation-calibrated mixed-precision derivatives of the original checkpoint, not newly pretrained models or a claim of quantization-aware training. Full joint optimization of quality and execution remains an active area of BasicX development.

### Quantization awareness

**Numerical precision error is not the same as model capability loss.** A model can change its numerical predictions without an equivalent change in task accuracy. Conversely, low reconstruction error does not guarantee preserved visual understanding, reasoning or action quality.

Our evaluation distinguishes weight reconstruction, projection error, predictive distributions (NLL, perplexity and KL divergence), language and visual task capability, long-context retrieval and closed-loop interaction. Generated-token equality is not a general quality criterion for lossy quantization. Hardware efficiency and resource consumption are evaluated separately.

See [Quantization and quality](QUANTIZATION-QUALITY.md) for the current packs and the [MP3.5a quality review](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) for earlier isolated tensor experiments, matched weight/runtime comparisons, free generation, visual probes, simulated interaction and long-history recall.

### BasicX Hybrid execution

BasicX uses **Hybrid (Native-First)** execution to combine suitable SPX Native implementations with mature compute providers under a unified optimization and resource-management policy. Active SOF, SPX 3 and UES provide the architectural foundation for data reuse, physical execution and scheduling. The goal is end-to-end efficiency, not maximizing the percentage of self-developed kernels.

Original Lumine 2 weights can also benefit from BasicX: the released Linux server offers a separate official-weight option using the upstream SASH Provider within Hybrid execution. BasicX distinguishes Hybrid from Bypass (running the original implementation without BasicX optimization); no separate all-native execution mode is exposed.

## Models

| Model | Representation and intended use | Availability |
| --- | --- | --- |
| [SPX MP3.5a](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP-3.5a.zip) | First public mixed-precision configuration; compatibility with earlier clients and community kits. | Legacy archive retained |
| [SPX MP3.5b1](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b1.spx) | Blackwell FP4-oriented mixed precision; 3.4842 bpw for the base pack. | Windows SM120 reference |
| [SPX MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b2.spx) | More regular INT3 coverage alongside FP4, NF3 and retained BF16; 3.4842 bpw. | Linux SM89 and experimental Metal |
| [Official Lumine 2](https://huggingface.co/LumineResearch/Lumine2) | Original upstream weights, not a Stellaria quantization. | Optional Linux Hybrid profile |

The b1 and b2 base archives are approximately 4.23 GB each. Windows b1 additionally uses two calibrated draft replacements supplied by the matching runtime. Archive size and packed weight precision are not GPU memory requirements: KV cache, activations, temporary workspaces, framework allocations and runtime state also consume memory.

The .spx containers require a compatible reader or runtime. They are not directly loadable as Transformers or GGUF weights. For normal installation, prefer the built-in model manager and keep the model and runtime versions compatible. Refer to the [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) for model identities, hashes, storage details and evaluation.

## Downloads

### Applications and services

| Package | Download | Setup |
| --- | --- | --- |
| Windows x64 Desktop 0B01.3 | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/Lumine2-SPX-Edition-0B01.3-Windows-x64.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/Lumine2-SPX-Edition-0B01.3-Windows-x64.zip.sha256) | [Windows guide](WINDOWS.md) |
| Windows x64 Server | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Windows-x64.zip) | [Windows guide](WINDOWS.md) |
| Linux x86-64 Server | [TAR.GZ](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz) | [Linux guide](LINUX.md) |
| macOS arm64 Server (Experimental) | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-macOS-arm64.zip) | [Metal guide](METAL.md) |
| Integration SDK | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-SDK.zip) | [SDK documentation](sdk/README.md) |
| Backend SDK (legacy ABI 1) | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-Backend-SDK.zip) | [Backend documentation](backend/README.md) |

Verify desktop 0B01.3 with its own SHA-256 above. For other builds see the [original Windows, Mac and SDK SHA-256 list](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/SHA256SUMS.txt) or the [Linux SHA-256 file](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz.sha256) before extraction. Models are downloaded separately. The desktop and server packages require their matching runtime and model assets.

## Hardware support

| Hardware / OS | Build 0B01 status | Scope |
| --- | --- | --- |
| NVIDIA SM120 / SM120a · Windows x64 | Reference device: RTX 5070 12 GB | Local desktop and standalone server; b1 recommended |
| NVIDIA SM89 · Linux x86-64 | Technical preview, tested on RTX 4090 | b2 server and optional original-weight Hybrid |
| NVIDIA SM89 · Windows | Not released | No compatible Windows runtime in this build |
| NVIDIA SM86 | Unvalidated | No supported runtime release in this build |
| Apple Silicon · macOS | Experimental, tested on M4 Pro 48 GB | Independent observations; 8,192-position request budget, no rolling history |
| Apple M5 | Research measurements only | No independent release qualification |
| AMD ROCm and other backends | Developer access | Registration ABI and example; no qualified GPU inference backend |

A tested GPU is a reference configuration, not a guarantee for every device in the architecture family. Local Windows inference requires a CUDA 13.1-capable NVIDIA driver and roughly 16 GB of available disk space for provisioning. Linux requirements and admission budgets are listed in [LINUX.md](LINUX.md).

> [!WARNING]
> The Metal service is experimental and may fail or produce repetitive output. It is unsuitable for real-time control. Use it for independent-image integration testing only, never to drive keyboard or mouse input. The Mac build is not Apple-notarized; see [METAL.md](METAL.md) for installation and observed limitations.

## Quick start

### Local desktop

**0B01.3 model downloads**. Open 模型 to download MP3.5b2, MP3.5b1, the official weights or MP3.5a on any GPU. AMD devices get a b2 download recommendation. 仅下载 verifies the files without changing the selected model. 打开目录 opens the cache. AMD users can use a paired LAN server for inference. Local AMD inference is unavailable.

1. Extract the complete Windows desktop ZIP to a writable directory, retaining its Runtime and Assets structure.
2. Launch `Lumine 2 SPX Edition.exe`, choose Yes to open the model list, and select MP3.5b1 on the reference SM120 device. Select MP3.5a to reuse a verified legacy cache.
3. The first run downloads and verifies the model, [pinned GPU runtime](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip) and Triton dependencies as needed.
4. Select a game window you are permitted to capture and control, then submit a task. Use **F10** to pause or resume. The Live SDK supports fixed 360p/720p or release-profile observations, cursor capture and inference options.

Genshin Impact has been the primary local game reference. Cross-game reliability, long-running task completion and real-time performance remain under development. See [WINDOWS.md](WINDOWS.md) for setup, input and pairing details.

### Standalone server

Start the server matching your inference device:

| Platform | Start command |
| --- | --- |
| Windows | `Start-BasicX-Inference.cmd --model MP3.5b1` |
| Linux · b2 | `./Start.sh` |
| Linux · official weights | `./Start.sh --model official` |
| macOS (Experimental) | `./Start.command` |

Windows and Mac include their Python environments. Linux provisions an isolated environment at first launch; a network connection and the documented system prerequisites are required. Stop the current service before switching models. Windows and Linux support `--list-models`; see each setup guide for offline or cached installations.

Wait until `GET http://127.0.0.1:8765/health` succeeds, then submit a test image with [sdk/observe.py](sdk/observe.py). With Python available, for example:

```bash
python observe.py frame.png
```

Run the example from its directory or use its full path. Check service capabilities before using streaming, rolling context or action feedback. The Linux default modes and the experimental Metal service accept independent observations; Linux also documents a separate b2 rolling path.

### Paired LAN mode

The Windows client can discover a compatible server and send observations and act on replies after local confirmation without installing the model locally. Model provisioning and inference take place on the server.

Create a private pairing on the server according to [Windows](WINDOWS.md), [Linux](LINUX.md) or [Metal](METAL.md), securely transfer only the assigned client folder, independently verify the CA digest, and select its `client.json` in the Connection (连接) menu.

**Desktop 0B01.3** supports continuous paired control. Use a Windows b1 server or Linux b2 with `--rolling` for action feedback and history. Open 连接, import the assigned client.json, select an authorized window and click 开始远程操作. Confirm the target and enter a task in the overlay. The client sends window observations and executes validated actions locally. F10 pauses or resumes. Switching away interrupts input. Stop capture to end the session. For observation only, choose 连接 → 仅发送单帧预览. Never expose plain loopback HTTP.

## Performance

The following are selected measurements, not universal latency or gameplay guarantees. Released-package results and development replays are reported separately.

### Released runtime

RTX 4090 · Linux SM89 · MP3.5b2 · low competing load:

| Workload | P50 | P95 |
| --- | ---: | ---: |
| Local HTTP, 720p, 916 prompt tokens, 20 output tokens | 438.12 ms | 448.89 ms |
| Separate clean-install synthetic 128K replay | 537.62 ms | 592.57 ms |

The HTTP result uses 20 warm independent requests without synthetic history; the first request after readiness took 3,244.25 ms. Installation, model downloads and loading are not included.

### Development replays

| Device / model | Prefill P50 | Decode | Frame P50 |
| --- | ---: | ---: | ---: |
| RTX 5070 · b1 + draft overlay | 279.65 ms | 136.65 tok/s | 411.46 ms |
| RTX 4090 · b2 | 317.32 ms | 106.35 tok/s | 539.40 ms |
| RTX 4090 · b2, 0B01 shared-device repeat | 616.32 ms | 58.88 tok/s | 942.06 ms |
| M4 Pro · b2, research | 8,720.67 ms | 9.65 tok/s | 10,808.69 ms |

These runs alternate two 720p images, restore 130,165 synthetic history positions and generate up to 20 tokens with natural termination. MP uses selective history. Timing excludes startup and prefix restoration. Differences in output lengths, memory conditions and device contention prevent treating these rows as a controlled cross-device ranking.

In a separate matched original-weight 4090 replay, BasicX Hybrid reduced end-to-end P50 from 587.31 ms (Stock SASH) to 484.39 ms, a 17.5% decrease; its Prefill and Decode phases were slower. The complete [benchmark report](BENCHMARKS.md) includes the protocols, cold-start measurements, repeated exports, shared-load variation, original-weight comparisons, memory scope and packaged Metal service results. Research replays are not live-game latency.

## Model evaluation

For the 0B01 base archives, the frozen text evaluation covers 480 cases and 10,083 teacher tokens (including a 224-question multiple-choice diagnostic).

| Model | Mean NLL ↓ | KL from BF16 ↓ | Perplexity / BF16 ↓ | Choices correct |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 reference | 3.9810 | 0 | 1.000 | 48 / 224 |
| MP3.5b1 | 4.1601 | 0.7961 | 1.196 | 57 / 224 |
| MP3.5b2 | 4.1673 | 0.7948 | 1.205 | 59 / 224 |

This is a fixed-token diagnostic, not a standard full MMLU-Pro leaderboard score. The small choice differences do not establish higher overall model capability. The Windows draft overlay is not included in these base-pack quality scores.

For historical context, the earlier MP3.5a review reported WikiText-103 perplexity of 44.63 (BF16) and 56.69 (MP3.5a / BasicX). Its protocol and aggregation differ from the table above. The [historical quality report](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) also records isolated CPU projection comparisons, six matched language/vision cases and the incomplete 32K, 64K and 129K recall probes. These studies remain relevant and should not be interpreted as a single generational leaderboard.

Read [QUANTIZATION-QUALITY.md](QUANTIZATION-QUALITY.md) and the [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) for encoding distributions, provenance and evaluation scope.

## Developer ecosystem

### Integration SDK

- [Live SDK](SDK.md) — Windows window-session lifecycle, capture, UTF-8 task submission, action/thinking state, input control and options.
- [Inference SDK](INFERENCE-SDK.md) — C ABI and Python bindings, asynchronous requests, encoded/raw observations, polling, cancellation and capability-negotiated feedback. The legacy ABI 1 client connects to a local Windows service; consult the platform guides for 0B01 server capabilities and current configuration.
- [HTTP example](sdk/observe.py) — a small independent observation test for the matching server.

The integration SDK does not supply the complete inference runtime on its own. Use the matching installed application or server.

### Backend SDK

The [Backend SDK](backend/README.md) exposes a versioned C registration ABI, borrowed tensor views, resource declarations, completion callbacks and a buildable host FP32 test provider. It is designed as a common extension boundary for BasicX rather than a new Lumine-specific backend interface.

```bash
cd backend
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

This developer preview lets contributors start work on ROCm and other backends. A successful conformance test does not establish full-model GPU compatibility or grant plugin loading in the distributed application. Third-party production integration requires host authorization, device qualification and resource/quality validation.

### Community Transition Kit

The existing community components remain available for experimentation without depending on the closed BasicX runtime:

- [SM89 packed projection preview](standalone/packed-projection/community/README.md) — individual packed operators, not a complete inference runner.
- [SM120a transition kit](standalone/packed-projection/sm120a/README.md) — operator source, weight verification, loading and migration utilities.
- [SM120a standalone replay runner](standalone/packed-projection/sm120a/runtime/README.md) — a single-image reference runner for MP3.5a, independent of the BasicX runtime.
- [Windows ROCm replay experiment](standalone/windows-rocm-mp35b2/README.md) — independent MP3.5b2 mixed-INT3 inference on saved images for RX 7800M (gfx1101).

These components have their own dependencies and scope. They do not automatically support every new SPX pack or reproduce full BasicX performance.

## Limitations and feedback

Build 0B01 is a technical preview. The 128K logical capacity used in research replays is not evidence of reliable semantic recall across that context. Actual service context policies differ by platform. The Linux independent-observation and experimental Metal services can return repetitive or incorrect outputs; the Mac service is particularly slow and must not be used for automatic control. No general closed-loop gameplay capability or real-time speed guarantee has been established.

Use only windows and data you have permission to process, inspect actions before relying on them, and avoid capturing private or sensitive information.

For troubleshooting, check the architecture, OS, driver, free storage, package version, model/runtime provisioning and selected profile. Report issues at [GitHub Issues](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues) with the build number, hardware, driver, workload, observation size and relevant logs. Remove personal paths, credentials and private content.

## License, credits and contributing

| Component | License |
| --- | --- |
| Published derivative weights, public desktop/adapter source and public SDK headers | Apache-2.0 |
| Backend SDK headers, example and conformance tool | Apache-2.0 |
| Designated BasicX Technical Preview binaries | [SCL-TP 1.0](licenses/SCL-TP-1.0.txt) |
| Community operator and standalone runner source | AGPL v3, with a separate commercial alternative where offered |

The BasicX binary preview permits free use, evaluation, integration and redistribution under its terms; retain the applicable license and the attribution **Powered by BasicX, Stellaria Studio**. The applicable official SDK release is planned under AGPL v3 / SCL dual licensing as described in the addendum. The commercial alternative does not restrict AGPL rights.

This project is based on [Lumine 2 by Lumine Research](https://huggingface.co/LumineResearch/Lumine2). Original model, code and third-party components retain their respective licenses. The SPX conversion is independently packaged by Stellaria Studio, without implied upstream endorsement. See [NOTICE.md](NOTICE.md) and [SDK-BINARY-NOTICE.md](SDK-BINARY-NOTICE.md).

Contributions and cross-platform research are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md), the [Stellaria CLA](CLA.md) and the [SCL/CLA information](https://stellaria-studio.com/license.html).

---

**Stellaria Compute · Stellaria Studio**

Dream. Build. Become.

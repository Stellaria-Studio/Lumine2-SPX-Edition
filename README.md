# Lumine 2 SPX Edition

**Powered by BasicX 1 UltraFast · SPX 3**

Bring interactive multimodal intelligence to consumer hardware.

Lumine 2 SPX Edition is Stellaria Studio's independent adaptation of [Lumine 2 by Lumine Research](https://github.com/LumineResearch/Lumine2), combining hardware-aware mixed precision, an interactive desktop client, standalone inference services and extensible compute.

[**Download 0B02 for Windows**](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip) · [All releases](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases) · [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [SDK](#developer-ecosystem) · [Benchmarks](BENCHMARKS.md) · [简体中文](README.zh-CN.md)

| Model parameters | SPX MP3.5b1 / b2 archive | Average packed weight precision |
| :---: | :---: | :---: |
| **9.65B** | **~4.23 GB each** | **3.4842 bits/weight** |

## What's new

**[Windows 0B02](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B02) · Player preview.** Repairs the bundled Python launcher and adds per-game prompts, a separate session log and component recovery. Extract to a fresh folder and reuse your model cache. [Player guide](PLAYER.md)

**2026-12-13 — [Build 0B01](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · Technical Preview.** Two SPX MP variants, optimized Blackwell inference, an Ada Linux server with optional original weights, experimental Apple Silicon support and paired LAN deployment. Desktop **0B01.3** lists all four models on any device and supports continuous paired control.

The [BasicX SDK 0B01-dev5 Developer Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5) opens full-model backend development on Windows and Linux, with graph and operator tools on macOS.

## Features

- **Desktop Client** — capture a game window, submit tasks, inspect actions and thinking, and control supported sessions locally.
- **BasicX Server** — deploy inference separately from the client, through a common HTTP interface or private LAN pairing.
- **SPX Mixed Precision** — compact, hardware-aware model representations for different GPU architectures.
- **Developer ecosystem** — integrate observations and actions into your own applications, or develop new compute backends for BasicX.

## Technology

**SPX Mixed Precision (MP)** is BasicX's target-driven approach to mixed precision. It considers model capability, numerical sensitivity, hardware characteristics, execution cost and memory budgets, rather than applying a uniform codec. The 0B01 packs are activation-calibrated derivatives of the original checkpoint; MP3.5 refers to average packed weight precision, not a fixed arithmetic format.

**BasicX Hybrid (Native-First)** combines SPX Native implementations and mature providers under a unified optimization and resource-management policy. Active SOF, SPX 3 and UES form the architecture for data reuse, execution and scheduling. The objective is end-to-end efficiency rather than maximizing the share of self-developed kernels. Original weights can also run through Hybrid on the released Linux server.

[Quantization and quality](QUANTIZATION-QUALITY.md) · [Historical MP3.5a evaluation](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) · [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition)

## Performance

Selected measurements on Build 0B01 and its development runtime:

| Device / model | Workload | End-to-end P50 | Decode |
| --- | --- | ---: | ---: |
| RTX 4090 · MP3.5b2 | Released Linux HTTP service · 720p, 916 input / 20 output tokens | **438.12 ms** | — |
| RTX 4090 · MP3.5b2 | Released runtime · synthetic 128K replay, clean installation | **537.62 ms** | 106.73 tok/s |
| RTX 5070 · MP3.5b1 + draft overlay | Development replay · 720p, synthetic 128K history | **411.46 ms** | 136.65 tok/s |

The RTX 5070 replay sampled a peak of 6.48 GB of device memory. In a separate matched RTX 4090 original-weight replay, BasicX Hybrid reduced end-to-end P50 from 587.31 ms to 484.39 ms (**17.5% lower**), despite slower individual Prefill and Decode phases.

HTTP results are warm independent image requests. Synthetic replays use selected history and exclude startup and prefix restoration; workloads and device loads differ. These are inference measurements, not live-game performance or validated 128K semantic recall.

[Full benchmark report, including cold starts and repeated measurements →](BENCHMARKS.md)

## Models & hardware support

| Model | Target / use | Released profile |
| --- | --- | --- |
| [SPX MP3.5b1](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b1.spx) | Blackwell FP4-oriented mixed precision | Windows SM120 |
| [SPX MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b2.spx) | INT3-oriented mixed precision, with FP4, NF3 and BF16 | Linux SM89; experimental Metal |
| [SPX MP3.5a](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP-3.5a.zip) | Legacy model and community compatibility | Earlier client/cache |
| [Original Lumine 2](https://huggingface.co/LumineResearch/Lumine2) | Upstream weights | Linux Hybrid |

| Platform | Build 0B01 availability |
| --- | --- |
| Windows x64 · NVIDIA SM120 / SM120a | Desktop and server; RTX 5070 12 GB reference |
| Linux x86-64 · NVIDIA SM89 | Server technical preview; RTX 4090 tested |
| macOS arm64 · Apple Silicon | Experimental server; M4 Pro 48 GB tested, single-image testing only |
| Windows SM89 / NVIDIA SM86 | No supported release runtime |
| AMD ROCm / other backends | Developer SDK; no released local AMD inference backend |

The Windows model manager can download all listed models, but normal local execution requires a supported model and runtime. The .spx files are experimental BasicX model containers requiring a compatible reader; they are not directly loadable as GGUF or Transformers weights. File size is not total VRAM usage.

The Linux independent-image service may return incorrect or repetitive output. Metal is experimental and must not be used for automatic input control. Cross-game reliability and real-time gameplay remain under development. See the platform guides for requirements and tested configurations.

## Download

| Package | Download | Guide |
| --- | --- | --- |
| Windows x64 Desktop **0B02** | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip.sha256) | [Windows](WINDOWS.md) |
| Windows x64 Server | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Windows-x64.zip) | [Windows](WINDOWS.md) |
| Linux x86-64 Server | [TAR.GZ](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz.sha256) | [Linux](LINUX.md) |
| macOS arm64 Server (experimental) | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-macOS-arm64.zip) | [Metal](METAL.md) |
| Integration SDK | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-SDK.zip) | [SDK](sdk/README.md) |
| BasicX SDK Developer Preview | [0B01-dev5 ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/sdk-0B01-dev5/BasicX-SDK-0B01-dev5.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/sdk-0B01-dev5/BasicX-SDK-0B01-dev5.zip.sha256) | [Backend development](sdk/developer/MODEL.md) |

Verify downloads using the linked checksums or [Build 0B01 SHA256SUMS](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/SHA256SUMS.txt). Models and matching runtime assets are provisioned separately.

## Quick start

**Desktop (Windows):** Extract the full ZIP, retaining Runtime and Assets. Launch `Lumine 2 SPX Edition.exe`, choose local inference and MP3.5b1 on a supported Windows GPU, and let the model manager provision dependencies. Select an authorized game window and submit a task. **F10** pauses/resumes. [Windows setup](WINDOWS.md)

**Standalone server:** Start the package for your inference device:

| Platform | Command |
| --- | --- |
| Windows | `Start-BasicX-Inference.cmd --model MP3.5b1` |
| Linux | `./Start.sh` (MP3.5b2) or `./Start.sh --model official` |
| macOS (experimental) | `./Start.command` |

When `http://127.0.0.1:8765/health` is ready, try `python observe.py frame.png` from the [sdk example directory](sdk/README.md).

**Paired LAN:** Use a Windows b1 server or Linux b2 server with `--rolling` for continuous paired control and action feedback in desktop 0B02. The server runs the model; the client captures the authorized window and executes validated actions locally. Follow the [Windows](WINDOWS.md) or [Linux](LINUX.md) guide to establish a trusted pairing. Do not expose unauthenticated loopback HTTP on the network.

## Developer ecosystem

| Interface | What you can build |
| --- | --- |
| [Live SDK](SDK.md) | Native Windows window capture, task sessions and input control |
| [Inference SDK](INFERENCE-SDK.md) · [Python / HTTP](sdk/README.md) | Custom applications with their own observations and actions |
| [BasicX SDK Developer Preview](sdk/developer/MODEL.md) | Register a backend and run the original SPX MP3.5b1/b2 model on Windows or Linux; inspect graphs and operators on macOS |
| [Windows backend testing](WINDOWS.md#windows-客户端后端联调--backend-test) | Isolated single-frame testing using the matching SDK and explicitly trusted modules |
| [Legacy Backend SDK](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-Backend-SDK.zip) · [ABI documentation](backend/README.md) | ABI 1 reference and conformance tests |
| [Community SM89](standalone/packed-projection/community/README.md) · [SM120a toolkit](standalone/packed-projection/sm120a/README.md) · [Standalone replay](standalone/packed-projection/sm120a/runtime/README.md) | Open projection operators, model verification and MP3.5a migration/reference tools |

Developer modules run native code with user privileges; review the code and explicitly trust the module before loading. Registration does not qualify a backend for production. The public adapter and SDK interfaces use the BasicX runtime, whose complete proprietary implementation is not included here.

## License, credits & feedback

Published derivative weights, public adapter source and SDK headers use Apache-2.0. Designated BasicX preview binaries use [SCL-TP 1.0](licenses/SCL-TP-1.0.txt), permitting free use, evaluation, integration and redistribution under its terms with the attribution **Powered by BasicX, Stellaria Studio**. Community operators and standalone runner source use AGPL v3 (with a commercial alternative where offered).

Based on [Lumine 2 by Lumine Research](https://huggingface.co/LumineResearch/Lumine2). The SPX conversion is independently packaged by Stellaria Studio; upstream and third-party licenses remain applicable.

[License notices](NOTICE.md) · [SDK binary notice](SDK-BINARY-NOTICE.md) · [Contributing](CONTRIBUTING.md) · [Stellaria CLA](CLA.md) · [Report an issue](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues)

---

**Stellaria Compute · Stellaria Studio**

Dream. Build. Become.

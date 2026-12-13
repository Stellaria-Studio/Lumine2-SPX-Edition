# Lumine 2 SPX Edition

**Build 0B01 · Technical Preview**
Powered by BasicX 1 UltraFast · SPX 3

Run Lumine 2 on a supported Windows PC or send a single observation to a paired BasicX server. The desktop client, server, GPU dependencies and model archives update separately.

[Downloads](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · [Models](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [简体中文](README.zh-CN.md) · [Measurements](BENCHMARKS.md) · [Quality](QUANTIZATION-QUALITY.md)

> **Metal is experimental.** The service may fail or return repetitive output. It is too slow for real-time control. Use single images for integration testing only.

## What's new

- Two hardware-oriented MP3.5 distributions. Windows packages include a calibrated draft overlay, not only the base archive.
- Local and paired observation workflows, a model picker, and reuse of the earlier MP3.5a model cache.
- Standalone server downloads, a client SDK, and a backend ABI with a buildable test provider.

## Downloads and hardware

| Choose | Scope in 0B01 |
|---|---|
| [Windows x64 desktop](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/Lumine2-SPX-Edition-0B01-Windows-x64.zip) | Local capture and input on RTX 5070, or paired LAN single-frame preview |
| [Windows x64 Server](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Windows-x64.zip) | RTX 5070, SM120. First launch selects MP3.5b1 on a matching device. |
| [Apple Silicon Server](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-macOS-arm64.zip) | Experimental on M4 Pro. 8,192 positions per independent request. M5 has research measurements only. |
| [Integration SDK](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-SDK.zip) | Windows x64 C ABI, Python bindings and HTTP example |
| [Backend SDK](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-Backend-SDK.zip) | Registration ABI, C example and local conformance runner |
| [SHA-256 list](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/SHA256SUMS.txt) | Check downloads before opening |

SM89 has Linux development results with b2. A supported Windows SM89 pack is not included. SM86 has no hardware validation. ROCm is open for backend development only. Do not choose a runtime based on the GPU family alone.

## Quick start

1. Extract a complete package to a writable directory. Keep its Runtime and Assets layout. No separate Python, PyTorch or build tools are needed for the service.
2. **Windows desktop**. Launch `Lumine 2 SPX Edition.exe`, select 本机推理 and choose MP3.5b1. The first run obtains the pinned [GPU runtime](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip), Triton and model. Select a permitted game window. Use F10 to pause. See [Windows setup](WINDOWS.md).
3. **Windows server**. Open `Start-BasicX-Inference.cmd`. To change models use `Start-BasicX-Inference.cmd --list-models` followed by `--model MP3.5b1` or `--model MP3.5a`. The previous verified selection persists.
4. **Mac server**. Open `Start.command` on Apple Silicon. The deployment target is macOS 26. Testing used macOS 27.2.1. See [Metal setup and limits](METAL.md). The package has no Apple notarization.
5. Wait for a successful `GET /health` on 127.0.0.1 port 8765. To test an image use [observe.py](sdk/observe.py). Do not expose plain HTTP to a network.

## Local and paired mode

Local capture and execution stay on Windows. For LAN use, create the private pairing on the server, transfer one client folder over a trusted channel, compare the CA digest, and select client.json under 连接. Service discovery grants no access. The server stores the model. Each LAN request rechecks the session before sending one confirmed frame. Late responses are for inspection only. No unattended LAN input or automatic replay is enabled.

## Performance and model choice

The RTX 5070 development candidate measured 279.65 ms prefill and 136.65 generated tokens/s on a 720p replay. Live services process a different request, including protocol and output handling. The packaged Metal service took 24.10 s and 21.00 s for two independent observations with 20 output tokens each. See [the full protocol](BENCHMARKS.md) before comparing.

SPX MP searches across model quality, hardware capabilities, execution cost and resource budgets. [MP3.5b1](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/resolve/main/Lumine2-SPX-MP3.5b1.spx) favours Blackwell FP4. [MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/resolve/main/Lumine2-SPX-MP3.5b2.spx) increases regular INT3 coverage. [Official weights](https://huggingface.co/LumineResearch/Lumine2) remain a separate upstream option. The development SASH Hybrid run has no verified portable route in this release. BasicX retains the Hybrid (Native-First) and Bypass vocabulary. No separate all-native mode is exposed.

## Developers

Start with [the SDK](sdk/README.md), [HTTP integration](INFERENCE-SDK.md) and [backend registration](backend/README.md). The desktop adapter and launcher are public source. The checkout requires the matching binary runtime for actual inference. Registration claims do not authorize plugins in a production host.

## Limitations, license and credits

The replay ceiling of 128K positions does not establish semantic recall. Short outputs and synthetic history are not closed-loop game tests. Inspect the chosen window and obtain permission before capture or interaction. Do not enter sensitive information.

Based on [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2). Public adapter source and published weight derivatives use Apache-2.0. BasicX binaries use [SCL-TP-1.0](licenses/SCL-TP-1.0.txt). Third-party terms remain in force. See [notices](NOTICE.md).

**Stellaria Compute · Stellaria Studio**
Dream. Build. Become.

# Lumine 2 SPX Edition

**Powered by BasicX, Stellaria Studio**

A local Windows desktop app for Lumine 2. Select a game window, send a task from the overlay, and watch action and thinking updates separately. The model runs locally with **SPX MP 3.5a** weights.

The quantized weights, license and model card are on [Hugging Face](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition).

## Quick start

1. Get the Windows x64 portable ZIP from the [Technical Preview release](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.2) and extract the entire folder to a writable location.
2. Open **Lumine 2 SPX Edition.exe**, choose an open window, and click **Capture selected window** (捕获所选窗口).
3. Send a task from the bottom-left overlay. The first task downloads and verifies the model (4.22 GB), the GPU runtime bundle (1.24 GB) and the pinned Triton wheel. A later session resumes an interrupted download.
4. Press **F10** to pause or resume. **Ctrl+Shift+Enter** focuses the prompt box. Send another prompt to update the current task.

Use a recent NVIDIA driver with CUDA 13.1 support. The preview was tested on Windows 11 x64 with a 12 GB RTX 5070. Allow about 13 GB of free space for first-use downloads and extraction. Input requires the selected window in the foreground. An elevated game may require the desktop app to run at the same Windows privilege level.

To prepare an offline installation, extract the portable ZIP and the [GPU runtime ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip) into the same parent folder. Extract the model ZIP so that `Assets/Model/spx-weights.json` is present. Extract the complete Windows CPython 3.13 Triton wheel into `Runtime/Packages/`, including its metadata directory. [Pinned Triton wheel](https://pypi.org/project/triton-windows/3.5.1.post22/#files)

## Preview limits

Latency depends on the scene, output length, and other GPU work. The desktop observes a 360p frame and retains a 128K context capacity. Long-history lookup is selective in the desktop profile. The optional local HTTP service can use full retained-history attention. Sustained complex quests and consistent sub-500 ms 720p replay remain open. Quantization and the execution stack can affect how the model interprets a scene.

## Source and SDK

The desktop launcher, overlay, C ABI headers and adapters are published under Apache 2.0. The portable program includes the **Live SDK** for window sessions and the **Inference SDK** for applications that supply their own frames. Both bindings are also available in the binary SDK ZIP. Use the inference-enabled portable runtime to run the local HTTP service. [Live SDK](SDK.md) [Inference SDK](INFERENCE-SDK.md) [Third-party notices](NOTICE.md)

The closed-source SDK binaries in the Technical Preview are free to use, evaluate, integrate, and redistribute under **SCL-TP 1.0**. Redistribution includes the attribution **Powered by BasicX, Stellaria Studio**. The applicable official release will use AGPL v3 / SCL dual licensing under the terms stated in the addendum. [SDK binary license](licenses/SCL-TP-1.0.txt)

## 中文

下载 Windows 便携包后整包解压，双击程序，选择游戏窗口，在左下角发送任务。首个任务会自动下载并校验 **SPX MP 3.5a** 模型，下载中断后可续传。`F10` 暂停或恢复，`Ctrl+Shift+Enter` 聚焦输入框。当前仍是预览版，复杂任务和 720p 固定整图的稳定 500 ms 仍待验收。

### Standalone community components

The [SPX MP 3.5a community projection preview](standalone/packed-projection/community/README.md)
lets other CUDA applications integrate two SM89 packed projections without the
BasicX Runtime. It is not an MP 3.5a model runner and does not include SM120 kernels.

## Contributing

Community contributions and cross-platform experiments are welcome. See the
[contribution guide](CONTRIBUTING.md) and [Stellaria CLA](CLA.md) (SCLA 1.0,
legal-review draft). The [official SCL/CLA page](https://stellaria-studio.com/license.html)
explains the commercial and contribution agreements. Existing component licenses
are unchanged; a pull request alone does not constitute a signed CLA.

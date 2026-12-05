# Lumine 2 SPX Edition

**Powered by BasicX, Stellaria Studio**

A local Windows desktop app for Lumine 2. Select a game window, send a task from the overlay, and watch action and thinking updates separately. The model runs locally with **SPX MP 3.5a** weights.

The quantized weights, license and model card are on [Hugging Face](https://huggingface.co/Ethereal2007/Lumine2-SPX-Edition).

## Quick start

1. Get the Windows x64 portable ZIP from the [Technical Preview release](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.1) and extract the entire folder to a writable location.
2. Open **Lumine 2 SPX Edition.exe**, choose an open window, and click **Capture selected window** (捕获所选窗口).
3. Send a task from the bottom-left overlay. The first task downloads and verifies the model (4.22 GB), the GPU runtime bundle (1.24 GB) and the pinned Triton wheel. A later session resumes an interrupted download.
4. Press **F10** to pause or resume. **Ctrl+Shift+Enter** focuses the prompt box. Send another prompt to update the current task.

Use a recent NVIDIA driver with CUDA 13.1 support. The preview was tested on Windows 11 x64 with a 12 GB RTX 5070. Allow about 13 GB of free space for first-use downloads and extraction. Input requires the selected window in the foreground. An elevated game may require the desktop app to run at the same Windows privilege level.

To prepare an offline installation, extract both Windows ZIPs into the same parent folder. Extract the model ZIP so that `Assets/Model/spx-weights.json` is present, then extract the `cp313-cp313-win_amd64` wheel to `Runtime/Packages/` as a ZIP. [Pinned Triton wheel](https://pypi.org/project/triton-windows/3.5.1.post22/#files)

## Preview limits

Latency depends on the scene, output length, and other GPU work. A 720p replay at 128K context with 20 generated tokens measured 792 ms warm P50 on the RTX 5070. The 500 ms target, sustained complex combat or quests, and game FPS under co-load remain unqualified. Quantization and the execution stack can change what the model reads from a scene, including HUD objectives.

## Source and SDK

The desktop launcher, overlay, C ABI bindings and adapters are published under Apache 2.0. **BasicX for Lumine 2 SDK** is included in the portable package and is also available as a binary SDK ZIP in the same release. See the [SDK guide](SDK.md) and [third-party notices](NOTICE.md).

The closed-source SDK binaries in the Technical Preview are free to use, evaluate, integrate, and redistribute under **SCL-TP 1.0**. Redistribution includes the attribution **Powered by BasicX, Stellaria Studio**. The applicable official release will use AGPL v3 / SCL dual licensing under the terms stated in the addendum. [SDK binary license](licenses/SCL-TP-1.0.txt)

## 中文

下载 Windows 便携包后整包解压，双击程序，选择游戏窗口，在左下角发送任务。首个任务会自动下载并校验 **SPX MP 3.5a** 模型，下载中断后可续传。`F10` 暂停或恢复，`Ctrl+Shift+Enter` 聚焦输入框。当前是预览版，复杂任务、同卡帧率与 500 ms 延迟仍待验收。

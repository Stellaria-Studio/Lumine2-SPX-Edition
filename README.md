# Lumine 2 SPX Edition

**Stellaria Studio · Powered by BasicX**

A local Windows desktop app for Lumine 2. Select a game window, send a task from the overlay, and watch action and thinking updates separately. The model runs locally with **SPX MP 3.5a** weights.

## Quick start

1. Get the Windows x64 portable package from [GitHub Releases](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases) and extract the entire folder.
2. Open **Lumine 2 SPX Edition.exe**, choose an open window, and click **Capture selected window** (捕获所选窗口).
3. Send a task from the bottom-left overlay. The first task downloads and verifies the model (about 4.2 GB) and prepares the required runtime components. A later session resumes an interrupted download.
4. Press **F10** to pause or resume. **Ctrl+Shift+Enter** focuses the prompt box. Send another prompt to update the current task.

Use a recent NVIDIA driver with CUDA 13.1 support. The preview was tested on Windows 11 x64 with a 12 GB RTX 5070. Allow about 10 GB free on the Windows user-profile drive for the first model download and extraction. Input requires the selected window in the foreground. An elevated game may require the desktop app to run at the same Windows privilege level.

## Preview limits

Latency depends on the scene, output length, and other GPU work. A 720p replay at 128K context with 20 generated tokens measured 792 ms warm P50 on the RTX 5070. The 500 ms target, sustained complex combat or quests, and game FPS under co-load remain unqualified. Quantization and the execution stack can change what the model reads from a scene, including HUD objectives.

## Source and SDK

The desktop launcher, overlay, C ABI bindings and adapters are published under Apache 2.0. **BasicX for Lumine 2 SDK** is included in the portable package and is also available as a binary SDK ZIP in the same release. See the [SDK guide](SDK.md) and [third-party notices](NOTICE.md).

## 中文

下载 Windows 便携包后整包解压，双击程序，选择游戏窗口，在左下角发送任务。首个任务会自动下载并校验 **SPX MP 3.5a** 模型，下载中断后可续传。`F10` 暂停或恢复，`Ctrl+Shift+Enter` 聚焦输入框。当前是预览版，复杂任务、同卡帧率与 500 ms 延迟仍待验收。

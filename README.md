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

## Quantization quality

SPX MP 3.5a is the mixed-precision preset demonstrated in this Technical Preview, not a required format for future SPX models.

Our [8 December 2026 quality review](QUANTIZATION-QUALITY.md) separates sampled weight/projection error from differences in actual inference paths:

| Fixed-text probe | Original BF16 reference | MP 3.5a / BasicX |
| --- | ---: | ---: |
| WikiText-103 perplexity (256 passages, 9,859 target tokens) | 44.63 | 56.69 |
| MMLU-Pro direct-answer choices (224 questions) | 48/224 (21.43%) | 54/224 (24.11%) |

**Numerical precision error is not model capability loss.** The perplexity increase is not an accuracy-loss percentage, and the small MMLU-Pro difference is not statistically significant. Both tests use fixed targets, not free generation; the BF16 reference is not stock SASH. See the [detailed results and limitations](QUANTIZATION-QUALITY.md) for the independent CPU FP32 weight/projection sample, methodology, and outstanding visual/gameplay tests.

## Preview limits

Latency depends on the scene, output length, and other GPU work. The v0.1.2 desktop profile uses approximately 360p visual observations and retains a 128K context capacity; the desktop settings do not expose a 720p selector. Long-history lookup is selective in the desktop profile. The optional local HTTP service accepts caller-supplied images and can use full retained-history attention. See [Inference SDK](INFERENCE-SDK.md) for integration with the official Lumine Client. Sustained complex quests and consistent sub-500 ms 720p replay remain open. Quantization and the execution stack can affect how the model interprets a scene. The desktop preview has primarily been adapted and tested with Genshin Impact; other games may need game-specific prompts and additional validation. For a problem report, include the release version, GPU, game and resolution, task prompt, and a screenshot of the observed output in [GitHub Issues](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues). Remove any private information from logs and screenshots.

## Source and SDK

The desktop launcher, overlay, C ABI headers and adapters are published under Apache 2.0. The portable program includes the **Live SDK** for window sessions and the **Inference SDK** for applications that supply their own frames. Both bindings are also available in the binary SDK ZIP. Use the inference-enabled portable runtime to run the local HTTP service. [Live SDK](SDK.md) [Inference SDK](INFERENCE-SDK.md) [Third-party notices](NOTICE.md)

The closed-source SDK binaries in the Technical Preview are free to use, evaluate, integrate, and redistribute under **SCL-TP 1.0**. Redistribution includes the attribution **Powered by BasicX, Stellaria Studio**. The applicable official release will use AGPL v3 / SCL dual licensing under the terms stated in the addendum. [SDK binary license](licenses/SCL-TP-1.0.txt)

## 中文

下载 Windows 便携包后整包解压，双击程序，选择游戏窗口，在左下角发送任务。首个任务会自动下载并校验 **SPX MP 3.5a** 模型，下载中断后可续传。`F10` 暂停或恢复，`Ctrl+Shift+Enter` 聚焦输入框。当前仍是预览版，复杂任务和 720p 固定整图的稳定 500 ms 仍待验收。

量化质量复核已公布：[详细评测与局限](QUANTIZATION-QUALITY.md)。数值精度误差不等于模型能力误差；固定续写困惑度与实际自由生成、视觉识别、游戏完成率应分别验证。当前桌面版以约 360p 观测为主，尚未提供 720p 切换，其他游戏兼容性仍待验证。

### Standalone community components

The [SPX MP 3.5a community projection preview](standalone/packed-projection/community/README.md)
lets other CUDA applications integrate two SM89 packed projections without the
BasicX Runtime. It is not an MP 3.5a model runner and does not include SM120 kernels.

### SM120a community transition kit

BasicX is still in active development. To help more community developers
support Lumine 2, we are open-sourcing the SM120a operator and kernel
implementations, along with tools to verify, load, and migrate SPX MP 3.5a
weights. The standalone path runs MP 3.5a without the BasicX Runtime. The
[SM120a community kit](standalone/packed-projection/sm120a/README.md)
documents the supported configuration and how to build and verify it.

The open operators and the full BasicX inference engine are not the same
runtime. End-to-end performance can differ, even when they use the same
weights. We will bring applicable SDK performance improvements to the
community implementations as they become available. The open operator source
also gives developers a starting point for ports to other backends.

In the near term, BasicX Runtime development will continue on NVIDIA SM120
and SM89, Apple Metal, and AMD ROCm, as well as DirectX 12 and Vulkan
compatibility. This is a development roadmap, not a claim that the community
kit supports all of those backends today. Until the full BasicX Runtime is
open-sourced, we will deliver runtime improvements and new features through SDK
updates.

### SM120a 社区过渡套件

BasicX 仍在开发中。为了让更多社区开发者能支持 Lumine 2，我们将 SM120a
算子和内核实现，以及 SPX MP 3.5a 权重的校验、加载和迁移工具开源。
[社区过渡套件](standalone/packed-projection/sm120a/README.md)提供独立运行路径，
无需安装 BasicX Runtime 即可运行 MP 3.5a，并说明适用环境、构建和验证方法。

开源算子并不等同于完整的 BasicX 推理引擎。即使使用相同权重，两者的端到端
性能也可能不同。后续 SDK 中适用于社区版的性能改进，我们会持续同步到
开源实现；其他后端的开发者也可以直接以公开的算子源码为基础做适配。

近期 BasicX Runtime 会继续优化 NVIDIA SM120、SM89、Apple Metal 和 AMD ROCm，
并推进 DirectX 12 与 Vulkan 兼容性。这些是开发方向，不代表社区套件现已支持
所有后端。在完整 Runtime 开源前，我们会继续通过 SDK 更新交付性能改进和新功能。

## Contributing

Community contributions and cross-platform experiments are welcome. See the
[contribution guide](CONTRIBUTING.md) and [Stellaria CLA](CLA.md) (SCLA 1.0,
legal-review draft). The [official SCL/CLA page](https://stellaria-studio.com/license.html)
explains the commercial and contribution agreements. Existing component licenses
are unchanged; a pull request alone does not constitute a signed CLA.

# Lumine 2 SPX Edition

**Powered by BasicX, Stellaria Studio**

Local GPU inference and real-time game interaction for [Lumine 2](https://github.com/LumineResearch/Lumine2), powered by the BasicX Runtime and SPX MP 3.5a mixed-precision weights.

**Current release: [v0.1.4 Technical Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.4)**

[Downloads](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases) · [Model weights & model card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [Live SDK](SDK.md) · [Inference SDK](INFERENCE-SDK.md) · [Quality report](QUANTIZATION-QUALITY.md) · [中文说明](#中文说明)

## 1. Overview

| Component | What it provides |
| --- | --- |
| Desktop App | A Windows application with game-window capture, a task overlay, separate action and thinking updates, and local execution. |
| BasicX for Lumine 2 — Live SDK | Native window-session integration, capture, task submission, action/thinking state and input control. |
| BasicX for Lumine 2 — Inference SDK | C/C++ and Python bindings and a local HTTP service for applications that provide their own observations and execute their own actions. |
| SPX MP 3.5a | The released mixed-precision Lumine 2 weights; the same model archive is used by this update. |
| Community kits | Standalone operator source, weight verification and migration tools, and an independent SM120a single-image replay path without the proprietary BasicX Runtime. |

The desktop and SDK share the BasicX resident inference implementation. The desktop manages capture and input; applications using the Inference SDK retain ownership of observation, prompting and action execution.

## 2. Download and system requirements

Download the Windows x64 portable application from the [Technical Preview releases](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.4). Developers can also obtain the matching binary SDK ZIP from the release assets. Use the application, SDK and runtime configuration from compatible releases.

| Requirement | Technical Preview |
| --- | --- |
| OS | Windows 11 x64 (validated environment) |
| GPU compilation target | NVIDIA SM120a (GeForce RTX 50 series); RTX 5070 12 GB is the validated reference device |
| Driver | Recent NVIDIA driver with CUDA 13.1 support |
| Storage | About 13 GB of free space for first-use downloads and extraction; allow additional space if retaining offline archives |
| Network | Access to GitHub Releases, Hugging Face and PyPI for initial provisioning, unless using an offline installation |

The current distributed runtime is qualified only for the SM120a target. This does not mean every RTX 50 model has been individually tested. SM89, SM86 and other targets are not supported as validated desktop/SDK releases; see [Known issues](#7-known-issues).

## 3. Quick start

1. Extract the entire portable ZIP into a writable directory, rather than running the executable from inside the archive.
2. Open **Lumine 2 SPX Edition.exe**, select an open game window, and click **Capture selected window** (捕获所选窗口).
3. Send a task from the bottom-left overlay. On first use, the program downloads and verifies the model (4.22 GB), GPU runtime bundle (1.24 GB) and pinned Triton wheel (about 46.5 MB). Interrupted downloads can resume on a later session.
4. Keep the target game in the foreground for input execution. If the game runs elevated, the application may require the same privilege level.
5. Use **F10** to pause/resume, **Ctrl+Shift+Enter** to focus the prompt, or send a follow-up prompt to update the current task.

The settings panel supports fixed 360p, fixed 720p and the release-default observation profile, as well as including or hiding the cursor. Capture preserves the window's client-area aspect ratio. Observation and cursor settings apply to a new capture session. Automatic task-dependent resolution switching is not yet qualified.

Genshin Impact is the primary live reference. Recognized executables use the installed game profile; other games use a general exploration prompt. Cross-game reliability is still under development.

### Offline installation

- Extract the portable ZIP and the [shared GPU runtime ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip) into the same parent directory. The v0.1.0 dependency asset is intentionally reused.
- Obtain the [MP 3.5a model archive](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) and extract it into the application's model layout so that `Assets/Model/spx-weights.json` exists.
- Extract the complete [pinned Triton for Windows 3.5.1.post22 wheel](https://pypi.org/project/triton-windows/3.5.1.post22/#files) for CPython 3.13 / Windows x64 into `Runtime/Packages/`, including its metadata directory.

## 4. BasicX for Lumine 2 SDK

### Live SDK

The Windows x64 C ABI exposes six functions for attaching to a visible top-level window, submitting UTF-8 tasks, polling, changing options, pausing/resuming and closing a session.

- Window capture and input execution, with release of tracked controls when paused.
- First-prompt model/runtime provisioning with status updates.
- Independent action and thinking fields, sequence counters, streaming thinking state and detailed thinking output.
- Fixed 360p/720p or release-profile observations, cursor control, temperature, top-p, action deadline and thinking budget.
- Context capacity/usage, inference and input timing, turn counts and graph-fallback metrics.

See the [Live SDK guide](SDK.md) and [C header](sdk/basicx_live.h). The published desktop launcher and overlay can be used as integration references.

### Inference SDK (ABI 1)

The inference-enabled package exposes a local service on IPv4 loopback. Use the [C header](sdk/basicx_inference.h), the Python binding, or HTTP directly.

| Capability | Interface |
| --- | --- |
| Encoded observations | PNG and JPEG |
| Raw observations | RGB, RGBA, BGRA with explicit width, height and row stride; capability-negotiated |
| Task/context control | System prompt, follow-up instruction, observation index, generation budget and session reset |
| Request lifecycle | Asynchronous submission, request-ID polling, cancellation before commit, response retrieval and metrics |
| Model output | Standard chat response, action-only response, optional reasoning references, SSE phase events and provisional thinking previews |
| Transport | Reusable HTTP/1.1 connection and binary observation protocol; encoded-image ABI 1 compatibility with earlier services |
| Execution feedback | Executed, no progress, rejected or skipped; capability-negotiated, idempotent outcome reporting |
| Experimental Harness | HTTP opt-in recovery hints informed by confirmed stalls or rejected actions |
| History | 131,072-token resident capacity; selective lookup by default, optional full retained-history attention |
| Memory budget | 5,480 MiB default BasicX allocation budget; configurable for the standalone inference service |

Start the service from an inference-enabled portable application directory:

```powershell
Runtime\python.exe -I -B -c "from lumine2_product.inference_server import entry; entry()" --port 8765
```

Check `http://127.0.0.1:8765/health` for readiness and the active history-access policy. The official Lumine Client can use `MODEL_API_URL=http://127.0.0.1:8765/v1/chat/completions`. Optional flags include `--reasoning`, `--full-context` and `--memory-budget-mib 5600`. Full-history attention can increase latency and does not eliminate KV compression or guarantee accurate recall.

Each service owns one active inference context and one active request slot. Multiple processes require separate ports and sufficient scheduler/GPU resources. SDK integrations should query capabilities before using optional features. See the [Inference SDK guide](INFERENCE-SDK.md) for full usage, protocol details and a Python example.

## 5. Performance and SDK validation

**Engineering measurements, 9 December 2026 — Windows x64, RTX 5070 (12 GB), SPX MP 3.5a.** These are measured test configurations, not universal latency or gameplay guarantees.

### 720p / near-128K fixed replay

Two 1280×720 Genshin Impact frames were alternated. Each request restored 130,165 historical tokens, appended 887 input tokens and generated 20 full-vocabulary tokens, using selective history access. Request timing includes image preparation, vision, prefill and decode; disk snapshot restoration is excluded.

| Configuration | Warm samples | P50 / P95 | Model process peak |
| --- | ---: | ---: | ---: |
| Initial reference, no concurrent game load | 6 | 492.70 / 551.01 ms | 6.151 GB |
| Updated Windows Native, game on same GPU | 6 | 776.92 / 826.59 ms | 6.264 GB |
| Same-GPU prefill/workspace reuse candidate | 6 | 747.80 / 770.62 ms | 6.237 GB |
| Same-GPU native GDN + prefill candidate | 6 | 728.27 / 759.10 ms | 6.276 GB |

Memory figures are WDDM committed process memory in decimal GB, not total system GPU memory or an allocation-budget setting. Same-GPU paths produced identical frame-by-frame outputs. The two optimization candidates are engineering trials, not confirmed release-default performance. The fastest candidate shared the GPU with a game process peaking at 2.667 GB. Sample counts are small; display FPS and sustained high-load gameplay are not established by this replay. The 150 ms same-GPU goal remains unmet.

### SDK and service tests

| Test | Observed result |
| --- | --- |
| Persistent-connection idle health check | P50 0.449 ms (29 samples; transport check, not inference) |
| ABI 1 with the actual model | 691,200-byte RGB frame, action-feedback idempotency, 128K capacity, reset and SSE phase events verified |
| Window capture | Cursor disabled/enabled/disabled verified by pixel comparison across captures |
| 720p pressure test, v0.1.4, explicit 5,600 MiB lease | 64/64 HTTP requests completed; 6.421 GB WDDM committed process-memory peak |
| Closed-loop simulated task completion | 0/4 for both baseline and experimental Harness |
| Engineering regression suite | 180 tests passed in the later pressure/ownership candidate |

The higher lease is an explicit service option, not the desktop default. A completed HTTP response or a successful SDK call is not evidence that a game task succeeded. See the [Inference SDK documentation](INFERENCE-SDK.md) for the current service configuration and limits.

## 6. SPX MP 3.5a quantization research

The [full quantization quality review (8 December 2026)](QUANTIZATION-QUALITY.md) evaluates numerical error, prediction divergence, free generation, visual inputs, closed-loop tasks and long-history recall separately. MP 3.5a is one mixed-precision configuration, not a universal SPX format or a fixed precision policy.

| Fixed-text measurement | Original BF16 reference | MP 3.5a / BasicX |
| --- | ---: | ---: |
| WikiText-103 NLL (nat/token) | 3.7983 | 4.0377 |
| WikiText-103 perplexity | 44.63 | 56.69 |
| MMLU-Pro direct-answer choices | 48/224 (21.43%) | 54/224 (24.11%) |

WikiText-103 covers 256 passages and 9,859 target tokens; perplexity increased by 27.0%. MMLU-Pro uses a limited direct-answer probe, not the standard leaderboard procedure, and its difference is not statistically significant (paired exact McNemar p ≈ 0.42). Both use fixed target tokens. The BF16 reference is not stock SASH.

The isolated CPU FP32 study samples 18 tensors, 96 rows and 64 common synthetic activation vectors per tensor. The six-case paired study uses the same prompts and targets to compare original BF16, reconstructed MP 3.5a on the same dense CPU reference, and BasicX Native-First on RTX 5070. Across 100 forced tokens their NLLs were 3.5224, 3.4234 and 3.4727, respectively. The study also reports sampled projection errors, free generations and real game screenshots. Neither the weight-only differences nor the additional execution-path differences establish an overall capability-retention percentage.

**Numerical precision error is not model capability loss.** The 27% perplexity increase is not a 27% accuracy loss. Text scoring does not establish visual or gameplay capability. The released MP 3.5a weights remain unchanged. See the [complete report](QUANTIZATION-QUALITY.md) for experimental details and limitations.

## 7. Known issues

1. **Hardware compatibility.** This Technical Preview has completed validation only for the NVIDIA SM120a compilation target (RTX 50 series), with RTX 5070 as the reference device. SM89 (RTX 40 series) support is being optimized, currently has insufficient performance, and has not been released as a validated desktop/SDK runtime. Compatibility with SM86 (most desktop RTX 30 series) and other GPU targets is limited; initialization or execution may fail. The separate SM89 community projection preview is not a complete inference runtime.
2. **Long-context quality.** SPX Compact KV may affect long-context model quality. A 128K resident capacity is not a guarantee of 128K semantic recall. Selective-history probes at 32,239, 63,700 and 129,121 input tokens did not produce fully correct answers. Full-history access recovered two of three requested facts at 32,239 tokens but did not solve the 63,700-token case; the 129,121-token full-history pair and original-checkpoint baselines remain unavailable. KV compression, selection policy, weight quantization, execution and the base model need controlled comparisons before assigning causality.
3. **General game prompts and Harness.** The general exploration prompt and experimental feedback/recovery Harness are not sufficiently validated across games, mechanics and sustained tasks. Neither baseline nor Harness completed any of four simulated closed-loop tasks. These results are not live-game success rates. Game-specific profiles, exploration, recovery and long-horizon action execution require further testing.

### Troubleshooting and feedback

If the first task fails, confirm the GPU model/architecture, driver version, available disk space, compatible application/SDK version, and completion of model/runtime/Triton provisioning. A terminal session at zero context may indicate runtime initialization, compilation or loading failure rather than missing weights. Try re-capturing after resolving the problem. A successful initial download alone does not guarantee hardware compatibility.

Report issues through [GitHub Issues](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues). Include release version, GPU and driver version (for NVIDIA, `nvidia-smi` is useful), game, observation resolution, task prompt, whether initial provisioning completed, and the complete error or available logs. Remove private paths and personal details before sharing. Overlay error messages can be truncated in the current preview.

## 8. Standalone community components

The community path is intended to help other runtimes integrate MP 3.5a without exposing or depending on the proprietary BasicX Runtime.

- [SM89 packed projection preview](standalone/packed-projection/community/README.md): two packed projection implementations; not a model runner and does not include SM120 kernels.
- [SM120a community transition kit](standalone/packed-projection/sm120a/README.md): operator/kernel source, artifact verification, weight loading, packed tensor export and migration tools.
- [SM120a independent replay runner](standalone/packed-projection/sm120a/runtime/README.md): Windows RTX 5070 reference runner for a single 720p image and text prompt, with a 65-token output allowance. It emits action tokens and a timing report. It does not capture a game, execute actions, offer a multi-turn service or claim independent 128K validation.

The standalone runner uses its own dependencies and upstream Lumine/SASH components; model weights are obtained separately. Performance and capabilities may differ from BasicX even with identical weights. The open operators are also starting points for community backend ports.

BasicX development continues on NVIDIA SM120 and SM89, Apple Metal and AMD ROCm, with DirectX 12 and Vulkan compatibility on the roadmap. These are development directions, not currently supported platforms in this Technical Preview.

## 9. Source, licensing and contributing

- The published model weights and model card are under Apache 2.0.
- The open desktop launcher, overlay, adapters and public ABI headers are under Apache 2.0.
- The proprietary Technical Preview SDK binaries are governed by [SCL-TP 1.0](licenses/SCL-TP-1.0.txt); free use, evaluation, integration and redistribution are subject to its terms, including attribution: **Powered by BasicX, Stellaria Studio**.
- The community operator and standalone runner source use AGPL v3, with a separate Stellaria Commercial License alternative where offered. The commercial alternative does not restrict AGPL rights. The applicable official BasicX release is planned under AGPL v3 / SCL dual licensing as described in the addendum.
- Upstream projects and dependencies retain their respective licenses; see [third-party notices](NOTICE.md).

Contributions and cross-platform experiments are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), the [Stellaria CLA](CLA.md) (SCLA 1.0, legal-review draft) and the [official SCL/CLA page](https://stellaria-studio.com/license.html). Existing component licenses remain unchanged; a pull request alone does not constitute a signed CLA.

---

## 中文说明

**Lumine 2 SPX Edition** 是由 Stellaria Studio 开发、基于 BasicX Runtime 与 SPX MP 3.5a 混合精度权重的本地游戏交互技术预览。

当前发行：[v0.1.4 Technical Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.4)。

[下载](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases) · [模型与 Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [Live SDK](SDK.md) · [Inference SDK](INFERENCE-SDK.md) · [量化研究报告](QUANTIZATION-QUALITY.md)

### 1. 产品组成

| 组件 | 功能 |
| --- | --- |
| Desktop App | Windows 本地游戏窗口捕获、任务浮层、动作与思考独立显示、输入执行 |
| Live SDK | 窗口会话、捕获、任务提交、状态轮询及输入控制 |
| Inference SDK | C/C++、Python 和本地 HTTP 接口，由应用提供观察图像并执行动作 |
| SPX MP 3.5a | 已发布的 Lumine 2 混合精度权重，本次 SDK 更新沿用原权重 |
| Community Kit | 独立开源算子、权重校验与迁移工具、SM120a 单图回放程序 |

桌面版与 Inference SDK 共享 BasicX 驻留推理实现。前者管理窗口捕获及输入，后者将观察、任务提示及动作执行交给集成应用。

### 2. 下载与使用

目前仅完成 Windows 11 x64 下 NVIDIA SM120a 编译目标的验证，参考设备为 RTX 5070 12GB。请使用支持 CUDA 13.1 的较新 NVIDIA 驱动，首次安装建议预留约 13GB 可用磁盘空间。

1. 从 [v0.1.4 Release](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/v0.1.4) 下载 Windows x64 便携包，并完整解压至可写目录。
2. 打开 **Lumine 2 SPX Edition.exe**，选择游戏窗口，点击“捕获所选窗口”。
3. 在左下角浮层发送任务，首次自动下载并校验模型（4.22GB）、GPU Runtime（1.24GB）及固定版本 Triton（约 46.5MB），支持中断续传。
4. 保持游戏窗口位于前台以便执行输入；如果游戏以管理员身份运行，客户端可能需要相同权限。
5. `F10` 暂停/继续，`Ctrl+Shift+Enter` 聚焦输入框，发送新任务可继续当前会话。

设置支持固定 360p、720p 或发行默认观察配置，以及是否捕获光标。窗口捕获保持客户区宽高比，观察配置在重新捕获后生效。按任务自动切换分辨率尚未完成验证。

原神为当前主要实机参考游戏。识别到已配置的游戏时采用专用 Profile，其余游戏采用通用探索 Prompt。

离线安装：在同一父目录解压便携包及[复用的 GPU Runtime ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip)，将模型解压到 `Assets/Model/` 并确认 `spx-weights.json` 存在，将 [CPython 3.13 Windows x64 Triton 3.5.1.post22 Wheel](https://pypi.org/project/triton-windows/3.5.1.post22/#files) 完整解压至 `Runtime/Packages/`（包括元数据目录）。

### 3. SDK 能力

**Live SDK** 提供六个 C ABI 函数，支持窗口捕获、任务与后续指令、状态轮询、暂停恢复、设置及关闭。可读取动作与思考序列、思考状态与详细输出、上下文容量和使用量、推理/输入延迟及图回退次数，支持观察尺寸、光标、采样参数及动作/思考预算配置。[接口文档](SDK.md)

**Inference SDK（ABI 1）** 支持 PNG/JPEG 与带宽高及行步长的 RGB/RGBA/BGRA 原始帧；提供系统提示、后续指令、异步提交/轮询、状态提交前取消、会话重置、指标、动作回执及能力查询。当前服务支持 HTTP/1.1 连接复用与二进制观察协议，提供标准 Chat、Action-only、可选 Reasoning 引用及 SSE 阶段/暂定思考流。实验性 Harness 可通过 HTTP 选择开启，接收外部确认的动作失败反馈。

默认采用 131,072 Token 驻留容量与选择性历史检索；独立服务可选择完整驻留历史 Attention。默认 BasicX 分配预算为 5,480 MiB，可在独立服务中显式调整。

在支持 Inference SDK 的便携包目录启动：

```powershell
Runtime\python.exe -I -B -c "from lumine2_product.inference_server import entry; entry()" --port 8765
```

检查 `http://127.0.0.1:8765/health`，官方 Lumine Client 可通过 `MODEL_API_URL=http://127.0.0.1:8765/v1/chat/completions` 接入。支持 `--reasoning`、`--full-context` 和 `--memory-budget-mib 5600` 等选项。每个服务管理一个活动推理上下文与一个活动请求槽位。完整接入步骤、协议及 Python 示例见 [Inference SDK 文档](INFERENCE-SDK.md)。

### 4. 最新性能及 SDK 测试（2026-12-09）

RTX 5070 12GB，SPX MP 3.5a，交替使用两张 1280×720 原神帧，每次恢复 130,165 历史 Token，追加 887 输入 Token，生成 20 个全词表 Token，采用选择性历史检索。计时覆盖图像准备、视觉、Prefill 与 Decode，不包含磁盘快照恢复。

| 场景 | 热态 P50 / P95 | 模型进程提交峰值 |
| --- | ---: | ---: |
| 初始无游戏负载参考 | 492.70 / 551.01 ms | 6.151 GB |
| Windows Native，原神同卡 | 776.92 / 826.59 ms | 6.264 GB |
| 同卡 Prefill/工作区复用候选 | 747.80 / 770.62 ms | 6.237 GB |
| 同卡 Native GDN + Prefill 候选 | 728.27 / 759.10 ms | 6.276 GB |

每组 6 次热态样本。显存为 WDDM 进程提交峰值（十进制 GB），不等于整卡显存或 BasicX 分配预算。同卡路径逐帧输出一致；最快候选的游戏进程提交峰值为 2.667GB。两个候选尚需交错复测及长任务验证，并非已确认的发行默认性能。150ms 同卡目标尚未达成，本轮回放未取得显示 FPS 及持续高负载任务验收。

SDK 实测：持久连接空载健康检查 P50 为 0.449ms（29 样本，非推理延迟）；真实模型 ABI 1 验证 691,200 字节 RGB 帧、动作回执幂等、128K 容量、重置与 SSE 阶段事件；跨会话验证光标捕获设置。后续压力与所有权候选共通过 180 项回归。v0.1.4 在显式 5,600 MiB 预算下完成 64/64 个 720p HTTP 请求，模型 WDDM 提交峰值 6.421GB；桌面仍使用 5,480 MiB 默认预算，替代任务完成率仍为 0/4。

### 5. 最新量化研究（2026-12-08）

| 指标 | 原始 BF16 参考 | MP 3.5a / BasicX |
| --- | ---: | ---: |
| WikiText-103 NLL | 3.7983 | 4.0377 |
| WikiText-103 困惑度 | 44.63 | 56.69 |
| MMLU-Pro 直接选项准确率 | 48/224（21.43%） | 54/224（24.11%） |

WikiText-103 使用 256 段文本与 9,859 个目标 Token，困惑度增加 27.0%；MMLU-Pro 为有限的直接选项测试，差异未达到统计显著（配对 McNemar p ≈ 0.42），并非标准完整榜单评测。BF16 参考路径并非原版 SASH。

独立 CPU FP32 权重/投影实验采样 18 个张量，每个张量 96 行及 64 个共同激活向量。六例配对研究另对比原始 BF16、在相同稠密 CPU 参考路径还原 MP 3.5a、RTX 5070 BasicX Native-First 三种执行方式，100 个固定目标 Token 的 NLL 分别为 3.5224、3.4234、3.4727。

**数值精度损失不等同于模型能力损失。** 困惑度变化不能直接换算成准确率变化，权重误差、推理执行差异、自由生成、视觉理解与游戏任务完成需要分别验证。目前不宣称整体能力保留率，MP 3.5a 权重保持不变。[完整研究报告及长上下文实验](QUANTIZATION-QUALITY.md)

### 6. 已知问题

1. **硬件兼容性：** 当前仅在 SM120a（RTX 50 系列）编译目标上完成技术预览版验证，参考设备为 RTX 5070。SM89（RTX 40 系列）正在优化，当前性能尚不理想，完整桌面及 SDK Runtime 尚未发布。SM86（多数桌面 RTX 30 系列）及其他平台兼容性有限，可能发生初始化或执行失败。已公开的 SM89 社区投影算子不代表完整推理运行时已经支持该平台。
2. **长上下文质量：** SPX Compact KV 可能影响模型的长上下文能力，128K 驻留容量不等于已经验证的 128K 语义召回。32,239、63,700 和 129,121 Token 的选择性历史召回样例均未完整答对；全历史读取在 32K 样例找回三项中的两项信息，但未解决 64K 样例。129K 全历史配对与原始模型基线尚缺失，需进一步区分 KV 压缩、稀疏读取、权重量化、执行路径及模型自身的影响。
3. **通用游戏 Prompt 与 Harness：** 通用探索 Prompt 与实验性反馈/恢复 Harness 尚未完成充分的跨游戏、跨机制和长任务验证。四种模拟闭环任务中，基线及 Harness 均未完成任务；这一结果不是实机游戏成功率。通用探索、错误恢复与长程动作执行仍需持续验证。

如遇到会话中止，请优先检查显卡型号、驱动版本、磁盘空间，以及模型、GPU Runtime 和 Triton 下载/安装情况。上下文为零时的失败可能发生在推理初始化、编译或加载阶段，不一定是模型未下载。当前浮层可能截断错误信息。

反馈请前往 [GitHub Issues](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues)，附发行版本、GPU 型号与驱动（可提供 `nvidia-smi` 输出）、游戏、观察尺寸、任务、首次下载是否完成及完整错误或可用日志，注意移除私人路径等敏感信息。

### 7. 社区过渡套件与后续方向

[SM89 社区投影预览](standalone/packed-projection/community/README.md) 提供两个 packed projection 实现，并非完整模型运行器。

[SM120a 社区过渡套件](standalone/packed-projection/sm120a/README.md) 提供开源算子、Kernel、权重校验、加载、原始 packed tensor 导出及迁移工具。[独立回放程序](standalone/packed-projection/sm120a/runtime/README.md) 无需 BasicX Runtime，在 RTX 5070 上接收单张 720p 图像及 Prompt，生成最多 65 个动作 Token 并输出计时报告；不包含窗口捕获、输入执行、多轮服务或独立 128K 验收。

开源社区实现与完整 BasicX 推理引擎存在差异，即使使用相同权重也不保证性能一致。后续将持续同步适用于社区实现的优化，支持其他后端的移植探索。BasicX 将继续优化 SM120、SM89、Apple Metal、AMD ROCm，并推进 DirectX 12 和 Vulkan 兼容性；这些是研发方向，并非当前预览版支持承诺。

### 8. 许可证与贡献

模型权重、公开桌面端代码、适配器与接口头采用 Apache 2.0。技术预览版闭源 SDK 二进制遵循 [SCL-TP 1.0](licenses/SCL-TP-1.0.txt)，允许按条款免费使用、评估、集成与再分发，须保留 **Powered by BasicX, Stellaria Studio** 署名。社区算子及独立运行器采用 AGPL v3，并在适用时提供独立 Stellaria Commercial License 选项，不限制 AGPL 权利。适用的正式版本计划按 AGPL v3 / SCL 双许可证发布。上游项目和第三方依赖仍遵循各自许可证。

欢迎贡献与跨平台实验：[贡献指南](CONTRIBUTING.md) · [CLA](CLA.md) · [SCL/CLA 官方页面](https://stellaria-studio.com/license.html) · [第三方声明](NOTICE.md)。

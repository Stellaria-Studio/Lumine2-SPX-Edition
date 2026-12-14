# Lumine 2 SPX Edition

> [Windows 客户端联调](WINDOWS.md#windows-客户端后端联调--backend-test) · 普通启动仍提示“AMD推理后端暂不支持”。

> 后端开发请使用 [BasicX SDK 开发预览版](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5)。在 Windows x64 或 Linux x86-64 上[用自己的后端运行完整 MP3.5b1 或 MP3.5b2 模型](sdk/developer/MODEL.md)。macOS 提供算子及计算图工具。旧版服务不会加载开发模块。

**Powered by BasicX 1 UltraFast · SPX 3**

为 [Lumine 2](https://github.com/LumineResearch/Lumine2) 提供面向硬件的混合精度推理、灵活部署与可扩展计算后端。

[下载](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · [Hugging Face 模型](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [集成 SDK](sdk/README.md) · [后端 SDK](backend/README.md) · [性能评测](BENCHMARKS.md) · [English](README.md)

## 最新动态

**2026-12-13 — [Build 0B01](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) 已发布。** 本次技术预览带来两款全新的 SPX MP 混合精度权重、优化后的 SM120 执行路径、支持官方权重 Hybrid 推理的 Linux SM89 Server、实验性的 Apple Silicon Server，以及模型选择、局域网配对预览和公开后端注册 ABI。Windows 版包含经过校准的 Draft 张量替换，并保留对旧 MP3.5a 模型缓存的兼容。

本版实际功能及适用范围见[下载](#下载)、[硬件支持](#硬件支持)及[发行说明](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01)。SM86 尚未完成真机验证；Metal 实验版无法满足实时控制需求。

## 项目介绍

Lumine 2 SPX Edition 是 Stellaria Studio 对 Lumine Research 视觉语言游戏智能体的独立适配项目。我们希望让先进的交互式多模态智能更容易在消费级硬件上运行，而不是单纯追求更低的权重位宽。

项目将紧凑的模型表示、BasicX Hybrid 执行、桌面交互、独立推理服务和开发者生态结合起来。模型、应用、GPU Runtime 与 SDK 可独立演进和更新。

| 组件 | 功能 |
| --- | --- |
| Desktop Client | 在受支持的 Windows 环境进行本地窗口捕获、任务提交、动作与思考展示、输入控制。 |
| BasicX Server | Windows、Linux 与实验性 Apple Silicon 独立推理服务，提供统一的 HTTP 观察接口。 |
| Live / Inference SDK | 窗口会话集成，以及供应用自行管理观察与动作的 C/C++、Python、HTTP 接口。 |
| Backend SDK | 公开计算后端注册 ABI 与一致性测试工具。 |
| Community Transition Kit | 开放算子实现、模型校验与迁移工具、独立参考运行器。 |

公开适配层及 SDK 接口连接同一 BasicX 计算运行时。本仓库不包含完整的闭源 Runtime 实现。

## 核心技术

### SPX Mixed Precision

SPX MP 是 BasicX 面向目标驱动的混合精度优化技术。其设计考虑模型能力、激活分布、数值敏感度、硬件特性、执行代价与资源预算，为不同计算区域探索适合的数值表示和物理执行方案，而不是对所有层应用同一种固定量化编码。

**MP3.5 中的 3.5 表示近似平均权重位宽**，并非一种固定的 3.5-bit 算术格式。模型可以同时包含多种低精度编码及保留的高精度张量。存储精度、激活精度、累加精度与实际计算实现并不需要完全相同。

0B01 公开权重是基于原始检查点、经过激活校准的混合精度衍生模型，并非重新预训练的模型，也不宣称采用了量化感知训练（QAT）。质量与物理执行的完整联合优化仍是 BasicX 持续推进的研发方向。

### 量化感知与模型能力

**数值精度误差不等于模型能力损失。** 数值预测发生变化，不意味着任务准确率会同比下降；反之，低重建误差也不保证视觉理解、推理或动作能力得到保留。

我们区分权重重建误差、投影误差、预测分布（NLL、困惑度、KL 散度）、语言与视觉能力、长上下文召回以及真实闭环交互。对于有损量化，逐 Token 生成一致性并不是通用的模型质量标准。硬件执行效率与资源占用也需要独立衡量。

[当前量化质量报告](QUANTIZATION-QUALITY.md) 记录 b1/b2 的评测；[历史 MP3.5a 质量研究](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) 保留独立张量误差、权重与执行路径配对实验、自由生成、视觉、模拟交互及长历史召回研究。

### BasicX Hybrid 执行

BasicX 采用 **Hybrid（Native-First）**，在统一的优化与资源管理策略下，将适合的 SPX Native 实现与成熟 Provider 联合执行。Active SOF、SPX 3 与 UES 为数据复用、物理计算及调度提供架构基础。目标是端到端执行效率，而不是追求自研 Kernel 的占比。

官方原始权重同样可以受益于 BasicX：当前 Linux Server 提供独立官方权重选项，由 BasicX Hybrid 管理并使用上游 SASH Provider。BasicX 区分 Hybrid 与 Bypass（不使用 BasicX 优化，运行原实现），不再将全 Native 作为单独的公开执行模式。

## 模型系列

| 模型 | 设计及用途 | 当前状态 |
| --- | --- | --- |
| [SPX MP3.5a](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP-3.5a.zip) | 第一代公开混合精度配置，兼容早期客户端与社区过渡套件。 | 保留旧版 |
| [SPX MP3.5b1](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b1.spx) | 面向 Blackwell FP4，基础权重约 3.4842 bpw。 | Windows SM120 参考模型 |
| [SPX MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b2.spx) | 提高规则 INT3 覆盖，同时使用 FP4、NF3 与 BF16，约 3.4842 bpw。 | Linux SM89、实验性 Metal |
| [Official Lumine 2](https://huggingface.co/LumineResearch/Lumine2) | 上游原始权重，非 Stellaria 量化模型。 | Linux Hybrid 可选模型 |

b1 与 b2 的基础档案均约 4.23 GB。Windows b1 还使用匹配运行时附带的两个经过校准的 Draft 替换张量。模型文件大小不等于 GPU 显存需求，KV Cache、激活、暂存工作区、框架分配和运行状态都需要额外资源。

.spx 容器需使用兼容的读取器或 Runtime，不能直接作为 Transformers 或 GGUF 权重加载。正常安装推荐使用内置模型管理器，并保持权重与 Runtime 版本匹配。模型标识、SHA-256、存储编码及详细评测见 [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition)。

## 下载

| 发行资产 | 下载 | 使用文档 |
| --- | --- | --- |
| Windows x64 桌面客户端 0B01.3 | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/Lumine2-SPX-Edition-0B01.3-Windows-x64.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/Lumine2-SPX-Edition-0B01.3-Windows-x64.zip.sha256) | [Windows](WINDOWS.md) |
| Windows x64 Server | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Windows-x64.zip) | [Windows](WINDOWS.md) |
| Linux x86-64 Server | [TAR.GZ](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz) | [Linux](LINUX.md) |
| macOS arm64 Server（实验性） | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-macOS-arm64.zip) | [Metal](METAL.md) |
| Integration SDK | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-SDK.zip) | [SDK](sdk/README.md) |
| Backend SDK (legacy ABI 1) | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-Backend-SDK.zip) | [后端开发](backend/README.md) |

桌面版 0B01.3 请用表中独立的 SHA-256 校验。其他版本请核对 [原版 Windows、Mac 与 SDK SHA-256 清单](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/SHA256SUMS.txt) 或 [Linux 独立校验文件](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz.sha256)。模型单独下载，客户端与 Server 需要相应的运行组件及模型资产。

## 硬件支持

| 硬件与系统 | Build 0B01 状态 | 支持范围 |
| --- | --- | --- |
| NVIDIA SM120 / SM120a · Windows x64 | 参考设备 RTX 5070 12 GB | 本地桌面客户端与独立 Server，推荐 b1 |
| NVIDIA SM89 · Linux x86-64 | 技术预览，RTX 4090 实测 | b2 Server，可选官方权重 Hybrid |
| NVIDIA SM89 · Windows | 尚未发行 | 本版没有对应 Windows Runtime |
| NVIDIA SM86 | 尚未通过真机验证 | 本版无支持的发行运行时 |
| Apple Silicon · macOS | 实验性，M4 Pro 48 GB 实测 | 独立图像请求，单次 8,192 个位置，不保留滚动历史 |
| Apple M5 | 仅研发回放数据 | 尚无独立发行资格 |
| AMD ROCm 等后端 | 开发者接口 | 公开注册 ABI 与示例，尚无合格 GPU 推理后端 |

参考设备的实测不代表架构内每一张显卡均已验证。Windows 本机推理需要支持 CUDA 13.1 的 NVIDIA 驱动，首次安装建议预留约 16 GB 磁盘空间。Linux 的环境要求及资源额度见 [LINUX.md](LINUX.md)。

> [!WARNING]
> Metal 服务可能出现异常或重复输出，性能无法满足实时控制需求。仅建议用于独立图像推理与接口联调，请勿将结果直接用于键鼠控制。Mac 发行包未经过 Apple 公证，具体安装和限制见 [METAL.md](METAL.md)。

## 快速开始

### 本地桌面

**0B01.3 下载修复**　解压到新目录，保留原有缓存。点击「模型」即可选择 MP3.5b2、MP3.5b1、官方权重或 MP3.5a。AMD 设备推荐下载 b2。点击「仅下载」后，可用「打开目录」查看已校验的文件，当前模型保持不变。AMD推理后端暂不支持，可使用配对的局域网服务。

1. 将完整 Windows 客户端 ZIP 解压至可写目录，保留 Runtime 和 Assets 结构。
2. 运行 `Lumine 2 SPX Edition.exe`，选择「是」打开模型列表。参考 SM120 设备推荐 MP3.5b1，旧用户可选择 MP3.5a 复用已校验的缓存。
3. 首次启动按需下载并校验模型、[固定版本 GPU Runtime](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/v0.1.0/Lumine2-SPX-Edition-v0.1.0-Windows-GPU-Runtime.zip) 与 Triton 依赖。
4. 选择有权捕获和控制的游戏窗口，提交任务。按 **F10** 暂停或恢复。Live SDK 支持固定 360p、720p 或发行默认观察配置，以及光标捕获和推理选项。

原神为主要本地游戏参考。跨游戏可靠性、持续任务完成率及实时性仍在研发。安装、输入及配对详情见 [WINDOWS.md](WINDOWS.md)。

### 独立 Server

| 平台 | 启动命令 |
| --- | --- |
| Windows | `Start-BasicX-Inference.cmd --model MP3.5b1` |
| Linux · b2 | `./Start.sh` |
| Linux · 官方权重 | `./Start.sh --model official` |
| macOS（实验性） | `./Start.command` |

Windows 与 Mac Server 自带 Python 环境；Linux 首次启动配置独立环境，需要网络及文档列出的系统依赖。切换模型前先停止当前服务。Windows 与 Linux 可使用 `--list-models` 查看模型，离线安装和缓存选项参见各平台文档。

通过 `GET http://127.0.0.1:8765/health` 检查服务就绪，再使用 [sdk/observe.py](sdk/observe.py) 提交测试图片。例如在示例目录执行：

```bash
python observe.py frame.png
```

使用流式输出、滚动上下文或动作回执前请检查服务能力。Linux 默认模式与实验性 Metal 服务采用独立观察请求；Linux 另提供单独的 b2 连续动作路径。

### 局域网配对

Windows Client 可发现兼容的 Server，无需在客户端安装模型即可连续发送画面并在本机执行动作。模型下载及推理由服务端负责。

按 [Windows](WINDOWS.md)、[Linux](LINUX.md) 或 [Metal](METAL.md) 文档创建私有配对，只通过可信渠道传输对应客户端目录，独立核对 CA 指纹，在「连接」菜单选择 `client.json`。

**桌面版 0B01.3 支持连续远程操作。** 推荐 Windows b1 服务或 Linux b2 的 `--rolling` 模式，以保留历史并接收执行反馈。打开「连接」导入配对文件，选中有权控制的窗口，点击「开始远程操作」，确认后在浮层输入任务。客户端持续发送窗口画面，在本机执行校验通过的键鼠动作。F10 暂停或恢复，失焦会中断输入。点击「结束捕获」停止。只想看输出可选「连接 → 仅发送单帧预览」。不要将明文回环 HTTP 服务暴露到网络。

## 性能表现

以下是代表性工程实测，不代表通用延迟承诺或实机游戏能力。实际发行包与研发回放分别展示。

### 实际发行 Runtime

RTX 4090 · Linux SM89 · MP3.5b2 · 较低外部竞争负载：

| 测试场景 | P50 | P95 |
| --- | ---: | ---: |
| 本地 HTTP，720p，916 输入 Token，20 输出 Token | 438.12 ms | 448.89 ms |
| 独立干净安装，合成 128K 回放 | 537.62 ms | 592.57 ms |

HTTP 测试为 20 次热态独立请求，无合成历史；服务就绪后首次请求为 3,244.25 ms。不包含安装、权重下载及加载时间。

### 研发回放

| 设备与模型 | Prefill P50 | Decode | 整体 P50 |
| --- | ---: | ---: | ---: |
| RTX 5070 · b1 + Draft Overlay | 279.65 ms | 136.65 tok/s | 411.46 ms |
| RTX 4090 · b2 | 317.32 ms | 106.35 tok/s | 539.40 ms |
| RTX 4090 · b2，0B01 共享设备复测 | 616.32 ms | 58.88 tok/s | 942.06 ms |
| M4 Pro · b2，研发实验 | 8,720.67 ms | 9.65 tok/s | 10,808.69 ms |

回放交替使用两张 720p 图像，恢复 130,165 个合成历史位置，并以自然停止方式生成最多 20 个 Token。MP 路线采用选择性历史读取，计时不包含启动及前缀恢复。输出长度、显存条件和设备竞争负载不同，不能将这些行视为严格的跨设备排名。

另一次匹配的 4090 官方权重回放中，BasicX Hybrid 相比 Stock SASH 将端到端 P50 从 587.31 ms 降至 484.39 ms，降低 17.5%；该轮 Prefill 与 Decode 分阶段速度略低于 Stock。[完整性能报告](BENCHMARKS.md) 保留测试协议、冷启动、重复导出、共享负载波动、官方权重对照、内存统计及 Metal 发行服务测试。研发回放不是实机游戏延迟。

## 模型评估

0B01 基础权重的冻结文本评测覆盖 480 个案例、10,083 个教师 Token，其中包括 224 道多选诊断题。

| 模型 | Mean NLL ↓ | KL from BF16 ↓ | 相对困惑度 ↓ | 正确选项 |
| --- | ---: | ---: | ---: | ---: |
| 原始 BF16 参考 | 3.9810 | 0 | 1.000 | 48 / 224 |
| MP3.5b1 | 4.1601 | 0.7961 | 1.196 | 57 / 224 |
| MP3.5b2 | 4.1673 | 0.7948 | 1.205 | 59 / 224 |

该测试为固定 Token 诊断，并非标准完整 MMLU-Pro 榜单评测；少量正确选项差异不能证明整体能力提升。基础权重评测未包含 Windows 的 Draft Overlay。

作为历史参考，旧 MP3.5a 的 WikiText-103 困惑度由 BF16 的 44.63 变为 MP3.5a / BasicX 的 56.69。该实验与上表的聚合口径不同。[历史量化研究](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) 同时保留独立 CPU 投影对照、六例语言与视觉配对实验，以及未完整答对的 32K、64K、129K 召回测试。不能将不同协议直接拼接为严格的代际排行榜。

编码分布、来源与详细评估见 [QUANTIZATION-QUALITY.md](QUANTIZATION-QUALITY.md) 及 [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition)。

## 开发者生态

### Integration SDK

- [Live SDK](SDK.md)：Windows 窗口会话生命周期、捕获、UTF-8 任务、动作与思考状态、输入及选项。
- [Inference SDK](INFERENCE-SDK.md)：C ABI、Python 绑定、异步请求、编码与原始图像、轮询、取消、按能力协商的动作回执。旧 ABI 1 连接本机 Windows 服务；0B01 当前配置及各平台差异参见安装文档。
- [HTTP 示例](sdk/observe.py)：使用匹配服务进行独立图像请求验证。

集成 SDK 本身不包含完整推理 Runtime，需要安装兼容的应用或 Server。

### Backend SDK

[Backend SDK](backend/README.md) 提供版本化 C 注册 ABI、借用 Tensor View、资源声明、完成回调及可构建的 FP32 Host 测试 Provider。它是 BasicX 公共计算扩展接口，而不是另一套 Lumine 专用后端体系。

```bash
cd backend
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

开发者可以在此基础上探索 ROCm 等其他后端。通过一致性测试不等于已实现完整 GPU 模型兼容，也不代表发行应用已开放任意第三方插件加载。正式后端接入需要 Host 授权、设备资格及资源和质量验证。

### Community Transition Kit

保留此前无需闭源 BasicX Runtime 的社区过渡组件：

- [SM89 社区投影预览](standalone/packed-projection/community/README.md)：独立压缩投影算子，并非完整推理引擎。
- [SM120a 社区过渡套件](standalone/packed-projection/sm120a/README.md)：算子源码、权重校验、加载与迁移工具。
- [SM120a 独立回放程序](standalone/packed-projection/sm120a/runtime/README.md)：面向 MP3.5a 的单图参考运行器，无需 BasicX Runtime。
- [Windows 原生 ROCm 回放实验](standalone/windows-rocm-mp35b2/README.zh-CN.md) 支持在 RX 7800M（gfx1101）上用 MP3.5b2 混合 INT3 对本地图片进行离线推理。

这些组件具有独立依赖和适用范围，不自动兼容所有新 SPX 权重，也不保证达到完整 BasicX 的性能。

## 已知限制与反馈

Build 0B01 为技术预览。研发回放中的 128K 逻辑容量不等于可靠的 128K 语义召回；各平台实际服务的上下文策略不同。Linux 独立观察与实验性 Metal 服务可能出现重复或错误输出，Mac 服务尤其慢，不应用于自动控制。当前未完成通用闭环游戏能力或实时性验证。

请仅捕获有权处理的窗口及数据，依赖动作前进行检查，避免上传私人或敏感信息。

如遇问题，请先检查硬件架构、系统、驱动、磁盘空间、发行版本、运行组件和模型准备情况。在 [GitHub Issues](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues) 中附上 Build 编号、硬件及驱动、任务、观察分辨率及有关日志；移除私人路径、凭据和敏感画面。

## 许可证、致谢与贡献

| 组件 | 许可证 |
| --- | --- |
| 公开衍生权重、桌面适配源码及公共 SDK 接口头 | Apache-2.0 |
| Backend SDK 接口头、示例及一致性测试工具 | Apache-2.0 |
| 指定的 BasicX 技术预览二进制 | [SCL-TP 1.0](licenses/SCL-TP-1.0.txt) |
| 社区算子与独立运行器源码 | AGPL v3，适用时提供独立商业许可选项 |

BasicX 技术预览版二进制允许按协议免费使用、评估、集成与再分发，须保留相应许可证与署名 **Powered by BasicX, Stellaria Studio**。适用的正式 SDK 计划按协议所述采用 AGPL v3 / SCL 双许可；商业许可不限制 AGPL 权利。

本项目基于 [Lumine Research 的 Lumine 2](https://huggingface.co/LumineResearch/Lumine2)。上游模型、代码与第三方组件遵循各自许可证。SPX 衍生模型由 Stellaria Studio 独立封装，不代表上游认可。详情见 [NOTICE.md](NOTICE.md) 与 [SDK-BINARY-NOTICE.md](SDK-BINARY-NOTICE.md)。

欢迎社区贡献与跨平台研究：[贡献指南](CONTRIBUTING.md) · [Stellaria CLA](CLA.md) · [SCL/CLA 说明](https://stellaria-studio.com/license.html)。

---

**Stellaria Compute · Stellaria Studio**

Dream. Build. Become.

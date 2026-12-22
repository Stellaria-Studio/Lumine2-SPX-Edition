# Lumine 2 SPX Edition

**Powered by BasicX 1 UltraFast · SPX 3**

让交互式多模态智能走向消费级硬件。

Lumine 2 SPX Edition 是 Stellaria Studio 基于 [Lumine Research 的 Lumine 2](https://github.com/LumineResearch/Lumine2) 开发的独立适配项目，集成面向硬件的混合精度优化、交互式桌面客户端、独立推理服务与可扩展计算后端。

[**下载 Windows 0B02**](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip) · [全部发行版](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases) · [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [SDK](#开发者生态) · [性能评测](BENCHMARKS.md) · [English](README.md)

| 模型参数量 | SPX MP3.5b1 / b2 模型文件 | 平均打包权重位宽 |
| :---: | :---: | :---: |
| **9.65B** | **各约 4.23 GB** | **3.4842 bit/weight** |

## 最新动态

**[Windows 0B02](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B02) · 玩家预发行。** 修复内置 Python 启动问题，支持分游戏保存系统提示词、独立日志和组件修复。请完整解压至新目录，沿用现有模型缓存。[新手引导](PLAYER.md)

**2026-12-13 — [Build 0B01](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · 技术预览版。** 带来两款 SPX MP 模型、优化后的 Blackwell 推理、支持可选官方权重的 Ada Linux Server、实验性 Apple Silicon 支持与局域网配对部署。桌面版 **0B01.3** 在各设备上均可下载四款模型，并支持连续配对控制。

[BasicX SDK 0B01-dev5 开发者预览版](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5) 在 Windows 和 Linux 上开放整模型后端开发，并在 macOS 上提供计算图和算子工具。

## 产品特性

- **Desktop Client** — 捕获游戏窗口、提交任务、查看动作与思考状态，在受支持的会话中进行本地控制。
- **BasicX Server** — 将推理服务与客户端分离部署，支持统一的 HTTP 接口与私有局域网配对。
- **SPX Mixed Precision** — 根据不同 GPU 架构优化紧凑的混合精度模型表示。
- **开发者生态** — 将观察与动作能力集成至自己的应用，也可以为 BasicX 开发新的计算后端。

## 核心技术

**SPX Mixed Precision（MP）** 是 BasicX 面向目标驱动的混合精度技术，综合考虑模型能力、数值敏感度、硬件特性、执行代价与内存预算，而不是采用统一的量化编码。0B01 权重由原始检查点经激活校准得到；MP3.5 表示近似平均打包权重位宽，并非固定的算术格式。

**BasicX Hybrid（Native-First）** 在统一优化与资源管理策略下结合 SPX Native 与成熟 Provider。Active SOF、SPX 3 与 UES 为数据复用、执行和调度提供架构基础，目标是端到端效率，而非追求自研算子占比。当前 Linux Server 也支持由 Hybrid 执行官方原始权重。

[量化与模型质量](QUANTIZATION-QUALITY.md) · [MP3.5a 历史评估](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/5931028d77eca82b611410b705e92c0665ed748d/QUANTIZATION-QUALITY.md) · [Model Card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition)

## 性能表现

Build 0B01 及其研发 Runtime 的代表性实测：

| 设备 / 模型 | 测试场景 | 端到端 P50 | Decode |
| --- | --- | ---: | ---: |
| RTX 4090 · MP3.5b2 | Linux 发行版 HTTP 服务 · 720p，916 输入 / 20 输出 Token | **438.12 ms** | — |
| RTX 4090 · MP3.5b2 | 发行 Runtime · 合成 128K 回放，干净安装 | **537.62 ms** | 106.73 tok/s |
| RTX 5070 · MP3.5b1 + Draft Overlay | 研发回放 · 720p，合成 128K 历史 | **411.46 ms** | 136.65 tok/s |

RTX 5070 回放实测显存采样峰值为 6.48 GB。另一次 RTX 4090 匹配的官方权重回放中，BasicX Hybrid 将端到端 P50 从 587.31 ms 降至 484.39 ms（**降低 17.5%**），该轮 Prefill 与 Decode 分阶段速度略低于 Stock。

HTTP 数据为热态独立图像请求。合成回放采用选择性历史读取，不包含启动与前缀恢复时间，测试负载与设备竞争情况不同。以上为推理性能，非实机游戏延迟或已验证的 128K 语义召回能力。

[查看完整性能报告、冷启动与复测数据 →](BENCHMARKS.md)

## 模型与硬件支持

| 模型 | 定位 | 发行配置 |
| --- | --- | --- |
| [SPX MP3.5b1](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b1.spx) | 面向 Blackwell FP4 的混合精度 | Windows SM120 |
| [SPX MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP3.5b2.spx) | 面向 INT3，同时采用 FP4、NF3 与 BF16 | Linux SM89、实验性 Metal |
| [SPX MP3.5a](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/blob/main/Lumine2-SPX-MP-3.5a.zip) | 旧版模型与社区兼容 | 早期客户端 / 缓存 |
| [Official Lumine 2](https://huggingface.co/LumineResearch/Lumine2) | 上游原始权重 | Linux Hybrid |

| 平台 | Build 0B01 支持情况 |
| --- | --- |
| Windows x64 · NVIDIA SM120 / SM120a | 桌面客户端及 Server；RTX 5070 12 GB 参考设备 |
| Linux x86-64 · NVIDIA SM89 | Server 技术预览；RTX 4090 实测 |
| macOS arm64 · Apple Silicon | 实验性 Server；M4 Pro 48 GB 实测，仅单图联调 |
| Windows SM89 / NVIDIA SM86 | 暂无受支持的发行 Runtime |
| AMD ROCm / 其他后端 | 开发者 SDK；暂无 AMD 本地推理发行后端 |

Windows 模型管理器可下载上述模型，但普通本地推理需要受支持的模型及匹配的 Runtime。.spx 为 BasicX 实验性模型容器，需要兼容读取器，不能直接作为 GGUF 或 Transformers 权重加载。模型文件大小不等于总显存占用。

Linux 独立图像服务可能出现错误或重复输出；Metal 仍为实验功能，不得用于自动输入控制。跨游戏可靠性与实时交互仍在研发，请参阅各平台文档了解具体要求及实测设备。

## 下载

| 发行组件 | 下载 | 使用文档 |
| --- | --- | --- |
| Windows x64 桌面客户端 **0B02** | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B02/Lumine2-SPX-Edition-0B02-Windows-x64.zip.sha256) | [Windows](WINDOWS.md) |
| Windows x64 Server | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Windows-x64.zip) | [Windows](WINDOWS.md) |
| Linux x86-64 Server | [TAR.GZ](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz.sha256) | [Linux](LINUX.md) |
| macOS arm64 Server（实验性） | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-Server-macOS-arm64.zip) | [Metal](METAL.md) |
| Integration SDK | [ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-for-Lumine2-0B01-SDK.zip) | [SDK](sdk/README.md) |
| BasicX SDK 开发者预览版 | [0B01-dev5 ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/sdk-0B01-dev5/BasicX-SDK-0B01-dev5.zip) · [SHA-256](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/sdk-0B01-dev5/BasicX-SDK-0B01-dev5.zip.sha256) | [后端开发](sdk/developer/MODEL.md) |

请按对应的校验文件或 [Build 0B01 SHA256SUMS](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/SHA256SUMS.txt) 校验发行包。模型与配套 Runtime 资产单独准备。

## 快速开始

**桌面客户端（Windows）：** 完整解压 ZIP，保留 Runtime 与 Assets 结构。启动 `Lumine 2 SPX Edition.exe`，在受支持的 Windows GPU 上选择「本机推理」与 MP3.5b1，等待模型管理器准备依赖。选择有权控制的游戏窗口并提交任务，按 **F10** 暂停或恢复。[Windows 安装指南](WINDOWS.md)

**独立 Server：** 根据推理设备启动对应的服务包：

| 平台 | 启动命令 |
| --- | --- |
| Windows | `Start-BasicX-Inference.cmd --model MP3.5b1` |
| Linux | `./Start.sh`（MP3.5b2）或 `./Start.sh --model official` |
| macOS（实验性） | `./Start.command` |

等待 `http://127.0.0.1:8765/health` 就绪后，在 [SDK 示例目录](sdk/README.md) 执行 `python observe.py frame.png` 体验推理。

**局域网配对：** 桌面版 0B02 配合 Windows b1 Server 或 Linux b2 的 `--rolling` 模式，支持连续配对控制与动作反馈。由服务端执行模型，客户端捕获获准窗口并在本机执行经校验的动作。按照 [Windows](WINDOWS.md) 或 [Linux](LINUX.md) 指南建立可信配对，不要将无认证的回环 HTTP 服务暴露到网络。

## 开发者生态

| 接口 | 使用方向 |
| --- | --- |
| [Live SDK](SDK.md) | Windows 原生窗口捕获、任务会话与输入控制 |
| [Inference SDK](INFERENCE-SDK.md) · [Python / HTTP](sdk/README.md) | 为自行管理观察与动作的应用集成推理 |
| [BasicX SDK 开发者预览版](sdk/developer/MODEL.md) | Windows / Linux 注册后端并运行原始 SPX MP3.5b1/b2；macOS 计算图与算子工具 |
| [Windows 客户端后端联调](WINDOWS.md#windows-客户端后端联调--backend-test) | 使用匹配 SDK 与显式信任模块进行独立单帧联调 |
| [旧版 Backend SDK](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/download/0B01/BasicX-Backend-SDK.zip) · [ABI 文档](backend/README.md) | ABI 1 参考与一致性测试 |
| [社区 SM89](standalone/packed-projection/community/README.md) · [SM120a 工具套件](standalone/packed-projection/sm120a/README.md) · [独立回放](standalone/packed-projection/sm120a/runtime/README.md) | 开放投影算子、模型校验及 MP3.5a 迁移与参考工具 |

开发模块以用户权限运行原生代码，加载前须进行代码审查并显式信任；注册并不等于通过生产后端验证。公开适配层与 SDK 接口使用 BasicX Runtime，本仓库不包含完整闭源运行时实现。

## 许可证、致谢与反馈

公开衍生权重、公开适配源码及 SDK 接口头采用 Apache-2.0。指定 BasicX 技术预览二进制采用 [SCL-TP 1.0](licenses/SCL-TP-1.0.txt)，允许按协议免费使用、评估、集成与再分发，保留署名 **Powered by BasicX, Stellaria Studio**。社区算子及独立运行器源码采用 AGPL v3（适用时提供商业许可选项）。

本项目基于 [Lumine Research 的 Lumine 2](https://huggingface.co/LumineResearch/Lumine2)，由 Stellaria Studio 独立完成 SPX 转换与封装；上游与第三方组件遵循各自许可证。

[许可证声明](NOTICE.md) · [SDK 二进制声明](SDK-BINARY-NOTICE.md) · [贡献指南](CONTRIBUTING.md) · [Stellaria CLA](CLA.md) · [反馈问题](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/issues)

---

**Stellaria Compute · Stellaria Studio**

Dream. Build. Become.

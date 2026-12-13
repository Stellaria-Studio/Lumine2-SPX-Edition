# Lumine 2 SPX Edition · 0B01 技术预览

由 BasicX 1 UltraFast · SPX 3 驱动。桌面客户端、服务器、权重和运行组件分别更新。

[下载与校验](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01) · [权重](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · [实测口径](BENCHMARKS.md) · [量化质量](QUANTIZATION-QUALITY.md) · [English](README.md)

> **Metal 服务可能出现异常，效率无法满足实时需求。** M4 Pro 的两张测试图都出现了重复输出。两次独立的 720p 请求各生成 20 个 token，分别耗时 24.10 秒和 21.00 秒。仅建议用于接口联调，不应将输出用于键鼠控制。

## 选择版本

| 设备 | 推荐入口 | 支持范围 |
|---|---|---|
| RTX 5070 · Windows x64 | 桌面版或独立 Server，MP3.5b1 | 本机捕获、推理和输入。配套运行包包含两个校准过的 Draft 张量。 |
| 无本地模型的 Windows 设备 | 桌面版，选择 LAN | 向已配对服务器提交单帧并显示结果。客户端无需下载权重。 |
| M4 Pro · 实测 macOS 27.2.1 | 实验版 Server，MP3.5b2 | 单次 8,192 个位置，独立请求，不保留滚动历史。M5 只有研发数据。 |
| RTX 4090 · SM89 | [Linux x86-64 Server](LINUX.md)，默认 MP3.5b2 | 可切换官方权重的 BasicX Hybrid。尚未提供 Windows SM89 运行包。SM86 也未通过真机验证。 |
| ROCm 等其他平台 | Backend SDK | 供开发后端，应用暂不加载第三方插件。 |

## 快速开始

1. 先按 SHA256SUMS.txt 校验下载，解压到可写目录。保留所有子目录。Windows 与 Mac 服务器自带 Python 环境。Linux 包单独提供 SHA-256 校验文件，首次启动会安装运行环境。
2. Windows 打开桌面程序，选择「本机推理」和 MP3.5b1。首次联网下载运行组件与模型，旧用户可以选择 MP3.5a 复用缓存。选取有权控制的窗口，F10 暂停或恢复。
3. 独立服务运行 `Start-BasicX-Inference.cmd` 或 Mac 的 `Start.command`。首次根据服务端设备选择兼容权重。通过本机 8765 端口的 `/health` 检查状态。Mac 包未经过 Apple 公证。
4. [Linux 服务器](LINUX.md)运行 `./Start.sh`，4090 默认选用 b2 的 adaD67 配置。使用 `./Start.sh --model official` 切换到官方权重。实测数据和限制见[回放与服务测试](BENCHMARKS.md)。
5. 局域网请按 [Windows](WINDOWS.md)、[Linux](LINUX.md) 或 [Metal](METAL.md) 说明在服务器上创建证书。仅将对应客户端目录经安全渠道传给使用者，并独立核对 CA 指纹。选择「连接」导入 client.json。发现服务不会自动授权。每次提交都重新检查会话，断线后不会重放旧帧。预览结果不会触发键鼠动作。

## 模型、性能与限制

SPX MP 根据模型质量、设备能力、执行时间和资源预算搜索混合精度方案。b1 更侧重 Blackwell FP4，b2 提高规则 INT3 的比例。两者的张量负载均约 3.4842 bpw。Linux 官方权重模式从上游下载并逐文件校验，使用 BasicX Hybrid 和 SASH Provider。

4090 在其他任务负载较低时，全新 Linux 环境的 b2 服务通过本机 HTTP 提交 720p 图片，916 个输入 token、20 个输出 token，预热后 20 次请求的 P50 为 **438.12 ms**，P95 为 448.89 ms，服务就绪后首个请求为 3,244.25 ms。另一次使用 130,165 个合成历史 token 的 128K 回放中，P50 为 **537.62 ms**。共享 GPU 下延迟会增加，详见[完整口径](BENCHMARKS.md)。

5070 研发回放的 Prefill 为 279.65 ms，Decode 为 136.65 tok/s。它使用合成历史、窗口选择和最多 20 个输出 token。真实服务的请求格式、输出长度和计时边界不同。128K 指研发回放的逻辑容量，不代表无损召回。没有完成真实游戏任务的闭环验收。

## 开发与授权

[集成 SDK](sdk/README.md) 提供示例请求。后端开发参阅 [注册规范](backend/README.md)。请只捕获有权处理的画面，避免发送敏感信息。公开适配器和衍生权重使用 Apache-2.0，BasicX 二进制使用 [SCL-TP-1.0](licenses/SCL-TP-1.0.txt)。感谢 [LumineResearch](https://huggingface.co/LumineResearch/Lumine2) 和各依赖项目。

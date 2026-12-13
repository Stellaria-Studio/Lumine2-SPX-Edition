# 在 Windows 上用原生 ROCm 回放 MP3.5b2

[English](README.md) · [简体中文](README.zh-CN.md)

准备一份系统提示词和一张或多张 1080p 截图，就能在本机运行 MP3.5b2。
推理结束后，打开 `results.json` 就能看到模型给出的动作、每帧耗时和 GPU 核验结果。
程序独立于 BasicX 运行，只读取你提供的图片，不截屏、不向游戏发键，也不开网络服务。

目前实测的环境是 **Windows x64、ROCm 10.2.0 和 AMD Radeon RX 7800M（`gfx1101`）**。
推理进程会核对 `ROCm0` 的显卡名称。这个实验不改变官方桌面客户端的硬件支持范围。

[构建推理程序](BUILD.zh-CN.md) · [查看实测结果](BENCHMARKS.zh-CN.md)

## 准备环境

在 Windows 命令提示符中进入本目录。实测使用 Python 3.11、NumPy 2.4.6 和 OpenCV 4.10.0。
无需模型或显卡即可运行 CPU 测试。

```bat
python -B -m unittest discover -v
```

要跑整模推理，先按[构建指南](BUILD.zh-CN.md)编译并配置运行库。
后续命令在同一窗口执行，这样就能沿用 `B2_OUT` 和 DLL 搜索路径。
回放前请关闭游戏。选用较短的本地路径，并为转换后的文件至少预留 7 GiB 空间。

```bat
set "DATA=C:\models\lumine"
set "RUNS=C:\scratch\lumine"
```

## 1. 准备输入文件

请按各自的使用条款获取下表所列版本。示例中的六个文件都放在 `%DATA%` 下。

| 文件 | 用途 |
|---|---|
| [`Lumine2-SPX-MP3.5b2.spx`](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/tree/ad34ca2ab5ab642b5c294f804f7277c4bb1f49b1) | 提供全部模型权重 |
| [`Lumine2-Q4_K_M.gguf` 和 `mmproj-Lumine2.gguf`](https://huggingface.co/AtomicChat/Lumine2-GGUF/tree/b2ed8680997b449d3e298bf0fc06eb00b56c3432) | 只读取计算图形状、词表和配置 |
| `system.txt` | 填好任务目标的完整系统提示词，保存为 UTF-8 |
| `one.png` 和 `two.png` | 两张 1920×1080 的 8 位彩色图片，可以带透明通道 |

打开 [Lumine 2 系统提示词模板](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/server/sash/assets/default_prompt.txt)，把 `<thinking_mode>` 换成 `Instant`，
把 `<instruction>` 换成任务目标。保存整份模板，无需添加对话标签或图片占位符。
文本前缀最多容纳 1,024 个 token。实测时，单独写一句指令可能拿不到完整输出。
把 `请等待，不要进行任何操作。` 填进模板后，单图测试收到了动作结束标记。

## 2. 转换模型

同一套权重只需转换一次。输出目录应当为空或尚未创建。

```bat
python -B convert.py --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx" --templates "%DATA%" --output "%RUNS%\model"
```

转换器会校验 SPX 文件和各分段的摘要、张量形状及词元编号。
转换器只读取并校验两个 GGUF 文件的头部，语言模型取前 10,966,176 字节，视觉模型取前 19,456 字节。
转换完成后，模型目录里会生成 `language.b2pack`、`vision.gguf` 和 `conversion.json`。

**请只用本实验的专用 HIP 插件加载 `language.b2pack`。** 文件借用了 ggml 的分块大小来分配存储空间，
实际写入的是 SPX 编码数据。通用 Q3、Q4、Q5 内核会误读这些字节，即便输出看起来合理，计算结果也可能有误。

## 3. 回放图片，查看结果

每次回放都要指定一个尚未创建的输出目录。

```bat
python -B replay.py --runtime "%B2_OUT%\bin" --model "%RUNS%\model" --system "%DATA%\system.txt" --image "%DATA%\one.png" "%DATA%\two.png" --output "%RUNS%\trial"
```

打开 `%RUNS%\trial\results.json`，先看以下字段。

| 字段 | 含义 |
|---|---|
| `startup_ms` | 从启动推理进程到就绪的时间，每个进程只计一次 |
| `frames[].wall_ms` | 从提交准备好的请求到收到完整响应的耗时。进程启动和图像预处理单独计时。 |
| `frames[].cache_n` | 本帧复用的文本 token 数。首帧为零。 |
| `frames[].action_end` | 模型是否给出动作结束标记。动作是否符合任务目标，还要看 `content` 和 `tokens`。 |
| `dispatch` | 已核验的 GPU 压缩矩阵运算数量，以及其中使用 INT3 的数量 |

OpenCV 先把每张图缩放到 1280×720，再编码成 JPEG。推理时，880 行图像数据和 7 行文本一起处理。
只有完全一致的文本前缀可以复用，上一帧的图片和动作不会带入下一帧。
加上 `--no-cache` 可以逐帧重算前缀。加上 `--stream-vision` 则会按帧分批传输 96 个视觉矩阵，并核验传输次数和字节数。

## 4. 单独抽查计算结果

要用 CPU 复算部分投影结果，先在独立的一轮回放中保存投影的输入和输出。
保存样本会增加耗时，测延迟时请去掉 `--audit`。

```bat
python -B replay.py --runtime "%B2_OUT%\bin" --model "%RUNS%\model" --system "%DATA%\system.txt" --image "%DATA%\one.png" --output "%RUNS%\audit" --audit
python -B audit.py "%RUNS%\audit" --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx"
```

抽检报告保存在 `%RUNS%\audit\audit.json`。请把输出目录留在本机。
其中的 `server.log` 可能含有提示词，目录中还会保存模型动作和抽检用的激活数据。

## 实现与来源

语言模型的 32 个主干层和输出层使用六种压缩格式，包括 INT3、分组大小为 32 或 64 的 NF3、MXFP4、NVFP4 和 MXFP4_W3。
输入词嵌入和视觉矩阵会展开为 BF16。转换文件保留了 MTP 辅助权重，推理时关闭了多 token 预测。
程序会核对模型在 GPU 上的加载情况，以及 197 个矩阵乘法（GEMM）和 201 个矩阵向量乘法（GEMV）所用的编码。

这项独立移植由 OpenAI Codex 辅助开发。构建脚本会在本地副本上修改 [llama.cpp b13056](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac)（MIT）。
图像预处理沿用 [Lumine 2 客户端](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/client/lumine2_client/model/inference.py#L130-L156)（Apache-2.0）的做法。
模型、SDK 二进制文件、第三方库、提示词和游戏截图均需自行准备。
详见[版权声明](../../NOTICE.md)和[贡献指南](../../CONTRIBUTING.md)。

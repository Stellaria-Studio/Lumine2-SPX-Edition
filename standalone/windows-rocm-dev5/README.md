# Windows ROCm · MP3.5b2 / BasicX dev5

A community integration for the **original mixed INT3 SPX** on Windows x64. Tested on one Radeon RX 7800M (gfx1101). One task owns a registered dev5 session, a text prefix and replayable HIP graphs. Every request encodes the newly supplied pixels. The bundled host reads files and prints complete actions. It sends no input. [中文实测与方法](REPORT.zh-CN.md) · [Download developer bundle and model](https://github.com/jiyounohanteisen/Lumine2-SPX-Edition/releases/tag/mp35b2-dev5-rocm-gfx1101-v2) · [Notices](NOTICE.md)

## 开发者复现

需要 Windows x64、支持该 GPU 的驱动、PowerShell 7、uv 和可用的 NTFS 目录。选短路径，例如 `D:\spxdev`。首轮从零搭建需要较多下载空间，AMD Nightly 的可用性取决于上游是否保留该构建。不要把文件覆盖进官方客户端。

1. 下载并校验 [开发包](https://github.com/jiyounohanteisen/Lumine2-SPX-Edition/releases/download/mp35b2-dev5-rocm-gfx1101-v2/SPX-dev5-ROCm-gfx1101-v2.zip) 和 [SHA256SUMS](https://github.com/jiyounohanteisen/Lumine2-SPX-Edition/releases/download/mp35b2-dev5-rocm-gfx1101-v2/SHA256SUMS)。解压后在根目录运行以下命令。另行获取官方 [BasicX-SDK-0B01-dev5.zip](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5)，由脚本核对摘要。开发包带两枚本项目编译的 DLL。Git 源码树只含源码。
2. 在新目录安装独立 Python 3.13 宿主与 GPU 环境。脚本使用 `uv` 的本地虚拟环境，固定 Windows ROCm 10.3.0a20261203 和 PyTorch 2.15.0。不改全局 PATH。注册在本目录完成。
3. 已有同摘要的原始 SPX 时，直接放入 `models/mp35b2/Lumine2-SPX-MP3.5b2.spx`，跳过还原。否则脚本下载缺少的分卷并逐卷校验，最终核对整个 SPX。若已下载 16 卷，改用 `restore_model.py --parts .\parts --offline`。分卷与合并文件共需约 8.46 GB。已存在的目标文件不会被覆盖。

```powershell
.\bootstrap.ps1 -SdkZip ..\BasicX-SDK-0B01-dev5.zip
$py = '.\host\Scripts\python.exe'
& $py -I -B -X utf8 restore_model.py
& $py -I -B -X utf8 configure.py
& $py -I -B -X utf8 client.py --goal "将鼠标移到前往按钮" --rounds 4 .\a.png .\b.png .\c.png
```

请用自己的三张 1920×1080 BGR 或 BGRA 图片替换示例路径。CLI 每次启动单个任务，输出 JSON 行。首行 `process_to_ready_ms` 包含子进程和建图。逐帧 `request_ms` 包含宿主缩放、JPEG、进程通信、推理与返回。`model_ms` 从工作进程接收 JPEG 后计时。文件读取和游戏捕获另计。处理器收到 1280×720 JPEG 后按 1280×704，880 个视觉 token 计算。

## Host integration

```python
# Run in the host venv from this directory.
import sys
from pathlib import Path
from tempfile import mkdtemp

sys.path.insert(0, str(Path("spx_b2").resolve()))
from dev5_engine import session

def predict_task(goal, observations):
    with session(Path(mkdtemp())) as worker:
        worker.start(goal)  # prepare first, then request a fresh observation
        for frame in observations:
            row = worker.predict(frame)
            if not row["ended"]:
                raise RuntimeError("Incomplete action")
            yield row["action"]
```

The host owns capture, cancellation, UI and input policy. Use one session per objective and request observations lazily. The client bridge in `spx_b2/dev5_engine.py` uses a private pipe. The GPU subprocess reads a JSON string line, then repeated little-endian uint32 JPEG lengths and bytes. It writes one ready record and one JSON result per frame. A new goal starts a new process. GPU 0 must be gfx1101 for these objects. This test path uses one current frame with a fixed objective, without a rolling observation or action history.

[0B01.3 调用差异](integration/local-0B01.3.diff) 列出本机现有 ROCm 桥接层中主窗口、任务和加载器的实际修改。该差异以先前的社区桥接层为基础，不能直接应用到官方发行版。开发者可直接使用上方独立接口接入自己的任务循环。未分发官方 EXE、SDK 私有组件、管理员控制端、游戏图像或任务记录。

## Rebuild

Use the x64 VS 2022 developer prompt after preparing the SDK and Nightly venv. Supply a separate ROCm 10.2.0 developer package with rocWMMA 2.2.2. `profile.cu` is the generated mixed adapter source. `owned18.hip` includes the standalone dispatch and variant kernels. Both compile for gfx1101 at `-O2`.

```powershell
.\host\Scripts\python.exe -I -B -X utf8 rebuild.py --stable-devel D:\rocm102\_rocm_sdk_devel
```

The compiler writes only under `results/rebuild/`. Inspect the two digests before copying `profile/profile.dll` to `results/dev5-gpu/n103/mixed/` and `owned/owned.dll` to `results/dev5-gpu/owned18/` in a fresh tree. Confirm and review any difference against `spx_b2/fast_runtime.py` before updating a local trust pin. Run `configure.py` after the DLLs are in place. Re-register after moving a deployment. Keep the exact SDK revision. The runtime identifies the code object by architecture. No other device or driver combination has been validated.

Powered by BasicX, Stellaria Studio. AI-assisted development with OpenAI GPT / Codex.

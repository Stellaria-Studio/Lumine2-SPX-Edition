# BasicX for Lumine 2 · 0B01 Linux Server

**中文**　Linux x86-64 技术预览，实测环境为 Ubuntu 22.04、RTX 4090、驱动 595.58.03。默认使用 MP3.5b2 的 adaD67 执行配置，官方原始权重使用 BasicX Hybrid。选择一个模式启动即可。服务器包不含权重，首次会按固定版本下载并校验。无需替换已有模型缓存。

**English**　Linux x86-64 technical preview. Tested on Ubuntu 22.04 with an RTX 4090 and driver 595.58.03. Use one visible SM89 GPU. The default is MP3.5b2 with the adaD67 execution profile. Original upstream weights use BasicX Hybrid with the SASH Provider. Weights are downloaded separately and verified against pinned revisions.

## 安装与启动 · Install and run

Use a CUDA 13 capable driver, nvidia-smi, bash, curl, unzip, flock, GNU coreutils, gcc and a writable home directory. Allow space for a multi-GB runtime, its installation cache and the selected model. Download the archive and its adjacent checksum from [Build 0B01](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/0B01).

```sh
sha256sum -c BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz.sha256
tar -xzf BasicX-for-Lumine2-0B01-Server-Linux-x86_64.tar.gz
cd BasicX-0B01-Linux
./Start.sh --verify
./Start.sh --list-models
./Start.sh
```

首次启动需要网络，自动安装独立的 Python 3.12 与依赖。若已按 requirements.lock 配好环境，可将 BASICX_PYTHON 设为解释器的绝对路径。模型缓存默认位于 ~/Stellaria/Lumine2 SPX Edition/Models。停止当前服务后再切换模型。下列命令按需单独运行。

First launch installs an isolated CPython 3.12 and hash-locked dependencies in the user cache. To use a prepared environment instead, set BASICX_PYTHON to the absolute path of its Python 3.12 executable. Use Ctrl+C before starting another mode. Run the following commands separately.

| Mode | Command | GPU admission |
|---|---|---:|
| 默认混合精度 · [MP3.5b2](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) · 4.23 GB | `./Start.sh` | 11,008 MiB |
| 官方权重 · [Original](https://huggingface.co/LumineResearch/Lumine2) · 19.33 GB | `./Start.sh --model official` | 12,288 MiB |
| 已下载文件 · Cached SPX | `./Start.sh --model-file /path/to/Lumine2-SPX-MP3.5b2.spx` | 11,008 MiB |
| 已下载目录 · Cached official checkpoint | `./Start.sh --model official --model-file /path/to/Lumine2` | 12,288 MiB |
| 只下载并校验 · Download and verify | `./Start.sh --model official --download-only` | — |
| 连续动作 · Rolling action sessions | `./Start.sh --rolling` | 11,008 MiB |

The embedded BasicX Server handles local admission. On an existing managed node the operator can pass `--resident-data /path/to/owner/data --resident-port 37977` to join its queue. Keep this path and all credentials private. Admission figures are reservations, not measured peaks.

### 下载速度与依赖 · Dependency downloads

如果访问 PyPI 较慢，可以指定可信镜像，例如 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./Start.sh`。安装过程仍核验锁定版本与文件哈希。镜像仅影响运行依赖，权重仍从模型仓库获取。

A trusted mirror can be selected with UV_DEFAULT_INDEX when the default Python package index is slow. The hash lock still applies. This setting does not redirect model downloads, the pinned uv installer or CPython.

## 单帧请求 · Independent observations

默认端口 8765，仅监听本机。服务就绪后，另开终端提交一张 1280×720 PNG。默认的两种权重均按独立请求执行，不跨请求保留视觉历史。切换到 b2 的 --rolling 才会使用连续动作路径，速度不同。长上下文回放结果不能用作网络延迟承诺。

After the ready message, use another shell in this directory. Both default modes accept one 1280×720 image with a system prompt, up to 65 output tokens, no streaming or action feedback. The text prefix may be reused. Frames do not accumulate across independent requests. The separate b2 rolling path has different performance. The 131,072-position model capacity does not remove the HTTP prompt limit.

```sh
curl -fsS http://127.0.0.1:8765/health
python3 observe.py /path/to/frame.png --tokens 20
```

## 局域网配对 · Private LAN pairing

仅在受信任的私网使用。用服务器实际的私网 IPv4 地址替换示例地址。仅向授权客户端安全传送 client-01 目录。保留 server 目录和私钥，切勿公开上传。不要转发明文 HTTP 端口。

Use the server's private IPv4 address and an unused directory. Transfer only client-01 securely to one trusted client. Never publish the keys or forward the plain HTTP port. The default modes accept one paired client per instance. Remote preview does not inject input.

```sh
./Pair.sh create 192.168.1.20 "$HOME/lumine-pair"
# Continuous control from desktop 0B01.2 · 连续动作与回执
./Start.sh --rolling --paired-endpoint "$HOME/lumine-pair/server/server.json"
# In another terminal or on the paired machine
./Pair.sh check "$HOME/lumine-pair/client-01/client.json" --frame /path/to/frame.png
```

See [measurements and scope](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/blob/main/BENCHMARKS.md). Technical preview only. Repetitive responses are possible. BasicX binaries are distributed under SCL-TP 1.0. See licenses/ for SASH and third-party notices. Model terms apply separately.

Powered by BasicX, Stellaria Studio. The supplied SASH, Lumine client and prompt files originate from [Lumine Research](https://github.com/LumineResearch/Lumine2) under Apache 2.0. See licenses/SASH.txt and SDK-BINARY-NOTICE.md. Separately installed libraries retain their own terms.


**Test scope / 实测范围**  4090 Linux → 5070 Windows returned six official-weight replies at 720p to an isolated input receiver. Our relayed connection took 11.7–20.9 s per turn. Use a low-latency LAN. The client drops late actions at the default 2.4 s deadline. The standalone official-weight endpoint has no cross-request history. 此次跨机测试使用隔离输入接收器，未控制真实游戏。中继连接下 6 次动作均会超时，请使用低延迟局域网。官方权重独立服务不保留跨请求历史。

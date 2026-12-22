# Lumine 2 SPX Edition · Windows x64 (desktop 0B02, server 0B01)

Powered by BasicX, Stellaria Studio

[Player setup and recovery · 新手引导与修复](PLAYER.md)

Extract into a **new directory**. The desktop uses its own Python 3.13. Do not copy Runtime from another version. Run `"Lumine 2 SPX Edition.exe" --verify` for an offline check or `--repair` to select the original ZIP. Use Connection → Check and repair files for local GPU components. Existing models stay cached. Confirm the model when switching installation directories.

Production local inference requires a supported GeForce RTX 5070 on Windows x64. The first launch needs internet for pinned GPU dependencies and the model. Reserve 16 GB of free disk. Extract the entire directory to a short writable path. Leave Runtime/include and Runtime/libs intact. The smaller Server archive intentionally has no desktop or capture component.

- **Model downloads (desktop 0B02)**. Select 模型 and choose MP3.5b2, MP3.5b1, the official weights or MP3.5a. AMD users get a b2 download recommendation. 仅下载 verifies the files without changing the active model. 打开目录 opens the cache. The desktop folder also provides `Start-BasicX-Inference.cmd --model MP3.5b2 --download-only`. Allow an additional 20 GB for the official weights. Downloads stay on this PC. AMD users can use a paired server for inference.
- **Local**. In the desktop archive run Lumine 2 SPX Edition.exe. Choose 本机推理 and MP3.5b1. Use the model menu to return to a verified MP3.5a cache. Choose a window you are allowed to control. F10 pauses or resumes. Stop capture before switching models. Do not send passwords, personal data or sensitive screens.
- **Server**. Open Command Prompt in the extracted folder. Run `Start-BasicX-Inference.cmd --list-models`. Start the first session with `Start-BasicX-Inference.cmd --model MP3.5b1`. Later launches reuse the selection. Wait for HTTP 200 at http://127.0.0.1:8765/health before submitting any images. Control-C stops the foreground server. Close competing GPU applications if admission fails. Do not expose loopback HTTP on the network.
- **Paired LAN**. Use your server's private IPv4 address in place of the example. Run `Pair.cmd create 192.168.1.20 "%USERPROFILE%\LuminePair"`, then `Start-BasicX-Inference.cmd --model MP3.5b1 --paired-endpoint "%USERPROFILE%\LuminePair\server\server.json" --announce Studio-Windows`. Privately transfer only client-01 to the device that will send observations. Compare its ca.pem SHA-256 with the digest printed on the server using an independent trusted channel. Protect the key. Pairings expire in 90 days. Recreate the pairing and restart the server to revoke a lost device. No CA private key is stored.
**Desktop 0B02** supports continuous paired control. Use a Windows b1 server or Linux b2 with `--rolling` for action feedback and history. Open 连接, import the assigned client.json, select an authorized window and click 开始远程操作. Confirm the target and enter a task in the overlay. The client sends window observations and executes validated actions locally. F10 pauses or resumes. Switching away interrupts input. Stop capture to end the session. For observation only, choose 连接 → 仅发送单帧预览. Never expose plain loopback HTTP.

**Test scope / 实测范围**  4090 Linux → 5070 Windows returned six official-weight replies at 720p to an isolated input receiver. Our relayed connection took 11.7–20.9 s per turn. Use a low-latency LAN. The client drops late actions at the default 2.4 s deadline. The standalone official-weight endpoint has no cross-request history. 此次跨机测试使用隔离输入接收器，未控制真实游戏。中继连接下 6 次动作均会超时，请使用低延迟局域网。官方权重独立服务不保留跨请求历史。

The first task resets the inference context for this pairing. Follow-up prompts use the same session on a rolling server. Sampling runs on the server. The local action deadline includes capture, transport and inference. Late or interrupted replies are discarded. After a connection failure start a new session. Do not use the experimental Metal server for live input. Use one pairing per client and keep the target in the foreground.
- **External clients**. See the SDK and its example. For authenticated health run `Pair.cmd check "C:\private\client-01\client.json"`. A new client needs its own pinned certificate. Never share the same private key across users.

This preview includes only the verified Windows SM120 pack. Model caches are separate. The standard Windows launcher cannot execute b2 or the official weights locally. A developer replay is not a live service guarantee.

## 中文

桌面版 0B02 请解压到新目录，保留原有模型缓存。打开「模型」可看到 MP3.5b2、MP3.5b1、官方权重和 MP3.5a。AMD 设备推荐下载 b2。「仅下载」会校验文件并保留当前模型，完成后点「打开目录」查看。官方权重建议另留 20 GB。AMD推理后端暂不支持，可使用局域网服务。下载不会自动传到服务器。

首次运行预留 16 GB 空间并联网。本机选择 MP3.5b1，旧版 MP3.5a 可复用。独立服务首次启动请使用上方带 `--model MP3.5b1` 的命令。局域网请通过独立安全渠道传输 client-01 并核对证书摘要，保留 server 目录在服务器上。

**桌面版 0B02 支持连续远程操作。** 推荐 Windows b1 服务或 Linux b2 的 `--rolling` 模式，以保留历史并接收执行反馈。打开「连接」导入配对文件，选中有权控制的窗口，点击「开始远程操作」，确认后在浮层输入任务。客户端持续发送窗口画面，在本机执行校验通过的键鼠动作。F10 暂停或恢复，失焦会中断输入。点击「结束捕获」停止。只想看输出可选「连接 → 仅发送单帧预览」。不要将明文回环 HTTP 服务暴露到网络。

每次新任务会话重置该配对的上下文。采样参数由服务端控制，动作时限包括采集、传输和推理。超时回复会被丢弃。断线后需重新开始，不会重放旧动作。Metal 仍是实验服务，可能异常，无法满足实时需求。

## Windows 客户端后端联调 / Backend test

普通启动 `Lumine 2 SPX Edition.exe` 不加载开发模块。**AMD推理后端暂不支持**。可继续下载和校验模型，或连接已配对的服务器。开发者可以在独立的客户端会话中试跑自己的后端。不会修改当前模型、启用生产权限或下载 NVIDIA 组件。

Use the **0B01.3 desktop ZIP** and the official, unmodified [BasicX SDK 0B01-dev5 ZIP](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5). Verify both ZIP digests and extract each to a new directory. The desktop checks the SDK manifest, CLI and Windows worker. Use the same x64 CPython 3.13 environment, account and `BASICX_DEVELOPER_HOME` used to register your backend. Follow the SDK's `MODEL.md` for device-specific PyTorch, Torchvision, dependencies and module registration. Only use reviewed native code. The worker runs with your account permissions, without a sandbox.

先按 SDK 的 `MODEL.md` 编译和注册后端。Windows HIP 需要与设备、Python 版本相匹配的 ROCm PyTorch 及驱动。开发者自行准备，尚未在 AMD 硬件上验证。已注册的后端直接使用原注册名、设备键、经审查的 DLL 摘要和原始 `.spx` 文件。使用同一个 Python 环境运行下列 PowerShell 命令，替换示例路径、摘要和预算。

```powershell
$client = 'C:\Lumine\Lumine 2 SPX Edition'
$sdk = 'C:\SDK\BasicX-SDK-0B01-dev5'
$model = 'C:\models\MP3.5b2.spx'
$reviewed = 'replace_with_reviewed_module_sha256'
python -I "$client\Start-Backend-Test.py" --sdk "$sdk" --model "$model" --backend myhip --device hip.0 --trust-sha256 $reviewed --budget-mib 7680 --context 4096 --steps 16 --prompt "Describe this frame"
```

如果单独注册了适配器，按注册顺序再加一次 `--trust-sha256` 传入适配器摘要。重新编译后请重新审查、注册并更新摘要。预算不得超过可用显存。可用 `--device host` 和已注册 CPU 模块对照，或用 `cuda.0` 测试已注册的 CUDA 后端。不要以管理员身份运行。

选择「选择图片」打开 PNG/JPEG，或选中获准捕获的窗口，点「单帧联调」。逐次确认后，客户端通过 SDK 的 `model run` 运行图文推理，显示输出、模块摘要、调用次数和含加载耗时。停止可点「取消联调」。权限、摘要、资源或算子不满足时显示错误，不切换到其他后端。普通客户端和 LAN 服务不接受开发模块。仅限单帧验证，不会执行动作、保留跨请求历史或更改默认设备。关闭联调窗口即可退出。

For separate device adapters repeat `--trust-sha256` in registration order. Use 选择图片 for a PNG/JPEG or 单帧联调 for a window you have permission to capture. Confirm each request. Results include generated text, the artifact digest, operator call count and time including model loading. Errors are reported without rerouting. 取消联调 cancels the request. Each test runs a fresh registered model worker. This mode does not inject input, grant production eligibility or retain session history. AMD hardware remains unqualified.

## Development source · 0B02 / 开发中

The published 0B01 binaries keep their original interface. The new desktop needs a matching BasicX service bundle for local inference checks and game profile forwarding. Replacing Python files in an installed release is unsupported.

1. Choose English or 简体中文 and review the detected device. Select local inference, import a trusted LAN pairing, or use developer preview for a single frame.
2. In Models, select a catalog download or import a matching .spx file. Keep enough room for a verified copy. A download-only choice leaves the active model unchanged. Experimental v3 files are outside the release catalog.
3. For local execution wait for the no-input observation check. Select your window, open Game profile, and describe its controls and objective. A UTF-8 TXT file can supply instructions. The controls are hints for inference. They do not remap the keyboard. For a paired session the server receives the profile, task and frames.
4. Confirm the target before starting. F10 pauses by default. Use Settings to change the shortcut, opacity and size. Open task entry with Ctrl+Shift+Enter to drag the overlay by its header. Use the separate log window to hide or fold the overlay and export diagnostics. Review logs for personal information before sharing.

已发布的 0B01 保持原界面。新版需要配套的 BasicX 服务包，请勿覆盖旧版文件。首次启动选择语言并检查设备。本机可从目录下载或导入匹配的 .spx 文件，标注“仅下载”的选项会保留当前模型。实验版 v3 尚未进入发行目录。局域网模式请使用可信服务器的配对文件。

本机推理自检不会发送游戏输入。选择窗口后，在游戏配置中填写目标和操作说明，或导入 UTF-8 TXT。按键说明供模型参考，不会改写系统键位。远程模式会向配对服务器发送配置、任务和画面。确认窗口后开始，默认 F10 暂停。设置中可调整快捷键、透明度和大小。用 Ctrl+Shift+Enter 打开任务输入后可拖动面板标题。独立日志窗口支持隐藏、折叠面板和导出记录，分享前请检查隐私内容。

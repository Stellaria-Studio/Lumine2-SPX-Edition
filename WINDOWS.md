# Lumine 2 SPX Edition · Windows x64 (desktop 0B01.2, server 0B01)

Powered by BasicX, Stellaria Studio

Local inference requires a supported GeForce RTX 5070 on Windows x64. The first launch needs internet for pinned GPU dependencies and the model. Reserve 16 GB of free disk. Extract the entire directory to a short writable path. Leave Runtime/include and Runtime/libs intact. The smaller Server archive intentionally has no desktop or capture component.

- **Model downloads (desktop 0B01.2)**. Select 模型 and choose MP3.5b2, MP3.5b1, the official weights or MP3.5a. AMD users get a b2 download recommendation. 仅下载 verifies the files without changing the active model. 打开目录 opens the cache. The desktop folder also provides `Start-BasicX-Inference.cmd --model MP3.5b2 --download-only`. Allow an additional 20 GB for the official weights. Downloads stay on this PC. AMD users can use a paired server for inference.
- **Local**. In the desktop archive run Lumine 2 SPX Edition.exe. Choose 本机推理 and MP3.5b1. Use the model menu to return to a verified MP3.5a cache. Choose a window you are allowed to control. F10 pauses or resumes. Stop capture before switching models. Do not send passwords, personal data or sensitive screens.
- **Server**. Open Command Prompt in the extracted folder. Run `Start-BasicX-Inference.cmd --list-models`. Start the first session with `Start-BasicX-Inference.cmd --model MP3.5b1`. Later launches reuse the selection. Wait for HTTP 200 at http://127.0.0.1:8765/health before submitting any images. Control-C stops the foreground server. Close competing GPU applications if admission fails. Do not expose loopback HTTP on the network.
- **Paired LAN**. Use your server's private IPv4 address in place of the example. Run `Pair.cmd create 192.168.1.20 "%USERPROFILE%\LuminePair"`, then `Start-BasicX-Inference.cmd --model MP3.5b1 --paired-endpoint "%USERPROFILE%\LuminePair\server\server.json" --announce Studio-Windows`. Privately transfer only client-01 to the device that will send observations. Compare its ca.pem SHA-256 with the digest printed on the server using an independent trusted channel. Protect the key. Pairings expire in 90 days. Recreate the pairing and restart the server to revoke a lost device. No CA private key is stored.
**Desktop 0B01.2** supports continuous paired control. Use a Windows b1 server or Linux b2 with `--rolling` for action feedback and history. Open 连接, import the assigned client.json, select an authorized window and click 开始远程操作. Confirm the target and enter a task in the overlay. The client sends window observations and executes validated actions locally. F10 pauses or resumes. Switching away interrupts input. Stop capture to end the session. For observation only, choose 连接 → 仅发送单帧预览. Never expose plain loopback HTTP.

**Test scope / 实测范围**  4090 Linux → 5070 Windows returned six official-weight replies at 720p to an isolated input receiver. Our relayed connection took 11.7–20.9 s per turn. Use a low-latency LAN. The client drops late actions at the default 2.4 s deadline. The standalone official-weight endpoint has no cross-request history. 此次跨机测试使用隔离输入接收器，未控制真实游戏。中继连接下 6 次动作均会超时，请使用低延迟局域网。官方权重独立服务不保留跨请求历史。

The first task resets the inference context for this pairing. Follow-up prompts use the same session on a rolling server. Sampling runs on the server. The local action deadline includes capture, transport and inference. Late or interrupted replies are discarded. After a connection failure start a new session. Do not use the experimental Metal server for live input. Use one pairing per client and keep the target in the foreground.
- **External clients**. See the SDK and its example. For authenticated health run `Pair.cmd check "C:\private\client-01\client.json"`. A new client needs its own pinned certificate. Never share the same private key across users.

This preview includes only the verified Windows SM120 pack. Model caches are separate. This Windows runtime cannot execute b2 or the official weights locally. A developer replay is not a live service guarantee.

## 中文

桌面版 0B01.2 请解压到新目录，保留原有模型缓存。打开「模型」可看到 MP3.5b2、MP3.5b1、官方权重和 MP3.5a。AMD 设备推荐下载 b2。「仅下载」会校验文件并保留当前模型，完成后点「打开目录」查看。官方权重建议另留 20 GB。AMD 本机推理暂不支持，可使用局域网服务。下载不会自动传到服务器。

首次运行预留 16 GB 空间并联网。本机选择 MP3.5b1，旧版 MP3.5a 可复用。独立服务首次启动请使用上方带 `--model MP3.5b1` 的命令。局域网请通过独立安全渠道传输 client-01 并核对证书摘要，保留 server 目录在服务器上。

**桌面版 0B01.2 支持连续远程操作。** 推荐 Windows b1 服务或 Linux b2 的 `--rolling` 模式，以保留历史并接收执行反馈。打开「连接」导入配对文件，选中有权控制的窗口，点击「开始远程操作」，确认后在浮层输入任务。客户端持续发送窗口画面，在本机执行校验通过的键鼠动作。F10 暂停或恢复，失焦会中断输入。点击「结束捕获」停止。只想看输出可选「连接 → 仅发送单帧预览」。不要将明文回环 HTTP 服务暴露到网络。

每次新任务会话重置该配对的上下文。采样参数由服务端控制，动作时限包括采集、传输和推理。超时回复会被丢弃。断线后需重新开始，不会重放旧动作。Metal 仍是实验服务，可能异常，无法满足实时需求。

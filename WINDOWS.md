# Lumine 2 SPX Edition · Windows x64 (desktop 0B01.1, server 0B01)

Powered by BasicX, Stellaria Studio

Local inference requires a supported GeForce RTX 5070 on Windows x64. The first launch needs internet for pinned GPU dependencies and the model. Reserve 16 GB of free disk. Extract the entire directory to a short writable path. Leave Runtime/include and Runtime/libs intact. The smaller Server archive intentionally has no desktop or capture component.

- **Model downloads (desktop 0B01.1)**. Select 模型 and choose MP3.5b2, MP3.5b1, the official weights or MP3.5a. AMD users get a b2 download recommendation. 仅下载 verifies the files without changing the active model. 打开目录 opens the cache. The desktop folder also provides `Start-BasicX-Inference.cmd --model MP3.5b2 --download-only`. Allow an additional 20 GB for the official weights. Downloads stay on this PC. AMD users can use paired LAN preview for inference.
- **Local**. In the desktop archive run Lumine 2 SPX Edition.exe. Choose 本机推理 and MP3.5b1. Use the model menu to return to a verified MP3.5a cache. Choose a window you are allowed to control. F10 pauses or resumes. Stop capture before switching models. Do not send passwords, personal data or sensitive screens.
- **Server**. Open Command Prompt in the extracted folder. Run `Start-BasicX-Inference.cmd --list-models`. Start the first session with `Start-BasicX-Inference.cmd --model MP3.5b1`. Later launches reuse the selection. Wait for HTTP 200 at http://127.0.0.1:8765/health before submitting any images. Control-C stops the foreground server. Close competing GPU applications if admission fails. Do not expose loopback HTTP on the network.
- **Paired LAN**. Use your server's private IPv4 address in place of the example. Run `Pair.cmd create 192.168.1.20 "%USERPROFILE%\LuminePair"`, then `Start-BasicX-Inference.cmd --model MP3.5b1 --paired-endpoint "%USERPROFILE%\LuminePair\server\server.json" --announce Studio-Windows`. Privately transfer only client-01 to the device that will send observations. Compare its ca.pem SHA-256 with the digest printed on the server using an independent trusted channel. Protect the key. Pairings expire in 90 days. Recreate the pairing and restart the server to revoke a lost device. No CA private key is stored.
- **LAN preview**. Use 连接 to find advertised endpoints and select the matching client.json. Discovery alone cannot authenticate a server. The LAN client does not need local weights. Each single-frame request requires confirmation, fetches current session state, and displays its reply. Requests are never automatically replayed after a disconnect. LAN responses do not control the game. The local mode retains the existing input path.
- **External clients**. See the SDK and its example. For authenticated health run `Pair.cmd check "C:\private\client-01\client.json"`. A new client needs its own pinned certificate. Never share the same private key across users.

This preview includes only the verified Windows SM120 pack. Model caches are separate. This Windows runtime cannot execute b2 or the official weights locally. A developer replay is not a live service guarantee.

## 中文

桌面版 0B01.1 请解压到新目录，保留原有模型缓存。打开「模型」可看到 MP3.5b2、MP3.5b1、官方权重和 MP3.5a。AMD 设备推荐下载 b2。「仅下载」会校验文件并保留当前模型，完成后点「打开目录」查看。官方权重建议另留 20 GB。AMD 本机推理暂不支持，可使用局域网预览。下载不会自动传到服务器。

首次运行预留 16 GB 空间并联网。本机选择 MP3.5b1，旧版 MP3.5a 可复用。独立服务首次启动请使用上方带 `--model MP3.5b1` 的命令。局域网请通过独立安全渠道传输 client-01 并核对证书摘要，保留 server 目录在服务器上。本版局域网仅在用户确认后发送单帧并显示结果，不执行键鼠操作。请勿将未加密的回环服务暴露到网络。Metal 仍是实验服务，可能异常，无法满足实时需求。

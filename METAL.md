# BasicX for Lumine 2 · 0B01 · Metal technical preview

**Experimental. Service and output problems are possible. Performance is unsuitable for real-time interaction.** The M4 Pro test returned repeated zeros. Use this package to check integration and measure independent observations. Never route the responses to keyboard or mouse input.

**实验功能，服务可能出现异常，性能无法满足实时性需求。** 在 M4 Pro 测试中出现了重复输出，仅用于单帧推理和接口验证。请勿将结果直接用于键鼠控制。

Use Apple Silicon with macOS 26 and ample unified memory. M4 Pro with 48 GB on macOS 27.2.1 was tested. The macOS 26 deployment target has no separate hardware run. M5 has prior research data only. Allow 12 GB of free disk for download and staging. Extract the whole archive. No external Python, PyTorch or Xcode installation is needed. Check the SHA-256 before opening. This is an ad hoc signed development build without Apple notarization. Managed systems may block it.

1. Open **Start.command**. First launch downloads MP3.5b2 into your user cache. To use a verified offline copy, run `./Start.command --model-file "/absolute/path/Lumine2-SPX-MP3.5b2.spx"`.
2. Wait for **Ready** before using `curl http://127.0.0.1:8765/health`. Stop the foreground service with Control-C.
3. Use the SDK's example request. Omit `action_only` and streaming. The server accepts a system instruction and an image, with up to 65 generated tokens and an 8,192-position per-request budget. It resets mutable state between images. No rolling history or action feedback. Long-context research runs are separate.

For an explicitly paired connection run `./Pair.command create 192.168.1.20 "$HOME/LuminePair"` with this machine's private IPv4 address. Then run `./Start.command --paired-endpoint "$HOME/LuminePair/server/server.json" --announce Studio-Mac`. Transfer only the client-01 folder privately to the intended device. Verify the printed CA digest on a second trusted channel. Protect the private key. Remove the pairing and generate a new one if it is lost. The Mac preview accepts one client. Discovery is a hint and grants no trust.

The runtime uses BasicX SPX 3 Hybrid (Native-First) with the resident model, a shared MPS encoder, binary StSL compute libraries, and a common HTTP transport. BasicX binaries are covered by SCL-TP-1.0. Third-party components retain their own terms and distribution metadata.

Powered by BasicX, Stellaria Studio.

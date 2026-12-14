# BasicX for Lumine 2 · integration SDK 0B01

> For backend development, use the [BasicX SDK Developer Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5). [Run the original MP3.5b1 or MP3.5b2 model with your registered backend](developer/MODEL.md) on Windows x64 or Linux x86-64. macOS includes graph and operator tools. The legacy service does not load developer modules.

First start a matching server on loopback. Use `python observe.py frame.png` with Python 3.10+ or the interpreter in the server package. Only a single 720p PNG is needed. The example checks health, prints the service-reported timing and usage, and never acts on the result. Windows and macOS use the same HTTP submission. See ../WINDOWS.md and ../METAL.md in the source tree for paired transport. No API key is required for loopback.

The release SDK archive includes Windows x64 libraries. Link BasicXInference.lib and include basicx_inference.h for the service client. Place BasicXInference.dll beside the application. See INFERENCE-SDK.md for lifetime and polling. The Live ABI uses the desktop runtime and its capture resources. Install the matching complete desktop package before using it. Windows import libraries alone do not provide a model server.

Windows supports actions and context in the service API. The experimental Metal server supports single observations only and is unreliable for real-time use. Always check health before enabling a feature. Drop late actions, recheck target focus and never retry a timed-out mutation automatically.

The public adapter uses Apache-2.0. The BasicX binaries are distributed under SCL-TP-1.0. Include the provided terms and the attribution **Powered by BasicX, Stellaria Studio**.

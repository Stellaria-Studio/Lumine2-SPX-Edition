# BasicX for Lumine 2 Inference SDK

ABI 1 connects a native application to the separately started BasicX local inference service. Your application supplies its own PNG or JPEG frame and system prompt. The service owns one inference context and runs through the BasicX GPU queue. Desktop capture and input remain available through the separate Live SDK.

## Launch the service

From an inference-enabled Windows package, run `Runtime\python.exe -I -B -c "from lumine2_product.inference_server import entry; entry()" --port 8765`. Add `--reasoning` to enable model-selected thinking. Add `--full-context` to attend to every token retained in the 128K GPU history. This mode increases latency as the context fills. Wait for `GET http://127.0.0.1:8765/health` to report readiness and check `history_access` for the active policy. Stop the launcher with Ctrl+C. The service listens on IPv4 loopback.

The official Lumine Client can connect using `MODEL_API_URL=http://127.0.0.1:8765/v1/chat/completions`. The Client still owns observation, its action timing, and the choice of game prompt. The service supports `/health`, `/reset`, standard chat responses, action-only replies, sparse reasoning references and SSE framing. SSE emits the completed reply and the final event together after model execution. Use reset when changing the system prompt. Concurrent inference or reset requests receive HTTP 409 while the slot is active.

## Use the C interface

Load `BasicXInference.dll`, or link `BasicXInference.lib` and include `basicx_inference.h`. Check `bx_get_api_version()`. Set every structure's `size` to its C `sizeof` before calling, and supply a port and timeout. `bx_engine_create` reads capabilities from the service. `bx_session_create` starts a clean context and takes a copy of the system prompt. Set the raw encoded image, length, format, generation budget and optional follow-up text on each submit.

Poll with the issued request ID. A successful poll reports the HTTP status and response length. If the output buffer is too small, allocate `response_bytes` bytes and poll the same ID again. The reply is UTF-8 JSON. The binary interface does not append a trailing NUL. A submission can be cancelled until its action and state are committed. Reset requires the slot to be idle. Destroy handles after callers have finished using them. Metrics include submission outcomes and observed round-trip duration.

Each service is intended for one client context. Start a different service port for a separately scheduled process, subject to the GPU lease and available resources. The Windows runtime and model assets are provided by the inference-enabled application package.

The interface header is Apache-2.0. The SDK binaries are distributed under SCL-TP 1.0. Retain the corresponding license text and attribution when redistributing these files. Powered by BasicX, Stellaria Studio.

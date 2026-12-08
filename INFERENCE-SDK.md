# BasicX for Lumine 2 Inference SDK

ABI 1 connects a native application to the local BasicX inference service. Supply a system prompt and PNG, JPEG, RGB, RGBA, or BGRA observations. The service owns one inference context and runs through the BasicX GPU queue. The desktop uses the separate Live SDK, and both interfaces use the same resident model session implementation.

## Launch the service

From an inference-enabled Windows package, run `Runtime\python.exe -I -B -c "from lumine2_product.inference_server import entry; entry()" --port 8765`. Add `--reasoning` to enable model-selected thinking. Add `--full-context` to attend to every token retained in the 128K GPU history. This mode increases latency as the context fills. Wait for `GET http://127.0.0.1:8765/health` to report readiness and check `history_access` for the active policy. Stop the launcher with Ctrl+C. The service listens on IPv4 loopback.

The inference service uses a 5,480 MiB BasicX allocation budget by default. `--memory-budget-mib 5600` requests a larger lease through the scheduler. All 64 HTTP requests completed in a 720p pressure probe at the higher budget, with a 6.42 GB peak in WDDM committed process memory. The simulated tasks remained incomplete. Other GPU applications and the display driver contribute to system-wide memory usage.

The official Lumine Client can connect using `MODEL_API_URL=http://127.0.0.1:8765/v1/chat/completions`. The Client owns observation, action timing, and game prompts. The service supports `/health`, `/reset`, standard chat responses, action-only replies, and sparse reasoning references. Streaming replies carry phase updates and provisional thinking previews as SSE comments starting with `: basicx `. The final `data:` events carry the committed reply and `[DONE]`. The final action is available after validation and context commit. Use reset before changing the system prompt. An active inference request occupies the service slot.

## Use the C interface

Load `BasicXInference.dll`, or link `BasicXInference.lib` and include `basicx_inference.h`. Check `bx_get_api_version()`. Set every structure's `size` to its C `sizeof` before calling, and supply a port and timeout. `bx_engine_create` reads capabilities from the service. `bx_session_create` starts a clean context and takes a copy of the system prompt. Supply the image bytes, format, generation budget, and optional follow-up text with each observation.

Use `bx_session_submit` for PNG or JPEG. If `BX_SUPPORTS_RAW_FRAME` is reported, `bx_session_submit_frame` accepts RGB, RGBA, or BGRA with a positive byte stride. Include row padding, even in the last row. The SDK copies the request before returning. With a current service, encoded and raw frames use an HTTP/1.1 binary request with a reusable connection. ABI 1 encoded-image calls can still connect to earlier services.

Poll with the issued request ID. A successful poll reports the HTTP status and response length. If the output buffer is too small, allocate `response_bytes` bytes and poll the same ID again. The reply is UTF-8 JSON with no trailing NUL. Cancellation is available until the action and model state commit. After completion, `bx_session_report_action` can report that the action was executed, made no progress, was rejected, or was skipped when `BX_SUPPORTS_EXECUTION_FEEDBACK` is advertised. Report the result before the next submission on that handle. The feedback records the application's outcome separately from model history.

Reset requires the slot to be idle. Destroy handles after callers have finished using them. Metrics include submission outcomes and round-trip time. The HTTP timing header reports image preparation and model time separately when available.

## Use the Python binding

The SDK includes `basicx_inference.py` alongside the DLL. `Session` exposes capabilities, asynchronous submission, polling, cancellation, feedback and reset. This example assumes the caller already holds a PNG observation as bytes.

```python
from time import sleep
from basicx_inference import EXECUTED, PNG, Session

with Session(8765, system="Use the Lumine action protocol.") as agent:
    request = agent.submit(png_bytes, PNG, observation_index=0)
    while (result := agent.poll(request)) is None:
        sleep(0.01)
    completion, response = result
    if completion.http_status == 200:
        action = response["choices"][0]["message"]["content"]
        execute_action(action)
        agent.report_action(request, EXECUTED)
```

For direct HTTP binary submissions, use `POST /basicx/observation` with media type `application/vnd.basicx.observation`. The body begins with `BXI2`, followed by two little-endian `uint32` byte lengths for UTF-8 JSON metadata and image data. Send the metadata and image data in that order. Metadata includes `format`, `system`, `instruction`, `observation_index`, `max_tokens`, and optional `action_only`, `include_reasoning_context`, or `stream` flags. Raw formats require `width`, `height`, and `stride`. Use the returned `X-Evaluation-Request-Id` to correlate a separate `POST /basicx/execution-feedback` body with `id` and `outcome`.

HTTP applications can set `basicx_harness` to `true` on observation requests to pass confirmed stalls or rejected actions back to the model. Send verified execution outcomes through the feedback route. After two reported failures the service can append a recovery hint to the next observation. Leave the flag unset for the standard context behavior.

Each service is intended for one client context. Start a different service port for a separately scheduled process, subject to the GPU lease and available resources. The Windows runtime and model assets are provided by the inference-enabled application package.

The interface header is Apache-2.0. The SDK binaries are distributed under SCL-TP 1.0. Retain the corresponding license text and attribution when redistributing these files. Powered by BasicX, Stellaria Studio.

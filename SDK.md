# BasicX for Lumine 2 SDK

> [Windows desktop backend testing](WINDOWS.md#windows-客户端后端联调--backend-test) · Developer mode requires the matching SDK and explicit trust. AMD inference remains unsupported by default.

Desktop 0B01.3 supports paired capture to the original six-function Live ABI. Use the header and import library under `SDK` and keep `BasicXLive.dll` at the root of the compatible portable application layout. Use the app package from the same release for the runtime and model configuration.

- Use `bx_live_open` to attach to a visible top-level window.
- For paired operation use the header, import library and DLL from the 0B01.3 desktop ZIP together. After the local user approves capture and input for the selected window, call `bx_live_open_paired` with its HWND and the absolute UTF-16 client.json path. Keep a local pause and stop control available throughout. The first prompt resets the paired context. Server-side sampling options apply. The standalone 0B01 SDK predates this entry point.
- Poll `bx_live_poll` on the owning thread and wait for capture readiness.
- Call `bx_live_prompt` with a UTF-8 prompt. The first prompt provisions the model and runtime when required. Read progress from the snapshot status field.
- Use `bx_live_set_options` to update options and `bx_live_set_enabled` to pause or resume.
- Call `bx_live_close` to release the attached session and its inputs.

Set each input/output structure's `size` to its `sizeof`. The snapshot carries separate action and thinking fields and sequence counters. See the [C header](sdk/basicx_live.h).

The open desktop source can also be run with the app's bundled Python and the matching SDK. Build the open launcher on Windows with CMake and MSVC, then copy the released `python/` module files to the app's `Runtime/Private/` while retaining its directory structure.

Use `bx_live_set_options` before sending the first prompt to select a fixed 360p or 720p observation grid, or keep the release profile. The options also control cursor capture. Changes to sampling and time budgets can apply during a session. The observation grid and cursor source are fixed for each capture session. [Live SDK header](sdk/basicx_live.h)

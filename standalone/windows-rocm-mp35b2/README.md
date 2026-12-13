# Replay MP3.5b2 on native Windows ROCm

[English](README.md) · [简体中文](README.zh-CN.md)

Give this experimental runner a system prompt and one or more saved 1080p images.
It runs MP3.5b2 locally and writes action tokens, timings and GPU checks to
`results.json`. It runs independently of BasicX, opens no network service and
neither captures the screen nor sends input to a game.

We tested **AMD Radeon RX 7800M (`gfx1101`) on Windows x64 with ROCm 10.2.0**.
The worker checks the adapter name at `ROCm0`. The desktop application's
hardware support stays unchanged.

[Build the worker](BUILD.md) · [Review the measurements](BENCHMARKS.md)

## Before you start

Run commands from this directory in a Windows command prompt. The Python
tools were tested with Python 3.11, NumPy 2.4.6 and OpenCV 4.10.0. You can
run the CPU tests without a model or GPU.

```bat
python -B -m unittest discover -v
```

For inference, follow the [build and runtime setup](BUILD.md) first. Keep
the runtime command prompt open to preserve `B2_OUT` and the DLL search path. Close games before replay. Choose short local paths and
allow at least 7 GiB of free space for the converted files.

```bat
set "DATA=C:\models\lumine"
set "RUNS=C:\scratch\lumine"
```

## 1. Prepare the inputs

Obtain the pinned files under their respective terms. Put the six files listed below
in `%DATA%` for this example.

| Input | Purpose |
|---|---|
| [`Lumine2-SPX-MP3.5b2.spx`](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/tree/ad34ca2ab5ab642b5c294f804f7277c4bb1f49b1) | All model weights |
| [`Lumine2-Q4_K_M.gguf` and `mmproj-Lumine2.gguf`](https://huggingface.co/AtomicChat/Lumine2-GGUF/tree/b2ed8680997b449d3e298bf0fc06eb00b56c3432) | Graph shapes, vocabulary and configuration only |
| `system.txt` | Filled system prompt in UTF-8 |
| `one.png` and `two.png` | Two 1920×1080 8-bit color images, with or without alpha |

Start with the [Lumine 2 system template](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/server/sash/assets/default_prompt.txt). Replace
`<thinking_mode>` with `Instant` and `<instruction>` with your objective.
Save the entire template without chat wrappers or image markers. The prefix
limit is 1,024 tokens. On one test image, the filled template with
`请等待，不要进行任何操作。` produced the action end token. A bare instruction
can give an incomplete response.

## 2. Convert the model once

```bat
python -B convert.py --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx" --templates "%DATA%" --output "%RUNS%\model"
```

Use a new or empty model directory. The converter checks the SPX digest,
section checksums, tensor shapes and token IDs. It reads and verifies only
the first 10,966,176 bytes of the language GGUF and 19,456 bytes of the
vision GGUF. It writes `language.b2pack`, `vision.gguf` and `conversion.json`.

**Load `language.b2pack` only with the dedicated HIP plugin.** The file uses
ggml block sizes to allocate space for SPX data. Stock Q3, Q4 and Q5
kernels would misread those bytes and can produce plausible but incorrect
results.

## 3. Replay and inspect the output

Use a fresh output directory for each run.

```bat
python -B replay.py --runtime "%B2_OUT%\bin" --model "%RUNS%\model" --system "%DATA%\system.txt" --image "%DATA%\one.png" "%DATA%\two.png" --output "%RUNS%\trial"
```

Open `%RUNS%\trial\results.json` and check the following fields.

| Field | How to read it |
|---|---|
| `startup_ms` | Time until the worker signals readiness, once per process |
| `frames[].wall_ms` | From submission of the prepared request to receipt of the full response. Startup and image preparation are separate. |
| `frames[].cache_n` | Number of text tokens reused. The first image starts at zero. |
| `frames[].action_end` | Whether the model emitted the action end token. Review `content` and `tokens` separately for task correctness. |
| `dispatch` | Verified counts of packed GPU matrix operations and the INT3 subset |

OpenCV resizes each image to 1280×720 and encodes it as JPEG. The worker
processes 880 image rows and seven text rows together. It reuses only an
identical text prefix and discards prior images and generated actions.
Add `--no-cache` to recompute the prefix. Add `--stream-vision` to move 96
vision matrices to the GPU per frame and verify transfer counts and bytes.

## 4. Check the math separately

For CPU spot checks, capture the projection inputs and outputs in a
separate run. Capturing them adds overhead, so leave `--audit` off when
measuring latency.

```bat
python -B replay.py --runtime "%B2_OUT%\bin" --model "%RUNS%\model" --system "%DATA%\system.txt" --image "%DATA%\one.png" --output "%RUNS%\audit" --audit
python -B audit.py "%RUNS%\audit" --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx"
```

Read `%RUNS%\audit\audit.json` for the comparison. Keep the entire output
directory private. It can contain prompts in `server.log`, generated actions
and activation samples.

## Implementation and sources

The 32 language blocks and output head use six packed formats — INT3,
NF3 in groups of 32 or 64, MXFP4, NVFP4 and MXFP4_W3. Input embeddings
and vision matrices expand to BF16. The file retains auxiliary MTP
weights, but inference runs with MTP disabled. The runner checks GPU
placement and codec IDs for 197 matrix–matrix and 201 matrix–vector
operations.

This independent port was developed with OpenAI Codex assistance. It
patches a local copy of [llama.cpp b13056](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac) (MIT).
Preprocessing follows the [Lumine 2 client](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/client/lumine2_client/model/inference.py#L130-L156) (Apache-2.0).
Model files, SDK binaries, third-party libraries, prompts and game images
are supplied separately. See the [notices](../../NOTICE.md) and
[contribution guide](../../CONTRIBUTING.md).

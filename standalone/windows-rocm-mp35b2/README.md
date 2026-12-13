# MP3.5b2 on native Windows ROCm

This experimental port takes local 1920×1080 images and emits action tokens
and timings. The tested device is an AMD Radeon RX 7800M (`gfx1101`) on
Windows x64 with ROCm 10.2.0. The worker uses llama.cpp b13056 with a
dedicated HIP extension. It runs independently of BasicX and does not change
the desktop application's hardware support.

The runner reads files only. It has no screen capture, network service or
input controller. Use a trusted, isolated build and local data. Close games
before the run. Keep the working directory and logs private, especially
`server.log`, which can contain prompts, and the optional activation captures.

## Inputs

Obtain the following files separately under their respective terms.

| Source | Files | Use |
|---|---|---|
| [SPX Edition model revision](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition/tree/ad34ca2ab5ab642b5c294f804f7277c4bb1f49b1) | `Lumine2-SPX-MP3.5b2.spx` | All tensor payloads |
| [AtomicChat metadata revision](https://huggingface.co/AtomicChat/Lumine2-GGUF/tree/b2ed8680997b449d3e298bf0fc06eb00b56c3432) | `Lumine2-Q4_K_M.gguf`, `mmproj-Lumine2.gguf` | Graph shapes, vocabulary and configuration |

The converter reads only the first 10,966,176 and 19,456 bytes respectively
from the two GGUF templates, verifying both prefixes. It checks the SPX hash,
section checksums, tensor shapes and token IDs. The templates supply no weights.
Allow at least 7 GiB of additional space for the conversion.

## Run

1. Follow [BUILD.md](BUILD.md) for the toolchain, pinned source, worker build
   and runtime environment. Use a separate directory for the resulting DLLs.
2. In a Python 3.11 environment with NumPy and OpenCV, run the commands below
   from this directory. The tested package versions are NumPy 2.4.6 and
   OpenCV 4.10.0. For a CPU-only check without weights, run
   `python -B -m unittest discover -v`.
3. Supply a UTF-8 text file with the model's system instructions and objective.
   Supply plain system content, without chat wrappers or a media marker. The
   worker accepts up to 1,024 prefix tokens. Start with the upstream
   [Lumine 2 system template](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/server/sash/assets/default_prompt.txt)
   and replace `<thinking_mode>` with `Instant` and `<instruction>` with your
   objective. Save the entire filled template as `system.txt`. A smoke test
   with `请等待，不要进行任何操作。` produced the action end token on one image.
   A bare instruction without the template can return incomplete output.

Example in the same Windows command prompt as the runtime setup. Replace
the values of `DATA` and `RUNS` with local paths. Use a new output directory
for each command.

```bat
set "DATA=C:\models\lumine"
set "RUNS=C:\scratch\lumine"
python -B convert.py --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx" --templates "%DATA%" --output "%RUNS%\model"
python -B replay.py --runtime "%B2_OUT%\bin" --model "%RUNS%\model" --system "%DATA%\system.txt" --image "%DATA%\one.png" "%DATA%\two.png" --output "%RUNS%\trial"
```

`results.json` contains raw text, token IDs including the stop token when
present, prefix hits, transfer counts when applicable and per-stage timings.
`wall_ms` measures the interval from sending the prepared request through
receipt of the full response. Image preparation and startup are separate.
Inspect `action_end` before interpreting a result. Even a complete response
can propose an incorrect action.

- `--no-cache` recomputes the system prefix. The default reuses only identical
  text tokens. Image and generated state are discarded after each request.
- `--stream-vision` stages 96 vision matrices per frame with transfer pacing.
  The runner checks the names, sizes and aggregate transfer counters.
- `--audit` saves projection inputs and outputs for CPU spot checks. Run
  `python -B audit.py "%RUNS%\trial" --spx "%DATA%\Lumine2-SPX-MP3.5b2.spx"`
  against the audit directory. This writes a new `audit.json`. Use a separate
  non-audit run for timing.

## Model layout and verification

**Use the dedicated HIP plugin for `language.b2pack`.** The file borrows
ggml storage sizes for private packed data. Standard Q3, Q4 and Q5 kernels
would interpret the bytes incorrectly. No stock backend should load it.

The 32 base blocks and LM head use six packed formats. The dispatcher supports
INT3, NF3 with 32- and 64-element groups, MXFP4, NVFP4 and MXFP4_W3. The
input embeddings and vision matrices are expanded to BF16. Auxiliary MTP
weights remain in the converted file, with MTP disabled at inference.

OpenCV resizes the input to 1280×720 and encodes a JPEG. The worker combines
880 image rows and seven assistant suffix rows. Each replay checks GPU
placement and the codec IDs of 197 matrix-matrix and 201 matrix-vector
dispatches. See [measurements and limitations](BENCHMARKS.md) for the
reference setup, accuracy checks and separate rendering experiment.

## Provenance

This is an independent AI-assisted port using published model data and the
[llama.cpp API and source](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac)
(MIT). The source patch is applied locally. Image resizing follows the
[original Lumine 2 client](https://github.com/LumineResearch/Lumine2/blob/5c02a7786ae020e8b7accbd8303d0adf32a446bd/client/lumine2_client/model/inference.py#L130-L156)
(Apache-2.0). Models, game data, SDK binaries, third-party libraries and
captured activations are excluded. See the repository's [notices](../../NOTICE.md)
and [contribution guide](../../CONTRIBUTING.md).

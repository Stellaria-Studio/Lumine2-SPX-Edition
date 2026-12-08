# SM120a standalone MP 3.5a replay

This Windows RTX 5070 reference runner accepts an existing image and a text
prompt, runs the MP 3.5a model, and writes action tokens and a timing report.
It does not install the BasicX Runtime, use the desktop overlay, capture a game
window, or execute the emitted actions. It exercises the 720p single-image
action path, with a fixed output allowance of 65 tokens. It is not a multi-turn
service and does not claim an independently validated 128K workload.

## Requirements

- Windows x64, NVIDIA SM120a GPU, and a CUDA 13.x-capable driver.
- Python 3.13. The tested GPU environment uses CUDA wheels for PyTorch
  2.9.1+cu130 and torchvision 0.24.1+cu130. Install the GPU wheels from the
  [official PyTorch wheel index](https://download.pytorch.org/whl/cu130).
- Install the separately listed Python dependencies in an environment dedicated
  to this runner. Do not copy packages from the BasicX SDK.
- Obtain SASH from the public [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2)
  repository at commit `9c0ab7ea833663fde46939a7f632b48f2326f7bd`, and add its
  `server` directory to the Python import path. Its source and license remain
  separate from the community operator source.
- To rebuild the bundled operators, use CUDA Toolkit 13.1 and a Visual Studio
  Developer PowerShell with the x64 compiler available.

```powershell
python -m pip install torch==2.9.1+cu130 torchvision==0.24.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
git clone https://github.com/LumineResearch/Lumine2.git Lumine2-upstream
git -C Lumine2-upstream checkout --detach 9c0ab7ea833663fde46939a7f632b48f2326f7bd
$env:PYTHONPATH = (Resolve-Path .\Lumine2-upstream\server).Path
python build_kernels.py .\kernels-local
```

## Stage the weights and run

Fetch the separately licensed MP 3.5a archive from the
[model repository](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition).
This tool does not include the weights. Use the trusted ZIP and manifest SHA-256
pins from the release that you are testing. For the MP 3.5a archive tested
here, the ZIP SHA-256 is
`da5cf345c6912b7bd27866d8aa5b3d5f2e12109a613545f3e60e1274e1a56700` and
the unpacked manifest SHA-256 is
`d115ae4656ce1db4e9fd0184300f55998a49481ac745050df55992a9a20c0b95`.
The loader checks each shard before
using its contents. No unsigned archive is trusted merely because it opens.

```powershell
python ..\stage_weights.py .\Lumine2-SPX-MP-3.5a.zip .\mp35a --archive-sha256 ARCHIVE_SHA256
python ..\weights.py .\mp35a --manifest-sha256 MANIFEST_SHA256 --verify-all
python run.py --model .\mp35a --manifest-sha256 MANIFEST_SHA256 --kernels .\kernels-local --image FRAME.png --prompt-file PROMPT.txt --output .\replay-results --repeat 4
```

For the prebuilt ZIP, use its bundled `kernels` directory instead of
`kernels-local`. Compare a fresh process and repeated in-process requests
separately. The first run prepares GPU state, provider formats and code, so it
can take substantially longer than a warm replay. The operator hash inventory
records the build and detects changed files; obtain it with the trusted source
or release rather than treating it as a signature.

The standalone operator and runner source is distributed under [AGPL v3](../../LICENSE).
A separate Stellaria Commercial License is an alternative where offered; it
does not limit AGPL rights. The MP 3.5a checkpoint, upstream Lumine/SASH,
third-party dependencies and the BasicX SDK retain their own terms. The ZIP
contains no BasicX Runtime or proprietary SDK payload.

For backend migration, use tensor_to_raw.py in the parent directory to export
one named tensor as original packed bytes and a JSON layout manifest. It
preserves the encoding and does not change the checkpoint license.

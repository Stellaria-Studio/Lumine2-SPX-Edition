# Notices

Lumine 2 SPX Edition desktop and adapter source © 2026 Stellaria Studio. The adapter and its header are available under Apache 2.0. The portable package includes the BasicX runtime and SDK binaries under SCL-TP 1.0. [SDK binary notice](SDK-BINARY-NOTICE.md)

## Lumine 2

The original model, code and documentation are by Lumine Research. This release adapts the window interface and distributes an SPX MP 3.5a quantization of the official checkpoint. The bundled Lumine client, prompts and SASH files originate in the official repository, with local compatibility changes for this edition. The original Apache 2.0 license is included with those files. [Lumine 2 source](https://github.com/LumineResearch/Lumine2) · [Official model](https://huggingface.co/LumineResearch/Lumine2)

The Windows v0.1.2 package also includes two calibrated MTP draft tensors under Apache 2.0. They use the same Lumine 2 checkpoint lineage and are verified when loaded with the published model archive.

## Runtime dependencies

- The portable Windows runtime includes Qt 6.8.3 Core and Network as replaceable dynamic libraries under LGPL version 3. The corresponding Qt Base source archive is provided with the Release and the license texts are in `Licenses/`. To use a compatible replacement, close the app and replace `Assets/Native/Qt6Core.dll` and `Qt6Network.dll` with DLLs built for the same architecture and compatible ABI. The LGPL rights to modification, replacement and debugging of Qt apply. [Qt Base source](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/)
- CPython and the packaged wheels retain their license and attribution files in `Runtime/` and `Runtime/Packages/`. The versions are listed in `Third-party-versions.json`. Triton for Windows is fetched from its pinned upstream PyPI artifact. [Triton for Windows](https://pypi.org/project/triton-windows/3.5.1.post22/)
- The NVIDIA binary runtime components are provided for use within this application and are governed by their accompanying terms. All NVIDIA notices and restrictions apply to those components. [NVIDIA CUDA 13.1 license](https://docs.nvidia.com/cuda/archive/13.1.0/eula/index.html)

Games and their content belong to their respective owners.

## 0B01
The b1 Windows runtime includes two calibrated MXFP4 draft replacements from the same upstream model under Apache-2.0. The server and desktop distributions retain the licenses of the libraries they bundle. The public Backend SDK headers, example and conformance tool are under Apache-2.0. The closed BasicX implementation is not part of the source distribution.

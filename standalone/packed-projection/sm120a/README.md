# SM120a community transition toolkit

For a standalone model replay, start with the [runtime guide](runtime/README.md).
The verifier below handles a separate single-entry operator-candidate format.

## Offline candidate verifier

The offline verifier does not include an independent approval inventory. It checks the
approved file set and exact artifact bytes, plus offline CUDA ELF metadata.
It does not load a module into the driver, execute a kernel, verify that source
rebuilds the binary, or qualify an entire model. A separate release process
must review source and licensing, reproduce the compiled artifacts, and pass
real RTX 5070 tests. Leave the existing SM89 preview and its ZIP unchanged.

## Verify an authorized candidate

Requires Python 3.10+ and NVIDIA CUDA Toolkit `cuobjdump` with SM120a support,
tested with CUDA 13.1. The verifier does not need a GPU, BasicX, or an SDK.
From this directory:

```sh
python verify.py path/to/candidate --approval path/to/approved-files.json --approval-sha256 APPROVED_SHA256
python -m unittest -v test_verify
```

Use the approval JSON and its SHA-256 pin from an **independent trusted
release authority**. Neither is included in candidate output, and hashing an
untrusted approval file yourself does not make it trusted. A pinned approval
file is an input to this tool, not a digital signature. If `cuobjdump` is not on
PATH, provide the local Toolkit executable via `--cuobjdump`.

The candidate directory contains only `manifest.json` and a directory per
component. Each component contains one `operator.cubin`, one `abi.json`, and
the independently approved, flat `source/` inventory. Names and SHA-256
digests are exact. Directory links and extra files are rejected.

Both JSON records have `target` set to `cuda.sm120a` and a nonempty `components`
object. Each key is the component's lowercase dash-separated ID; its value
has an `entry` (the only CUDA launch entry) and a `sha256` object mapping
relative paths to lowercase file digests. The ABI describes the same `name`
and a three-integer `threadGroupSize`. The candidate record uses schema
`stellaria.spx-community-sm120a-candidate.v1`; the external approval uses
`stellaria.spx-community-sm120a-approved-files.v1`. Except for schema, both
records must agree exactly. There is intentionally no template approval.

The verifier first checks native CUDA ELF header fields, then consults
`cuobjdump` for exact SM120a and actual exported `STO_ENTRY` symbols. SM120
and SM120a can share the same raw ELF e_flags (observed with CUDA 13.1);
neither those flags alone nor a manifest target string are accepted. Tests
compile tiny original synthetic PTX with `ptxas` on the CPU to verify that
generic SM120 and a module with an extra launch entry are both rejected.
No GPU work is performed during these tests.

## Load MP 3.5a weights without the SDK

Obtain the separately distributed MP 3.5a archive from the model repository:
https://huggingface.co/Aethra2007/Lumine2-SPX-Edition. Check the archive against
the trusted release digest before extracting it. The stager verifies the ZIP and every shard before moving the new model directory into place. Point the loader at the directory
containing `spx-weights.json`. Supply the manifest digest from the release you
trust (or from the already verified archive). A local self-pin is not authentication.

```sh
python stage_weights.py MODEL_ZIP NEW_MODEL_DIRECTORY --archive-sha256 TRUSTED_ARCHIVE_SHA256
python weights.py PATH_TO_UNPACKED_MODEL --manifest-sha256 TRUSTED_MANIFEST_SHA256 --verify-all
python weights.py PATH_TO_UNPACKED_MODEL --manifest-sha256 TRUSTED_MANIFEST_SHA256 --tensor model.language_model.embed_tokens.weight
```

`Weights(directory, manifest_sha256).read(name)` returns metadata and named
read-only views of the original little-endian BF16 or packed bytes. It verifies the
shard before returning data, does not dequantize it, and has no SDK, network or
GPU dependency. `--verify-all` streams the files without materializing the packed
weights. The loader is not an archive downloader, GPU inference runner, or claim
of performance parity.

## Construct frame inputs

The frame_input module produces one frame's token stream and three-axis
positions from text, the MP 3.5a tokenizer, and the even pre-merge patch grid.
It returns the image embedding slice and the first generation position, rejects
embedded control tokens, and checks that the input and output reserve fit the
token budget. It does not preprocess pixels, manage history, or run inference.

## Compare end-to-end receipts

Run the installed SDK and the independently installed candidate against the
same fixed, hashed input payloads. Record end-to-end wall time for one or more
cold requests and repeated warm requests, from submission to complete result.

    python compare_e2e.py sdk-receipt.json standalone-receipt.json --max-warm-ratio RATIO

Use a reviewed ratio, not one derived after seeing the measurements. The receipt
schema is stellaria.spx-community-e2e.v1, with runner (sdk or standalone),
build_sha256, model_sha256, device, and samples. Each sample records
request_sha256, generated_tokens, wall_ms, cold, ok, and complete. The tool
rejects mismatched request sets, weights, device, unequal generated token counts,
and failed or incomplete runs. It compares both warm median and maximum per
request; cold timing is reported separately. It cannot prove independence,
legal provenance, or verify that the recorded measurements are genuine.

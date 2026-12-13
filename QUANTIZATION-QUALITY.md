# Quantization and quality · 0B01

SPX MP is a mixed-precision search over model quality, hardware capabilities, execution cost and memory budgets. It is not a single quantization algorithm. Both packs retain some BF16 data. The b2 layout still contains FP4 tensors. It is not an all-integer model.

## Storage

Each SPX archive contains 775 tensors. Packed tensor payload is 4,204,192,992 bytes for 9,653,104,368 parameters, about **3.4842 bits per weight** including packed side data. File bytes also cover the tokenizer, metadata and alignment. Model memory, KV cache, staging and scratch are additional costs.

| Encoding | b1 payload bytes | b2 payload bytes |
|---|---:|---:|
| MXFP4_W3 | 2,388,997,312 | 20,447,232 |
| INT3 | 417,704,768 | 2,786,254,848 |
| NVFP4 | 689,992,704 | 689,992,704 |
| NF3_64 | 360,558,016 | 360,558,016 |
| NF3_32 | 27,185,536 | 27,185,536 |
| MXFP4 | 295,343,040 | 295,343,040 |
| BF16 | 24,411,616 | 24,411,616 |

The Windows b1 runtime supplies calibrated MXFP4 replacements for two draft tensors. Its effective packed tensor bytes are 4,212,581,600. The standalone .spx alone does not reproduce the full Windows draft path.

## Teacher-forced evaluation

The same 480 cases contain 10,083 teacher tokens. NLL is averaged over tokens. KL is measured from BF16 to the candidate. The 224 multiple-choice cases are a small diagnostic subset. This evaluates the frozen base archives independently of the draft overlay. Lower NLL and KL are preferable.

| Model | Mean NLL | KL from BF16 | Perplexity / BF16 | Choices correct |
|---|---:|---:|---:|---:|
| BF16 reference | 3.9810 | 0 | 1.000 | 48 / 224 |
| MP3.5b1 | 4.1601 | 0.7961 | 1.196 | 57 / 224 |
| MP3.5b2 | 4.1673 | 0.7948 | 1.205 | 59 / 224 |

The small choice differences do not establish superior capability. Neither the absolute accuracy nor token-level divergence establishes safe or effective actions. Long-context retrieval and closed-loop gameplay remain unqualified. We do not score quality by identical generated token sequences.

## Provenance

Derived from [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2/tree/64536d015fde3c5b519b05b314ada4c64beb646f) under Apache-2.0. Source index SHA-256 is `d5c7fee99574e9a05f901282aee04fc4fc3dccf094a659df48c6b8e9f39109c3`. These are independently packaged derivatives from Stellaria Studio. The upstream authors have not endorsed the conversion.

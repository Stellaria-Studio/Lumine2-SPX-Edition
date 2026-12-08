# SPX MP 3.5a — Quantization quality review

**Stellaria Studio · 8 December 2026 · Technical Preview**

This page reports the measurements available for the released Lumine 2 SPX MP 3.5a weight preset. MP 3.5a is one mixed-precision configuration demonstrated with Lumine 2, not a fixed precision policy or a universal SPX model format. The original model is [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2). The [published model archive and model card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) remain under Apache 2.0; the separately distributed SDK and the standalone community projection source have their own applicable licenses.

## How to interpret the results

**Numerical precision error is not the same as model capability loss.** Reconstruction or projection error measures differences in numerical representations. Logit divergence and negative log-likelihood (NLL) measure differences in model predictions under a specified input and execution path. Task accuracy, coherent free generation, visual recognition, and closed-loop gameplay must be measured separately. Neither a low numerical error nor a higher score on a small subset proves general capability preservation or improvement.

The review covers fixed-text scoring, independent tensor reconstruction, and a small paired experiment that separates packed weights from the execution path. The paired experiment also records free generations and real gameplay screenshots.

## 1. Fixed-text evaluation

The same frozen text prompts, tokenizer and target tokens were evaluated with teacher forcing, using full-vocabulary logits. The reference uses the original BF16 checkpoint with CUDA computation and CPU parameter offload through a reference execution path, **not stock SASH**. The candidate uses the released SPX MP 3.5a weights with BasicX. Consequently, this comparison includes both weight representation and inference execution differences.

| Measurement | Original BF16 reference | MP 3.5a / BasicX |
| --- | ---: | ---: |
| WikiText-103 NLL (nat/token) | 3.7983 | 4.0377 |
| WikiText-103 perplexity (exp(NLL)) | 44.63 | 56.69 |
| MMLU-Pro direct-answer choice accuracy | 48/224 (21.43%) | 54/224 (24.11%) |

- WikiText-103: 256 sampled passages, 9,859 target tokens; 48-word prefixes and up to 32-word continuations. Token-weighted NLL increased by 0.2394 nat/token, giving a perplexity increase of 27.0%. Full-vocabulary Top-1 agreement is 64.19%; average Top-5 overlap is 61.82%; mean KL(BF16 || SPX) is 0.7986 nat.
- MMLU-Pro: 224 questions, 16 per subject across 14 subjects. The highest-scoring candidate answer letter is selected without generating a reasoning trace. Both paths answer 32 correctly and 154 incorrectly; BF16 alone answers 16 correctly and MP 3.5a alone answers 22 correctly. The difference is not statistically significant (paired exact McNemar p ≈ 0.42). This is a limited direct-answer probe, not the standard full MMLU-Pro leaderboard evaluation.
- All 480 examples are text-only fixed-token tests. No free generation or vision input was evaluated in this batch.

The perplexity increase is **not** a 27% decrease in accuracy or intelligence. The MMLU-Pro result is also not evidence that quantization improves the model. The results indicate a meaningful change in predictive distributions while the small direct-answer test does not establish a statistically significant accuracy change.

## 2. Isolated weight/projection error

We reconstructed the same named tensors from the original BF16 weights and the released mixed-precision pack. The comparison uses one CPU FP32 calculation path: 18 sampled tensors, 96 evenly spaced output rows per tensor, and 64 common seeded synthetic FP32 activation vectors per tensor. No BasicX GPU execution, KV cache, MTP, or decoding is involved.

The relative error is the normalized L2 norm, `||candidate - reference||_2 / ||reference||_2`. It is reported separately for reconstructed weight rows and their projection outputs. Cosine similarity describes the sampled projection outputs.

| Sampled tensor | Storage encoding | Weight relative error | Projection relative error | Projection cosine |
| --- | --- | ---: | ---: | ---: |
| `lm_head.weight` | INT3 | 22.87% | 23.18% | 0.9729 |
| `model.visual.blocks.0.attn.qkv.weight` | INT3 | 30.45% | 29.92% | 0.9542 |
| `model.visual.blocks.0.attn.proj.weight` | INT3 | 23.96% | 24.47% | 0.9696 |
| `model.visual.patch_embed.proj.weight` | BF16 | 0.00% | 0.00% | 1.0000 |
| `model.language_model.embed_tokens.weight` | NVFP4 | 9.51% | 9.34% | 0.9956 |
| `model.language_model.layers.22.linear_attn.in_proj_z.weight` | INT3 | 21.76% | 21.75% | 0.9761 |
| `mtp.layers.0.self_attn.q_proj.weight` | INT3 | 21.80% | 21.59% | 0.9764 |
| `model.visual.blocks.23.attn.proj.weight` | INT3 | 21.72% | 21.78% | 0.9760 |
| `model.language_model.layers.19.self_attn.v_proj.weight` | NF3_32 | 18.57% | 18.56% | 0.9826 |
| `mtp.layers.0.mlp.up_proj.weight` | NF3_32 | 16.39% | 16.37% | 0.9865 |
| `model.visual.blocks.13.attn.proj.weight` | NF3_32 | 16.61% | 16.50% | 0.9863 |
| `model.language_model.layers.22.linear_attn.in_proj_qkv.weight` | NF3_64 | 18.05% | 18.17% | 0.9834 |
| `mtp.layers.0.self_attn.v_proj.weight` | NF3_64 | 18.07% | 18.11% | 0.9835 |
| `model.visual.blocks.18.attn.proj.weight` | NF3_64 | 17.74% | 17.90% | 0.9839 |
| `model.language_model.layers.26.linear_attn.out_proj.weight` | MXFP4 | 11.73% | 11.83% | 0.9930 |
| `mtp.layers.0.self_attn.k_proj.weight` | MXFP4 | 12.11% | 12.03% | 0.9927 |
| `model.visual.blocks.21.mlp.linear_fc1.weight` | MXFP4 | 12.05% | 11.81% | 0.9930 |
| `model.language_model.layers.23.mlp.down_proj.weight` | MXFP4_W3 | 23.27% | 23.27% | 0.9727 |

The unchanged BF16 visual patch projection is a zero-error control. The sampled INT3 visual QKV and output head deserve further testing on real activations, but the table does not establish how much any tensor affects language or gameplay. The encodings are used in different tensors; this is not a controlled ranking of quantization formats.

## 3. Provenance and limitations

- Original checkpoint revision: `64536d015fde3c5b519b05b314ada4c64beb646f`; checkpoint index SHA-256: `d5c7fee99574e9a05f901282aee04fc4fc3dccf094a659df48c6b8e9f39109c3`.
- Frozen text fixture SHA-256: `f8565cca3b8e3ca3e4009e4fb4dd273644278f328010151453a362f9d3346406`.
- Sampled packed tensors were checked against their manifest hashes. The original shard hashes were taken from previously verified records; the complete original shards were not rehashed during this weight experiment. The legacy MP 3.5a manifest does not bind all four original shard hashes. Matching 455 retained BF16 tensors (24,411,616 bytes) supports checkpoint lineage but is not independent proof of every quantized tensor's origin.
- The measurements are a Stellaria Technical Preview quality review, not an independent third-party certification. The report publishes the measured summary and sample-level tensor statistics, not the proprietary runtime or complete experimental harness.
- A stock SASH versus BasicX free-generation comparison, long-history recall, visual task performance, and cross-game task completion are not established by this batch. The full 128K context capacity must not be conflated with the number of tokens actually attended to in an experiment. No general capability-retention percentage is claimed.

## 4. Matched weight and execution-path experiment

Six fixed cases covered English and Chinese instructions, a 10,346-token incident log, and real Cyberpunk 2077, World of Warcraft and Elden Ring frames. Each path used the same tokenizer, prompt and target. The frozen fixture SHA-256 is `e9129553374ff3b58ce1f0162e8c908bbd4e4261accf79d3698b3c670c9553a1`. Free generation used 18–32 tokens per case.

| Path on 100 forced target tokens | NLL (nat/token) |
| --- | ---: |
| A · Original BF16 weights, dense CPU BF16 reference | 3.5224 |
| D · MP 3.5a target weights, reconstructed once and run on the same dense CPU BF16 reference | 3.4234 |
| F · MP 3.5a target weights, BasicX Native-First on RTX 5070 | 3.4727 |

Top-1 agreement was 74% for A–D, 66% for D–F, and 62% for A–F. Mean directional KL was 0.520, 0.666, and 1.139 nat respectively. A–D isolates the target-weight representation in this reference. D–F also changes the execution backend and numerical path, including attention and state handling. These pairwise divergences do not add up to a capability score. On the three visual cases, reconstruction alone increased the forced NLL by 0.230 nat/token across 30 tokens.

Restoring the first visual attention QKV projection alone to original BF16 in the dense reference changed the visual NLL from 4.9972 to 5.0253. Elden Ring improved on the fixed continuation, and the other two cases deteriorated. This limited intervention did not support changing the released precision preset. The high sampled projection error still warrants broader sensitivity tests using real visual inputs.

Three paths produced different openings for the incident log. A identified the incident number, D mentioned an offline terminal, and F named an incorrect destination. None completed the requested answer in the allotted generation budget. The two screenshot action prompts did not complete their action protocol in any path within 32 tokens. The Cyberpunk frame elicited a motorcycle, bicycle, and generic two-wheeled-vehicle description in A, D, and F respectively. The sample is too small to infer an accuracy change or rank application capability.

The separate four-task closed-loop substitute used model-generated actions in rendered interaction tasks. Neither the baseline nor the initial universal prompt completed a task. These are simulator outcomes and do not establish live gameplay success. Stock SASH and a matched Strict packed path remain open comparisons. The released MP 3.5a weights are unchanged.

## 5. Long-history recall

Three incident logs used 32,239, 63,700, and 129,121 input tokens, including the model's message formatting. Each task asks for the current destination, exact tracking ID, and recovery instruction amid closed incident records. The complete fixture SHA-256 is `26c0a576d832cc937560a1dcefd00cee31ffdae4e3172223b0d720d2fda27c23`. Each request allowed up to 48 generated tokens.

| Actual prompt tokens | Selective history | Full retained history |
| ---: | --- | --- |
| 32,239 | Chose a closed incident | Recovered the destination and recovery instruction, but shortened the ID |
| 63,700 | Chose the wrong destination and ID | Repeated unrelated entries from the log |
| 129,121 | Chose an unrelated destination and ID | No paired measurement |

Neither tested execution mode produced an entirely correct answer. Full access helped recover two of three facts in the shorter case and did not resolve the longer case. These examples show why resident capacity and verified recall need separate qualification. The original checkpoint did not run these longer probes, so their failures cannot be assigned to quantization alone.

## 中文摘要

WikiText-103 困惑度由 44.63 升至 56.69，MMLU-Pro 直接选项评分的变化未达统计显著。六个样例对照原始 BF16、还原后的 MP 3.5a BF16 执行和 RTX 5070 原生推理。量化和运行路径都改变了输出。约 32K、64K 和 129K 的日志召回均未完整答对。较短样例的全历史路径找回两项信息，仍答错了追踪编号。首轮四种替代任务两组均未完成。现有结果无法估计整体能力保留率。

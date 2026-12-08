# SPX MP 3.5a — Quantization quality review

**Stellaria Studio · 8 December 2026 · Technical Preview**

This page reports the measurements available for the released Lumine 2 SPX MP 3.5a weight preset. MP 3.5a is one mixed-precision configuration demonstrated with Lumine 2, not a fixed precision policy or a universal SPX model format. The original model is [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2). The [published model archive and model card](https://huggingface.co/Aethra2007/Lumine2-SPX-Edition) remain under Apache 2.0; the separately distributed SDK and the standalone community projection source have their own applicable licenses.

## How to interpret the results

**Numerical precision error is not the same as model capability loss.** Reconstruction or projection error measures differences in numerical representations. Logit divergence and negative log-likelihood (NLL) measure differences in model predictions under a specified input and execution path. Task accuracy, coherent free generation, visual recognition, and closed-loop gameplay must be measured separately. Neither a low numerical error nor a higher score on a small subset proves general capability preservation or improvement.

The current review separates two experiments: (1) fixed text continuation and direct-answer scoring across two complete execution paths; (2) sampled weight reconstruction and projection on a common CPU FP32 reference path. It does not yet isolate the whole-model effect of weights from all inference-engine differences.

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

## 4. Follow-up

Future validation will compare the original model and the mixed-precision candidate with matched screenshots, system prompts, history and output budgets, separate the effect of weight representation from execution behavior where possible, and evaluate natural-language coherence, repetition, visual facts, action validity and actual task completion. Real-activation sensitivity and selective precision recovery are useful next tests. These are planned investigations, not completed results.

## 中文摘要

本次复核区分了权重量化数值误差与实际推理路径差异。WikiText-103 固定续写困惑度由 44.63 升至 56.69（+27.0%）；MMLU-Pro 直接选项评分为 48/224 对 54/224，差异不显著。独立 CPU FP32 投影实验抽查 18 个张量，首层视觉 QKV 和输出头的相对投影误差分别为 29.92% 和 23.18%，但这些数值不是模型能力损失率。当前 480 条文本样本均未进行自由生成，也未覆盖视觉输入或实际游戏任务。长上下文自然语言和官方 SASH 实际对照仍待完成，不宣称已达到某个能力保留比例。

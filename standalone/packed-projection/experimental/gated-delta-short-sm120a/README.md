# SM120a short gated-delta recurrence (experimental)

This is an independent CUDA operator for the standard gated-delta recurrence,
not a release of BasicX or a model runtime. It supports one request, one to
four causal steps, a configurable head count, and 128 key/value lanes per head.

Compile on Windows or Linux with CUDA Toolkit 13.1:

    nvcc -O3 --fmad=false -arch=sm_120a --cubin operator.cu -o operator.cubin

Launch `spx_gated_delta_short` with grid `(4, heads, 1)` and block
`(128, 1, 1)`. All arguments are contiguous CUDA device buffers:

- Query and key: FP32 `[steps, heads, 128]`, after optional L2 normalization.
  Apply the query scale `1/sqrt(128)` exactly once before the call.
- Value: BF16 `[steps, heads, 128]`. Decay is FP32 `[steps, heads]` after
  exponentiation; beta is BF16 `[steps, heads]`.
- Previous state and next state: disjoint FP32 `[heads, 128, 128]` buffers.
- Output: BF16 `[steps, heads, 128]`. Scalar arguments: signed 32-bit head
  and step counts. Output and input buffers must not alias.

The input state is never modified, so a caller can discard an unaccepted block
and run its accepted prefix against the original state. This operator does not
implement long prefill, convolution, token verification, or cache management.

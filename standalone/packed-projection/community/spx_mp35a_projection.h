/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef SPX_MP35A_PROJECTION_H
#define SPX_MP35A_PROJECTION_H
#include <cuda.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SPX_MP35A_W3 = 1,
    SPX_MP35A_FP4 = 2
} spx_mp35a_projection_kind;

typedef struct {
    CUdeviceptr ptr;
    uint64_t words;
} spx_mp35a_buffer;

/* The caller owns the module, current CUDA context and stream. The wrapper
   admits only canonical packed weights and dense FP32 output. It never
   waits, transfers, allocates, or loads a module. Every buffer uses 4-byte
   words. Keep buffers and module alive until the stream completes. */
CUresult spx_mp35a_launch(CUmodule module, CUstream stream,
    spx_mp35a_projection_kind kind, uint32_t rows, uint32_t columns,
    uint32_t width, uint32_t scale_block, float weight_multiplier,
    spx_mp35a_buffer activation, spx_mp35a_buffer weights,
    spx_mp35a_buffer scales, spx_mp35a_buffer output);

#ifdef __cplusplus
}
#endif
#endif

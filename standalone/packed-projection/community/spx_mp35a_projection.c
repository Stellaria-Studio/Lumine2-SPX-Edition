/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "spx_mp35a_projection.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    CUdeviceptr pointer;
    uint64_t elements;
} View;
_Static_assert(sizeof(CUdeviceptr) == 8 && sizeof(View) == 16 &&
               offsetof(View, elements) == 8, "64-bit CUDA Driver ABI required");

static uint64_t ceil_div(uint32_t n, uint32_t k) {
    return ((uint64_t)n + k - 1) / k;
}

/* The sealed kernel uses uint indexing. Reject oversized views before
   arithmetic in the PTX could overflow; reflect only the used span. */
static int bind(spx_mp35a_buffer b, uint64_t words, View *out) {
    if (!b.ptr || b.ptr % 4 || !words || words > UINT32_MAX ||
        b.words < words || b.ptr > UINT64_MAX - 4 * words)
        return 0;
    *out = (View){b.ptr, words};
    return 1;
}

static int overlaps(View a, View b) {
    return a.pointer < b.pointer + b.elements * 4 &&
           b.pointer < a.pointer + a.elements * 4;
}

static CUresult describe(spx_mp35a_projection_kind kind,
    uint32_t rows, uint32_t columns, uint32_t width, uint32_t scale_block,
    spx_mp35a_requirements *out, const char **entry_out, uint32_t *grid_out) {
    if (!out || !rows || !columns || !width) return CUDA_ERROR_INVALID_VALUE;
    const char *entry;
    uint32_t tile;
    uint64_t weight_pitch;
    const uint64_t groups = ceil_div(width, 32);
    if (kind == SPX_MP35A_W3 && scale_block == 32 && width % 32 == 0) {
        entry = "core_mxfp4_w3_linear_mmq_i8_indexed";
        tile = 32;
        weight_pitch = groups * 3;
    } else if (kind == SPX_MP35A_FP4 &&
               (scale_block == 16 || scale_block == 32) && width % 16 == 0) {
        entry = "core_scaled_fp4_linear_mmq_i8_tile16";
        tile = 16;
        weight_pitch = ceil_div(width, 8);
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }

    uint64_t grid = ceil_div(rows, 64) * ceil_div(columns, tile);
    uint64_t n = (uint64_t)rows * columns;
    uint64_t activation_pitch = groups * 9;
    uint64_t scale_pitch = ceil_div(width, scale_block * 4);
    /* Last launched tile computes padded rows, so the guard also constrains
       the indices that the device may form for a padded warp. */
    if (rows > UINT32_MAX - 63 || columns > UINT32_MAX - 31 ||
        width > UINT32_MAX - 127 ||
        ceil_div(rows, 64) * 64 * activation_pitch > UINT32_MAX ||
        grid > INT32_MAX)
        return CUDA_ERROR_INVALID_VALUE;

    spx_mp35a_requirements sizes = {rows * activation_pitch, columns * weight_pitch,
                                     columns * scale_pitch, n};
    if (sizes.activation_words > UINT32_MAX || sizes.weight_words > UINT32_MAX ||
        sizes.scale_words > UINT32_MAX || sizes.output_words > UINT32_MAX)
        return CUDA_ERROR_INVALID_VALUE;
    *out = sizes;
    if (entry_out) *entry_out = entry;
    if (grid_out) *grid_out = (uint32_t)grid;
    return CUDA_SUCCESS;
}

CUresult spx_mp35a_required_words(spx_mp35a_projection_kind kind,
    uint32_t rows, uint32_t columns, uint32_t width, uint32_t scale_block,
    spx_mp35a_requirements *out) {
    return describe(kind, rows, columns, width, scale_block, out, NULL, NULL);
}

CUresult spx_mp35a_launch(CUmodule module, CUstream stream,
    spx_mp35a_projection_kind kind, uint32_t rows, uint32_t columns,
    uint32_t width, uint32_t scale_block, float weight_multiplier,
    spx_mp35a_buffer activation, spx_mp35a_buffer weights,
    spx_mp35a_buffer scales, spx_mp35a_buffer output) {
    if (!module || !isfinite(weight_multiplier) || weight_multiplier <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    spx_mp35a_requirements sizes;
    const char *entry;
    uint32_t grid;
    CUresult status = describe(kind, rows, columns, width, scale_block, &sizes, &entry, &grid);
    if (status != CUDA_SUCCESS) return status;
    View a, w, s, y, unused = {0, 0};
    if (!bind(activation, sizes.activation_words, &a) ||
        !bind(weights, sizes.weight_words, &w) ||
        !bind(scales, sizes.scale_words, &s) ||
        !bind(output, sizes.output_words, &y) || overlaps(a, y) || overlaps(w, y) || overlaps(s, y))
        return CUDA_ERROR_INVALID_VALUE;

    CUfunction kernel;
    status = cuModuleGetFunction(&kernel, module, entry);
    if (status != CUDA_SUCCESS) return status;
    uint32_t count = (uint32_t)sizes.output_words, zero = 0;
    void *params[] = {&a, &w, &s, &unused, &y, &count, &rows, &columns,
                      &width, &scale_block, &zero, &zero, &zero, &zero,
                      &weight_multiplier};
    return cuLaunchKernel(kernel, grid, 1, 1, 128, 1, 1, 0, stream, params, NULL);
}

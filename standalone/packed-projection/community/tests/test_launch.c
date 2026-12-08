/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "spx_mp35a_projection.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

static int lookups, launches, fail_lookup;
static uint32_t shape[4], expected_grid;
static uint64_t lengths[4];
static const char *expected_entry;
static CUstream expected_stream;
typedef struct { CUdeviceptr ptr; uint64_t words; } TestView;

CUresult cuModuleGetFunction(CUfunction *out, CUmodule m, const char *s) {
    assert(m && !strcmp(s, expected_entry));
    lookups++;
    *out = m;
    return fail_lookup ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz, unsigned shared,
                        CUstream stream, void **p, void **extra) {
    assert(f && gx == expected_grid && gy == 1 && gz == 1);
    assert(bx == 128 && by == 1 && bz == 1 && !shared && !extra && stream == expected_stream);
    for (int i = 0; i < 4; ++i) {
        unsigned pos[] = {0, 1, 2, 4};
        TestView v;
        memcpy(&v, p[pos[i]], sizeof(v));
        assert(v.ptr && v.words == lengths[i]);
        assert(*(uint32_t *)p[6 + i] == shape[i]);
        assert(!*(uint32_t *)p[10 + i]);
    }
    TestView none;
    memcpy(&none, p[3], sizeof(none));
    assert(!none.ptr && !none.words && *(uint32_t *)p[5] == shape[0] * shape[1]);
    assert(*(float *)p[14] == 1.0f);
    launches++;
    return CUDA_SUCCESS;
}

int main(void) {
    spx_mp35a_requirements sizes;
    assert(spx_mp35a_required_words(SPX_MP35A_W3, 65, 33, 64, 32, &sizes) == CUDA_SUCCESS);
    assert(sizes.activation_words == 1170 && sizes.weight_words == 198 &&
           sizes.scale_words == 33 && sizes.output_words == 2145);
    assert(spx_mp35a_required_words(SPX_MP35A_FP4, 65, 33, 48, 16, &sizes) == CUDA_SUCCESS);
    assert(sizes.activation_words == 1170 && sizes.weight_words == 198 &&
           sizes.scale_words == 33 && sizes.output_words == 2145);
    assert(spx_mp35a_required_words(SPX_MP35A_FP4, 0, 33, 48, 16, &sizes) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_required_words(SPX_MP35A_W3, 65, 33, 48, 32, &sizes) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_required_words(SPX_MP35A_W3, UINT32_MAX, UINT32_MAX, 64, 32, &sizes) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_required_words(SPX_MP35A_W3, 65, 33, 64, 32, NULL) == CUDA_ERROR_INVALID_VALUE);
    assert(launches == 0 && lookups == 0);
    int m, s;
    expected_stream = &s;
    spx_mp35a_buffer a = {0x10000, 1170}, w = {0x20000, 198};
    spx_mp35a_buffer c = {0x30000, 33}, y = {0x40000, 2145};
    shape[0] = 65; shape[1] = 33; shape[2] = 64; shape[3] = 32;
    lengths[0] = 1170; lengths[1] = 198; lengths[2] = 33; lengths[3] = 2145;
    expected_entry = "core_mxfp4_w3_linear_mmq_i8_indexed";
    expected_grid = 4;
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, 65, 33, 64, 32, 1, a, w, c, y) == CUDA_SUCCESS);
    assert(launches == 1 && lookups == 1);
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, 65, 33, 48, 32, 1, a, w, c, y) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, 65, 33, 64, 32, NAN, a, w, c, y) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, UINT32_MAX, UINT32_MAX, 64, 32, 1, a, w, c, y) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, 65, 33, 64, 32, 1, a, w, c, (spx_mp35a_buffer){a.ptr, 2145}) == CUDA_ERROR_INVALID_VALUE);
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_W3, 65, 33, 64, 32, 1, a, w, c, (spx_mp35a_buffer){y.ptr, 2144}) == CUDA_ERROR_INVALID_VALUE);
    assert(launches == 1 && lookups == 1);

    expected_entry = "core_scaled_fp4_linear_mmq_i8_tile16";
    shape[2] = 48; shape[3] = 16;
    expected_grid = 6;
    fail_lookup = 1;
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_FP4, 65, 33, 48, 16, 1, a, w, c, y) == CUDA_ERROR_NOT_FOUND);
    assert(launches == 1 && lookups == 2);
    fail_lookup = 0;
    assert(spx_mp35a_launch(&m, &s, SPX_MP35A_FP4, 65, 33, 48, 16, 1, a, w, c, y) == CUDA_SUCCESS);
    assert(launches == 2 && lookups == 3);
    return 0;
}

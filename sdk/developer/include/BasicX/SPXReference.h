#pragma once
// Portable scalar reference. Never used for production weight materialization.
#include "BasicX/SPXTensorReaderCABI.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float basicx_spx_minifloat(uint32_t v, unsigned m, int bias) {
    unsigned exp = v >> m, mantissa = v & ((1u << m) - 1);
    return ldexpf((float)(mantissa + (exp ? (1u << m) : 0)),
                  (exp ? (int)exp : 1) - bias - (int)m);
}

// Validated dense rows. Pass pointers to the current row, including its scale row.
static inline float basicx_spx_reference_value(const char *codec, const uint8_t *words,
        const uint8_t *scales, unsigned group, double outer, uint64_t col) {
    if (!strcmp(codec, "BF16")) {
        uint32_t bits = ((unsigned)words[col*2] | (unsigned)words[col*2+1] << 8) << 16;
        float v;
        memcpy(&v, &bits, 4);
        return v;
    }
    const int nv = !strcmp(codec, "NVFP4"), mx = !strcmp(codec, "MXFP4");
    const int w3 = !strcmp(codec, "MXFP4_W3");
    const unsigned bits = nv || mx ? 4 : 3;
    uint64_t bit = col * bits, s = col / group;
    unsigned lane = words[bit/8];
    if (bit%8 + bits > 8) lane |= (unsigned)words[bit/8+1] << 8;
    unsigned code = (lane >> (bit%8)) & ((1u << bits) - 1);
    float scale;
    if (nv) {
        if (scales[s] >= 127) return NAN;
        scale = basicx_spx_minifloat(scales[s], 3, 7) * (float)outer;
    } else if (mx || w3) {
        if (scales[s] == 255) return NAN;
        scale = ldexpf(1.f, (int)scales[s]-127);
    } else {
        unsigned half = scales[s*2] | (unsigned)scales[s*2+1] << 8;
        if ((half & 0x7c00) == 0x7c00) return NAN;
        scale = basicx_spx_minifloat(half & 32767, 10, 15) * ((half & 32768) ? -1.f : 1.f);
    }
    if (!strcmp(codec,"INT3")) return ((int)(code^4u) - 4) * scale;
    static const float fp4[] = {0,.5f,1,1.5f,2,3,4,6};
    static const float nf3[] = {.117f,.351f,.625f,1};
    static const float w3levels[] = {0,1,2,4};
    const unsigned sign = 1u << (bits-1);
    const float *levels = bits == 4 ? fp4 : w3 ? w3levels : nf3;
    return (code & sign ? -scale : scale) * levels[code & (sign-1)];
}

static inline float basicx_spx_reference_at(const BasicXSPXTensorV1 *v,
        const uint8_t *w,const uint8_t *s,uint64_t row,uint64_t c) {
    uint64_t width=v->shape[v->rank-1];
    if (v->fieldCount==1)
        return basicx_spx_reference_value(v->codec,w,NULL,0,1,row*width+c);
    if (!strcmp(v->layout,"mxfp4-lanes-v1")) {
        // Eight rows per tile, interleaved low and high K32 blocks.
        uint64_t lane=((row/8*(width/64)+c/64)*8+row%8)*8+(c%32/8)*2+c%64/32;
        uint64_t scale=((row/8*(width/128)+c/128)*8+row%8)*4+c%128/32;
        return basicx_spx_reference_value(v->codec,w+3*lane,s+scale,32,1,c%8);
    }
    return basicx_spx_reference_value(v->codec,w+row*v->fields[0].stride[0],
            s+row*v->fields[1].stride[0],v->groupSize,v->tensorScale,c);
}

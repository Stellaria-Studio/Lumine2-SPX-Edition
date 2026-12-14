// SPDX-License-Identifier: Apache-2.0
// dev5, gfx11. One wave quantizes a 32-value group; the group scale and
// nearest-even INT8 rounding are identical to the public device example.
__global__ void quantize_wave(OwnedViews v) {
    unsigned element=blockIdx.x*blockDim.x+threadIdx.x;
    if(element>=v.p.d[0]*v.p.d[1]) return;
    unsigned lane=threadIdx.x&31;
    float x=v.a[element], peak=fabsf(x);
    #pragma unroll
    for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    float scale=peak/127;
    float *out=v.out+9*(element/32);
    if(!lane)*out=scale;
    ((int8_t*)(out+1))[lane]=peak?int8_t(nearbyintf(x/scale)):0;
}

// SPDX-License-Identifier: Apache-2.0
// gfx1101 op 9, 256 dimensions, 16 Q heads grouped onto 4 K/V heads.
// This adapter takes the same OwnedViews as the upstream paged attention
// kernel, including the device-resident logical-position and page tables.
// No workspace, host copies, atomics or workgroup barriers.
template<int Heads, int Batch>
__global__ void attention_online(OwnedViews v) {
  static_assert(Heads == 1 || Heads == 2 || Heads == 4);
  constexpr unsigned waves = 4;
  const unsigned lane = threadIdx.x & 31;
  const unsigned h = ((blockIdx.x * waves) + (threadIdx.x >> 5)) * Heads;
  const unsigned t = h / 16, m = v.p.d[0], cap = v.p.d[4];
  const auto *table = reinterpret_cast<const unsigned *>(v.d);
  const unsigned end = min(cap, table[t] + 1);
  float q[Heads][8], acc[Heads][8] = {};
  float peak[Heads], sum[Heads] = {};
  #pragma unroll
  for (int r = 0; r < Heads; ++r) {
    peak[r] = __uint_as_float(0xff800000u);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      q[r][i] = v.a[(h+r)*256 + i*32 + lane];
  }

  // Page numbers need not be contiguous. Every head in this wave uses
  // the same KV head and causal limit, including at the final partial page.
  for (unsigned base = 0; base < end; base += 32) {
    const unsigned page = table[m + base/32];
    if (page >= cap/32) return;
    const unsigned stop = min(32u, end - base);
    const unsigned first = (page * 32 * 4 + (h % 16)/4) * 256 + lane;
    #pragma unroll Batch
    for (unsigned p = 0; p < stop; ++p) {
      unsigned j = first + p*1024;
      float k[8], value[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        k[i] = fromBF(reinterpret_cast<const uint16_t *>(v.b)[j+i*32]);
        value[i] = fromBF(reinterpret_cast<const uint16_t *>(v.c)[j+i*32]);
      }

      // Reproduce the 128-thread reference dot product. Each lane owns
      // reference lanes l, l+32, l+64, l+96, preserving the reduction tree.
      float scores[Heads];
      #pragma unroll
      for (int r = 0; r < Heads; ++r) {
        float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          x[i] = fmaf(q[r][i], k[i], q[r][i+4] * k[i+4]);
        scores[r] = (x[0] + x[2]) + (x[1] + x[3]);
      }
      #pragma unroll
      for (int stride = 16; stride; stride >>= 1) {
        #pragma unroll
        for (int r = 0; r < Heads; ++r)
          scores[r] += __shfl_xor(scores[r], stride, 32);
      }
      #pragma unroll
      for (int r = 0; r < Heads; ++r) {
        // Pin the same rounding points as the SDK kernel. Without these,
        // clang can fold score - top into an FMA or fuse the other product
        // of acc*l + right*value when vectorizing multiple heads.
        float score = v.p.scale * scores[r];
        asm("" : "+v"(score)); // force a rounded score, no emitted instruction
        const float top = fmaxf(peak[r], score);
        // One argument of exp is zero. Preserve the original FP32 order.
        const float f = expf(-fabsf(score - peak[r]));
        const float l = score > peak[r] ? f : 1.0f;
        const float right = score > peak[r] ? 1.0f : f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[r][i] = fmaf(acc[r][i], l, right * value[i]);
        peak[r] = top;
        sum[r] = fmaf(sum[r], l, right);
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < Heads; ++r) {
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      v.out[(h+r)*256 + i*32 + lane] = acc[r][i] / sum[r];
  }
}


// SPDX-License-Identifier: Apache-2.0
// FP32 W3 projection using the SDK's per-thread product order, interleaved W3
// layout and reduction tree. Every input follows its original FP32 rounding.
// No retained addresses, external workspace or new scales.
template<int R, int C, int Split, bool Expanded=false>
__global__ void w3_packed_tile(OwnedViews v) {
    static_assert(Split==0 || Split==2 || Split==5);
    constexpr int active=32>>Split, partial=4*active;
    __shared__ float tree[R*C][partial];
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32;
    // Low positions in each wave own adjacent original thread IDs. Split high
    // bits stay in the wave so its first reductions perform strides 64,32,...
    const unsigned id=(lane/active)*(4*active)+wave*active+(lane%active);
    const unsigned first_m=blockIdx.y*R, first_n=blockIdx.x*C;
    const unsigned row_base=min(m-1,first_m);
    const unsigned lane_n=first_n%8;
    const auto *w=(const uint8_t*)v.b + (first_n/8)*(k/64)*192;
    const auto *sc=(const uint8_t*)v.c + (first_n/8)*(k/128)*32;
    float accum[R][C]{};
    for (unsigned j=id*8; j<k; j+=1024) {
        unsigned codes[C];
        float factor[C];
        #pragma unroll
        for (int c=0;c<C;c++) {
            const unsigned ix=j/128*32+(lane_n+c)*4+(j/32)%4;
            unsigned exponent=sc[ix];
            factor[c]=exponent==0 ? 0x1p-127f : exponent==255 ? 0x1p127f : __uint_as_float(exponent<<23);
            const unsigned offset=j/64*192+(lane_n+c)*24+((j/8%4)*2+j/32%2)*3;
            unsigned word;
            __builtin_memcpy(&word,w+(offset&~3u),4);
            unsigned shift=offset&3u;
            if (shift>1) {
                unsigned high;
                __builtin_memcpy(&high,w+(offset&~3u)+4,4);
                word=(word>>(shift*8))|(high<<(32-shift*8));
            } else word>>=shift*8;
            codes[c]=word;
        }
        unsigned digits[R][2];
        float scale[R];
        if constexpr (!Expanded) {
            #pragma unroll
            for (int r=0;r<R;r++) {
                unsigned row=min(m-1,row_base+r);
                const float *q=v.a+(row*(k/32)+j/32)*9;
                scale[r]=q[0];
                __builtin_memcpy(digits[r],q+1+(j%32)/4,8);
            }
        }
        #pragma unroll
        for (int i=0;i<8;i++) {
            float weights[C];
            #pragma unroll
            for (int c=0;c<C;c++)
                weights[c]=factor[c]*w3_exact_level(codes[c]>>(3*i));
            #pragma unroll
            for (int r=0;r<R;r++) {
                float a;
                if constexpr (Expanded)
                    a=v.a[min(m-1,row_base+r)*k+j+i];
                else {
                    int x=(int8_t)(digits[r][i/4]>>(8*(i%4)));
                    a=scale[r]*float(x);
                }
                #pragma unroll
                for (int c=0;c<C;c++) accum[r][c]=fmaf(weights[c],a,accum[r][c]);
            }
        }
    }

    // Parallelize the final reductions over outputs. One barrier suffices.
    #pragma unroll
    for (int r=0;r<R;r++) {
        #pragma unroll
        for (int c=0;c<C;c++) {
            float x=accum[r][c];
            #pragma unroll
            for (int s=16;s>=active;s/=2) x+=__shfl_down(x,s,32);
            if (lane<active) tree[r*C+c][wave*active+lane]=x;
        }
    }
    __syncthreads();
    if constexpr (partial==128) {
        #pragma unroll
        for (int group=0;group<R*C/4;group++) {
            unsigned pos=group*4+wave;
            float x=(tree[pos][lane]+tree[pos][lane+64])+
                    (tree[pos][lane+32]+tree[pos][lane+96]);
            #pragma unroll
            for (int s=16;s;s/=2) x+=__shfl_down(x,s,32);
            if (!lane && first_m+pos/C<m)
                w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    } else if constexpr (partial==32) {
        #pragma unroll
        for (int group=0;group<R*C/4;group++) {
            unsigned pos=group*4+wave;
            float x=tree[pos][lane];
            #pragma unroll
            for (int s=16;s;s/=2) x+=__shfl_down(x,s,32);
            if (!lane && first_m+pos/C<m)
                w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    } else {
        unsigned pos=threadIdx.x;
        if (pos<R*C && first_m+pos/C<m) {
            float x=(tree[pos][0]+tree[pos][2])+(tree[pos][1]+tree[pos][3]);
            w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    }
}



// SPDX-License-Identifier: Apache-2.0
// Insert after the reference delta in portable_device.cu, targeting gfx1101.
// One wave owns 32 consecutive columns. Keep their FP32 state in registers
// across timesteps. Broadcast the Q/K rows without changing dot-product order.
// A fresh lane read in each pass prevents hoisting all 128 key broadcasts
// across the residual calculation, which would spill the register tile.
template<int Width>
__global__ void delta_half(OwnedViews v) {
  const unsigned lane = threadIdx.x, h = blockIdx.x, j = blockIdx.y * Width + lane%Width;
  const unsigned steps = v.p.d[0], keys = v.p.d[2], heads = v.p.d[3];
  if (!steps) return;
  const unsigned group = h / (heads / keys);
  const size_t off = size_t(h) * 128 * 128 + j;
  float s[128];
#pragma unroll
  for (int i = 0; i < 128; ++i)
    s[i] = v.d[off + i * 128];

  for (unsigned t = 0; t < steps; ++t) {
    const size_t r = size_t(t) * heads + h;
    const size_t u = (size_t(t) * keys + group) * 128 + lane;
    const float *value = v.c + r * 130;
    const float decay = expf(value[129]);
    float k[4], q[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      k[b] = v.b[u + b * 32];
      q[b] = v.a[u + b * 32];
    }
    float pred = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; ++i) {
      s[i] *= decay;
      pred = fmaf(delta_read(k[i / 32], i % 32), s[i], pred);
    }
    const float residual = value[128] * (value[j] - pred);
    float y = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; ++i) {
      s[i] = fmaf(delta_read(k[i / 32], i % 32), residual, s[i]);
      y = fmaf(delta_read(q[i / 32], i % 32) * s[i], v.p.scale, y);
    }
    if(lane < Width) v.out[r * 128 + j] = y;
  }
  float *dst = v.out + size_t(steps) * heads * 128 + off;
#pragma unroll
  for (int i = 0; i < 128; ++i)
    if(lane < Width) dst[i * 128] = s[i];
}

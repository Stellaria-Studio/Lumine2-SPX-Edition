/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CUDA(call) do { \
    CUresult status = (call); \
    if (status != CUDA_SUCCESS) { \
        const char *message = NULL; \
        cuGetErrorString(status, &message); \
        fprintf(stderr, "%s: %s\n", #call, message ? message : "CUDA error"); \
        return 1; \
    } \
} while (0)

struct view {
    CUdeviceptr pointer;
    uint64_t elements;
};

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: packed_projection_smoke operator.ptx\n");
        return 2;
    }
    enum {
        rows=3, columns=18, fp4=SPX_EXPORT_CODEC==2,
        width=fp4 ? 48 : 64, groups=(width+31)/32,
        bits=fp4 ? 4 : 3, word_pitch=(width*bits+31)/32,
        block=SPX_EXPORT_CODEC==1 || SPX_EXPORT_CODEC==3 ? 64 : 32,
        positive_code=fp4 ? 2 : SPX_EXPORT_CODEC==3 ? 3 : 1,
        negative_code=fp4 ? 10 : SPX_EXPORT_CODEC==4 ? 5 : 7,
    };
    uint32_t activations[rows*groups*9]={0}, weights[columns*word_pitch]={0}, scales[columns];
    float result[rows*columns], expected[rows]={0};
    const float factor=0.25f;
    uint32_t factor_bits;
    memcpy(&factor_bits,&factor,sizeof(factor_bits));
    for (int row=0; row<rows; ++row) {
        for (int group=0; group<groups; ++group) {
            uint32_t *activation=activations+9*(row*groups+group);
            activation[0]=factor_bits;
            for (int lane=0; lane<32 && group*32+lane<width; ++lane) {
                const int value=(row+2)*(lane%7-2);
                activation[1+lane/4]|=((uint32_t)value&255u)<<(8*(lane%4));
                expected[row]+=(float)value*factor;
            }
        }
    }
    for (int column=0; column<columns; ++column) {
        scales[column]=block==32 ? 0x7f7f7f7fu : 0x3c003c00u;
        const uint32_t code=column%2 ? negative_code : positive_code;
        for (int k=0; k<width; ++k) {
            const int bit=k*bits;
            const int at=column*word_pitch+bit/32, shift=bit%32;
            weights[at]|=code<<shift;
            if (shift+bits>32) weights[at+1]|=code>>(32-shift);
        }
    }

    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction kernel;
    CUDA(cuInit(0));
    CUDA(cuDeviceGet(&device,0));
    CUDA(cuDevicePrimaryCtxRetain(&context,device));
    CUDA(cuCtxSetCurrent(context));
    CUDA(cuModuleLoad(&module,argv[1]));
    CUDA(cuModuleGetFunction(&kernel,module,SPX_EXPORT_ENTRY));
    struct view a={0,rows*groups*9}, w={0,columns*word_pitch}, scale={0,columns}, unused={0,0}, y={0,rows*columns};
    CUDA(cuMemAlloc(&a.pointer,sizeof(activations)));
    CUDA(cuMemAlloc(&w.pointer,sizeof(weights)));
    CUDA(cuMemAlloc(&scale.pointer,sizeof(scales)));
    CUDA(cuMemAlloc(&y.pointer,sizeof(result)));
    CUDA(cuMemcpyHtoD(a.pointer,activations,sizeof(activations)));
    CUDA(cuMemcpyHtoD(w.pointer,weights,sizeof(weights)));
    CUDA(cuMemcpyHtoD(scale.pointer,scales,sizeof(scales)));
    uint32_t count=rows*columns,p0=rows,p1=columns,p2=width,p3=block,zero=0;
    float outer=1.0f;
    void *params[]={&a,&w,&scale,&unused,&y,&count,&p0,&p1,&p2,&p3,&zero,&zero,&zero,&zero,&outer};
    CUDA(cuLaunchKernel(kernel,(columns+SPX_EXPORT_TILE-1)/SPX_EXPORT_TILE,1,1,
                        128,1,1,0,NULL,params,NULL));
    CUDA(cuMemcpyDtoH(result,y.pointer,sizeof(result)));

    int success=1;
    for (int i=0; i<rows*columns; ++i) {
        const float value=(i%columns)%2 ? -expected[i/columns] : expected[i/columns];
        if (!isfinite(result[i]) || fabsf(result[i]-value)>1e-5f) {
            fprintf(stderr,"Output %d: got %g, expected %g\n",i,result[i],value);
            success=0;
            break;
        }
    }
    CUDA(cuMemFree(y.pointer));
    CUDA(cuMemFree(scale.pointer));
    CUDA(cuMemFree(w.pointer));
    CUDA(cuMemFree(a.pointer));
    CUDA(cuModuleUnload(module));
    CUDA(cuCtxSetCurrent(NULL));
    CUDA(cuDevicePrimaryCtxRelease(device));
    if (success) printf("Independent CUDA projection matched %d outputs.\n",rows*columns);
    return success ? 0 : 3;
}

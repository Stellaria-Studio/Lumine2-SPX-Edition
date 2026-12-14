// SPDX-License-Identifier: Apache-2.0
// Compile the same packed rows for HIP and CUDA. No unpacked device matrix.
#include "int3.h"
#include <stdio.h>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GPU(x) hip##x
#define KEY "hip.0"
#define BX_SAMPLE_DOMAIN BASICX_BACKEND_EXTERNAL
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GPU(x) cuda##x
#define KEY "cuda.0"
#define BX_SAMPLE_DOMAIN BASICX_BACKEND_CUDA
#endif
using Stream=GPU(Stream_t);
using Event=GPU(Event_t);
static int open_queue(void *,uint64_t *q) {
    Stream s{};
    if (GPU(SetDevice)(0) || GPU(StreamCreate)(&s)) return 0;
    *q=(uint64_t)s;return 1;
}
static void close_queue(void *,uint64_t q) {GPU(StreamDestroy)((Stream)q);}
static int allocate(void *,uint64_t,uint64_t bytes,uint64_t align,void **p) {
    return align<=256 && !GPU(Malloc)(p,bytes);
}
static void retire(void *,uint64_t,void *p) {GPU(Free)(p);}
static int copy_bytes(void *,uint64_t q,void *to,const void *from,uint64_t bytes,uint32_t upload) {
    return !GPU(MemcpyAsync)(to,from,bytes,upload?GPU(MemcpyHostToDevice):GPU(MemcpyDeviceToHost),(Stream)q);
}
static int drain(void *,uint64_t q) {return !GPU(StreamSynchronize)((Stream)q);}

API int basicx_describe_device_v2(uint32_t i,BasicXDeviceCapabilityV2 *c) {
    if(i || !c || c->abiVersion!=2 || c->structBytes<sizeof(*c)) return 0;
#ifdef __HIPCC__
    hipDeviceProp_t p{};
#else
    cudaDeviceProp p{};
#endif
    int version=0;
    if(GPU(GetDeviceProperties)(&p,0) || GPU(DriverGetVersion)(&version)) return 0;
    strcpy(c->deviceKey,KEY);
#ifdef __HIPCC__
    strcpy(c->api,"hip");
    snprintf(c->architecture,sizeof(c->architecture),"%s",p.gcnArchName);
#else
    strcpy(c->api,"cuda");
    snprintf(c->architecture,sizeof(c->architecture),"sm_%d%d",p.major,p.minor);
#endif
    snprintf(c->driver,sizeof(c->driver),"%d",version);
    strcpy(c->precisions,"INT3,F32,FP16");
    c->domain=BX_SAMPLE_DOMAIN;c->queues=1;c->subgroup=p.warpSize;c->memoryBytes=p.totalGlobalMem;
    c->sharedBytesPerGroup=p.sharedMemPerBlock;
    return 1;
}
API int basicx_describe_adapter_v2(uint32_t i,BasicXDeviceAdapterV2 *a) {
    if(i || !a || a->abiVersion!=2 || a->structBytes<sizeof(*a)) return 0;
    strcpy(a->deviceKey,KEY);
    a->openQueue=open_queue;a->closeQueue=close_queue;a->allocate=allocate;
    a->releaseBuffer=retire;a->copy=copy_bytes;a->drain=drain;
    return 1;
}
template<int B> __global__ void packed(const float *x,const unsigned *w,const __half *s,
                                       float *y,int k,int n) {
    int r=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
    w+=r*(k*3/32);s+=r*((k+127)/128)*2;
    float sum=0;
    for(int j=t;j<k;j+=B) {
        unsigned bit=3*j,shift=bit%32,code=w[bit/32]>>shift;
        if(shift>29) code|=w[bit/32+1]<<(32-shift);
        sum+=x[b*k+j]*((int)((code&7)^4)-4)*__half2float(s[j/64]);
    }
    __shared__ float scratch[B];
    scratch[t]=sum;
    for(int step=B/2;step;step/=2) {
        __syncthreads();
        if(t<step) scratch[t]+=scratch[t+step];
    }
    if(!t)y[b*n+r]=scratch[0];
}
template<int B> static int execute(void *,const BasicXProviderExecution *x,uint64_t *done,char *,uint32_t) {
    if(!valid(x,BX_SAMPLE_DOMAIN) || !done || !x->nativeStream) return 0;
    Stream q=(Stream)x->nativeStream;
    const auto *v=x->inputs;
    const int n=(int)v[1].shape[0];
    *done=0;
    packed<B><<<dim3(n,(unsigned)v[0].shape[0]),B,0,q>>>((const float*)v[0].data,
        (const unsigned*)v[1].data,(const __half*)v[2].data,(float*)x->outputs->data,(int)v[0].shape[1],n);
    Event event{};
    if(GPU(GetLastError)() || GPU(EventCreate)(&event)) return 0;
    if(GPU(EventRecord)(event,q)) {GPU(EventDestroy)(event);return 0;}
    *done=(uint64_t)event;
    return 1;
}
static int wait_done(void *,uint64_t q,uint64_t done,char *,uint32_t) {
    if(!done)return drain(nullptr,q);
    bool ok=!GPU(EventSynchronize)((Event)done);
    GPU(EventDestroy)((Event)done);
    if(!ok) drain(nullptr,q);
    return ok;
}
API int basicx_describe_realization_v2(uint32_t i,BasicXRealizationV2 *r) {
    if(i>1 || !linear_claim(r,KEY,i?KEY ".int3.128":KEY ".int3.64")) return 0;
    r->threadgroup[0]=i?128:64;r->threadgroup[1]=r->threadgroup[2]=1;
    r->sharedBytesPerGroup=4*r->threadgroup[0];
    r->execution.execute=i?execute<128>:execute<64>;r->execution.waitCompletion=wait_done;
    return 1;
}

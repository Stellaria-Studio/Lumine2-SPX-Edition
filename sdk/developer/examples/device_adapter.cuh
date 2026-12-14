// SPDX-License-Identifier: Apache-2.0
#pragma once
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
    c->sharingFlags=1; // framework device pointers and borrowed streams
    return 1;
}
API int basicx_describe_adapter_v2(uint32_t i,BasicXDeviceAdapterV2 *a) {
    if(i || !a || a->abiVersion!=2 || a->structBytes<sizeof(*a)) return 0;
    strcpy(a->deviceKey,KEY);
    a->openQueue=open_queue;a->closeQueue=close_queue;a->allocate=allocate;
    a->releaseBuffer=retire;a->copy=copy_bytes;a->drain=drain;
    return 1;
}

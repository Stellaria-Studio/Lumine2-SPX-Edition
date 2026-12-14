// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <BasicX/BasicXBackendExtension.h>
#include <string.h>
#define BASICX_PACKED_LINEAR "matrix.packed_linear"
#ifdef __cplusplus
#define BX_C extern "C"
#else
#define BX_C
#endif
#ifdef _WIN32
#define API BX_C __declspec(dllexport)
#else
#define API BX_C __attribute__((visibility("default")))
#endif

static int linear_claim(BasicXRealizationV2 *r,const char *key,const char *name) {
    if (!r || r->abiVersion!=2 || r->structBytes<sizeof(*r)) return 0;
    memset(r,0,sizeof(*r));r->abiVersion=2;r->structBytes=sizeof(*r);
    strcpy(r->identifier,name);strcpy(r->deviceKey,key);
    strcpy(r->semantic,BASICX_PACKED_LINEAR);
    strcpy(r->arithmetic,"INT3xF32");strcpy(r->accumulator,"F32");
    r->inputCount=3;r->outputCount=1;r->groupSize=64;
    r->maxBatch=8;r->maxRows=262144;r->maxWidth=32768;r->widthMultiple=64;
    r->workingSetBytes=512ull<<20;
    const char *codecs[]={"F32","INT3","FP16","F32"};
    for(unsigned i=0;i<4;++i) {
        BasicXOperandV2 *op=r->operands+i;
        op->dataType=i==1||i==2 ? BasicXExternalTensorInt32 : BasicXExternalTensorFloat32;
        op->rank=2; op->alignment=4;
        strcpy(op->codec,codecs[i]);strcpy(op->layout,"dense.le.row");
    }
    r->execution.abiVersion=1;r->execution.structBytes=sizeof(r->execution);
    return 1;
}
static int valid(const BasicXProviderExecution *x,unsigned domain) {
    if (!x || x->abiVersion!=1 || x->inputCount!=3 || x->outputCount!=1 ||
        !x->inputs || !x->outputs || !x->semantic || strcmp(x->semantic,BASICX_PACKED_LINEAR)) return 0;
    const BasicXProviderTensorView *a=x->inputs,*y=x->outputs;
    int64_t m=a->shape[0],k=a->shape[1],n=y->shape[1];
    if (m<=0 || k<=0 || n<=0 || m>8 || n>262144 || k>32768 || k%64) return 0;
    int64_t rows[]={m,n,n,m},cols[]={k,k*3/32,(k+127)/128,n};
    for(unsigned i=0;i<4;++i) {
        const BasicXProviderTensorView *v=i==3 ? y : a+i;
        if (v->abiVersion!=1 || !v->data || (uintptr_t)v->data%4 || v->rank!=2 ||
            v->deviceOrdinal || v->domain!=domain || v->writable!=(i==3) ||
            v->dataType!=((i==1||i==2)?4:0) || v->shape[0]!=rows[i] || v->shape[1]!=cols[i] ||
            v->byteStrides[0]!=cols[i]*4 || v->byteStrides[1]!=4 ||
            v->extentBytes!=(uint64_t)(rows[i]*cols[i]*4)) return 0;
    }
    return 1;
}

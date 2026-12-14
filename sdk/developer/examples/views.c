// SPDX-License-Identifier: Apache-2.0
// External ABI conformance only. No device claims or scheduling hints.
#include <BasicX/BasicXBackendCall.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static int fence(void *ctx,uint64_t stream,uint64_t event,char *error,uint32_t bytes) {
    (void)ctx;(void)error;(void)bytes;
    return !stream && !event;
}
API int basicx_describe_realization_v2(uint32_t i,BasicXRealizationV2 *r) {
    static const char *ids[]={"add.strided","add.contiguous","multiply.contiguous","add.invalid","add.rank3"};
    if(i>=5 || !r || r->structBytes!=sizeof(*r) || r->abiVersion!=2)return 0;
    strcpy(r->identifier,ids[i]);strcpy(r->deviceKey,"host");
    strcpy(r->semantic,i==2?"elementwise.multiply":"elementwise.add");
    r->origin=i==2?BASICX_EXTENSION_PROVIDER:BASICX_EXTENSION_EXTERNAL;
    strcpy(r->arithmetic,"F32");strcpy(r->accumulator,"F32");
    r->inputCount=2;r->outputCount=1;
    r->workingSetBytes=32u<<20;r->scratchBytes=64;
    for(int j=0;j<3;j++) {
        strcpy(r->operands[j].codec,"F32");strcpy(r->operands[j].layout,"dense.le.row");
        r->operands[j].dataType=BasicXExternalTensorFloat32;
        r->operands[j].alignment=4;
    }
    r->execution.abiVersion=1;r->execution.structBytes=sizeof(r->execution);
    r->execution.waitCompletion=fence;
    return 1;
}
API int basicx_query_v3(void *ctx,const BasicXCallV3 *call,BasicXRequirementsV3 *need) {
    (void)ctx;
    if(!call || call->abiVersion!=3 || call->inputCount!=2 || call->outputCount!=1 || !need)return 0;
    const BasicXProviderTensorView *a=&call->views[0].tensor;
    if(!a->rank || a->rank>8 || (!strcmp(call->identifier,"add.rank3") && a->rank!=3))return 0;
    for(int k=0;k<3;k++) {
        const BasicXProviderTensorView *v=&call->views[k].tensor;
        if(v->rank!=a->rank || v->domain || call->views[k].resource.access!=(k==2?BX_WRITE:BX_READ))return 0;
        uint64_t size=4;
        for(unsigned j=a->rank;j--;) {
            if(v->shape[j]!=a->shape[j] || v->byteStrides[j]%4)return 0;
            if(strcmp(call->identifier,"add.strided") && v->byteStrides[j]!=size)return 0;
            size*=a->shape[j];
        }
    }
    need->workspaceBytes=8*a->rank;need->workspaceAlignment=8;
    return 1;
}
API int basicx_execute_v3(void *ctx,const BasicXCallV3 *call,uint64_t *done,char *err,uint32_t len) {
    (void)ctx;(void)err;(void)len;
    const BasicXCallViewV3 *v=call->views;
    const float *a=v[0].tensor.data,*b=v[1].tensor.data;
    float *out=v[2].tensor.data;
    uint64_t *dims=(uint64_t*)(uintptr_t)call->workspace.nativeHandle;
    if(!dims || call->workspace.byteLength!=8*v[0].tensor.rank)return 0;
    uint64_t n=1;
    for(unsigned i=0;i<v[0].tensor.rank;i++){dims[i]=v[0].tensor.shape[i];n*=dims[i];}
    if(!strcmp(call->identifier,"add.strided")) {
        for(uint64_t j=0;j<n;j++) {
            uint64_t pos=j,off[3]={0,0,0};
            for(unsigned i=v[0].tensor.rank;i--;) {
                for(int k=0;k<3;k++)off[k]+=(pos%dims[i])*v[k].tensor.byteStrides[i]/4;
                pos/=dims[i];
            }
            out[off[2]]=a[off[0]]+b[off[1]];
        }
    } else if(!strcmp(call->identifier,"multiply.contiguous")){
        for(uint64_t i=0;i<n;i++)out[i]=a[i]*b[i];
    } else {
        for(uint64_t i=0;i<n;i++)out[i]=a[i]+b[i];
        if(!strcmp(call->identifier,"add.invalid"))out[0]+=1;
    }
    *done=0;return 1;
}

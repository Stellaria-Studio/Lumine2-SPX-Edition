/* SPDX-License-Identifier: Apache-2.0 */
#include <BasicX/BasicXBackendRegistrationABI.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static int valid(const BasicXProviderTensorView *t) {
    return t && t->abiVersion == 1 && t->domain == BASICX_BACKEND_HOST &&
        !t->deviceOrdinal && !t->dataType && t->rank == 1 &&
        t->shape[0] > 0 && t->shape[0] <= 4096 && t->byteStrides[0] == 4 &&
        t->extentBytes == (uint64_t)t->shape[0]*4 && t->data && !((uintptr_t)t->data % 4);
}
static int execute(void *ctx, const BasicXProviderExecution *x, uint64_t *event, char *err, uint32_t len) {
    if (!x || !event || x->abiVersion != 1 || !x->semantic || strcmp(x->semantic,"example.square") ||
        x->inputCount != 1 || x->outputCount != 1 || x->nativeStream ||
        (x->parameters && *x->parameters) || (x->isCancelled && x->isCancelled(x->cancelContext))) return 0;
    const BasicXProviderTensorView *a=x->inputs,*b=x->outputs;
    if (!valid(a) || !valid(b) || a->shape[0]!=b->shape[0] || !b->writable) return 0;
    uintptr_t p=(uintptr_t)a->data,q=(uintptr_t)b->data;
    if ((p>q?p-q:q-p)<a->extentBytes) return 0;
    const float *src=a->data;
    float *dst=b->data;
    for (int i=0;i<a->shape[0];++i) dst[i]=src[i]*src[i];
    *event=0;
    return 1;
}
static int wait_done(void *ctx,uint64_t stream,uint64_t event,char *err,uint32_t len) {
    return !stream && !event;
}
API int basicx_describe_backend_v1(uint32_t index,BasicXBackendRegistrationV1 *r) {
    if (!r || index || r->abiVersion!=1 || r->structBytes<sizeof(*r)) return 0;
    memset(r,0,sizeof(*r));
    r->abiVersion=1; r->structBytes=sizeof(*r);
    strcpy(r->identifier,"example.host.square.v1"); strcpy(r->semantic,"example.square");
    strcpy(r->deviceTarget,"host"); strcpy(r->layout,"contiguous");
    strcpy(r->computePrecision,"fp32"); strcpy(r->storagePrecision,"fp32");
    r->maximumRank=1; r->workingSetBytes=32768;
    r->execution.abiVersion=1; r->execution.structBytes=sizeof(r->execution);
    r->execution.execute=execute; r->execution.waitCompletion=wait_done;
    /* The host binds its independently checked artifact digest after loading. */
    return 1;
}

// SPDX-License-Identifier: Apache-2.0
#include "int3.h"
#include <math.h>

static float step(uint16_t h) {
    unsigned exp=(h>>10)&31;
    if (exp==31) return NAN;
    return ldexpf((float)((h&1023)+(exp?1024:0)),(exp?(int)exp:1)-25)*(h&32768?-1.f:1.f);
}
static int execute(void *context,const BasicXProviderExecution *x,uint64_t *event,char *err,uint32_t len) {
    (void)err;(void)len;
    if (!valid(x,0) || !event || x->nativeStream) return 0;
    const BasicXProviderTensorView *a=x->inputs;
    const float *input=a[0].data;
    float *output=x->outputs->data;
    unsigned m=a[0].shape[0],n=a[1].shape[0],k=a[0].shape[1];
    for (unsigned b=0;b<m;++b) for(unsigned r=0;r<n;++r) {
        if (x->isCancelled && x->isCancelled(x->cancelContext)) return 0;
        const uint32_t *w=(const uint32_t*)a[1].data+r*a[1].shape[1];
        const uint32_t *s=(const uint32_t*)a[2].data+r*a[2].shape[1];
        float total=0;
        for(unsigned group=0;group<k/64;++group) {
            float sum=0;
            for(unsigned j=0;j<64;++j) {
                unsigned bit=3*(64*group+j), shift=bit%32;
                unsigned q=w[bit/32]>>shift;
                if (shift>29) q|=w[bit/32+1]<<(32-shift);
                sum+=input[b*k+64*group+j]*((int)((q&7)^4)-4);
            }
            total+=sum*step((uint16_t)(s[group/2]>>(16*(group%2))));
        }
        output[b*n+r]=context ? -total : total;
    }
    *event=0;
    return 1;
}
static int wait_done(void *ctx,uint64_t queue,uint64_t event,char *err,uint32_t n) {
    (void)ctx;(void)err;(void)n;
    return !event && !queue;
}
API int basicx_describe_realization_v2(uint32_t i,BasicXRealizationV2 *r) {
#ifdef BASICX_TEST_REJECTION
    if(i>1) return 0;
#else
    if(i) return 0;
#endif
    if(!linear_claim(r,"host",i?"negative.control":"host.int3.grouped")) return 0;
    r->execution.context=i?r:NULL;
    r->execution.execute=execute;r->execution.waitCompletion=wait_done;
    return 1;
}

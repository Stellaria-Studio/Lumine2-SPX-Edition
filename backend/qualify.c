/* SPDX-License-Identifier: Apache-2.0 */
#include <BasicX/BasicXBackendRegistrationABI.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"Failed line %d: %s\n",__LINE__,#c);return 1;} } while(0)
static int cancelled(void *c) { return 1; }
int main(int argc,char **argv) {
    CHECK(argc==2);
#ifdef _WIN32
    HMODULE h=LoadLibraryExA(argv[1],NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    CHECK(h);
    BasicXDescribeBackendV1 describe=(BasicXDescribeBackendV1)GetProcAddress(h,"basicx_describe_backend_v1");
#else
    void *h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    CHECK(h);
    BasicXDescribeBackendV1 describe=(BasicXDescribeBackendV1)dlsym(h,"basicx_describe_backend_v1");
#endif
    CHECK(describe);
    BasicXBackendRegistrationV1 r={1,sizeof(r)-1};
    CHECK(!describe(0,&r));
    r.structBytes=sizeof(r);
    CHECK(!describe(1,&r) && describe(0,&r));
    CHECK(r.abiVersion==1 && r.structBytes==sizeof(r) && !r.domain && !r.deviceOrdinal &&
          !r.tensorDataType && r.maximumRank==1 && !r.supportsInPlace &&
          r.workingSetBytes==32768 && !r.scratchBytes && !memcmp(r.semantic,"example.square",15));
    BasicXProviderCallbacks c=r.execution;
    CHECK(c.abiVersion==1 && c.structBytes==sizeof(c) && c.execute && c.waitCompletion);
    float a[4]={-1.5f,0,2,4},b[4]={0};
    BasicXProviderTensorView input={0};
    input.abiVersion=1; input.handle=1; input.extentBytes=16; input.shape[0]=4;
    input.byteStrides[0]=4; input.data=a; input.rank=1;
    BasicXProviderTensorView output=input;
    output.data=b; output.writable=1; output.handle=2;
    BasicXProviderExecution x={1,1,1,0,"qualification","trial",r.semantic,NULL,&input,&output};
    uint64_t event=0;
    char error[256]={0};
    if(c.prepare) CHECK(c.prepare(c.context,x.jobId,error,sizeof(error)));
#define RUN() c.execute(c.context,&x,&event,error,sizeof(error))
    CHECK(RUN() && c.waitCompletion(c.context,0,event,error,sizeof(error)));
    CHECK(b[0]==2.25f && b[1]==0 && b[2]==4 && b[3]==16);
    output.writable=0; CHECK(!RUN()); output.writable=1;
    output.data=a; CHECK(!RUN()); output.data=b;
    input.byteStrides[0]=8; CHECK(!RUN()); input.byteStrides[0]=4;
    input.extentBytes=12; CHECK(!RUN()); input.extentBytes=16;
    x.isCancelled=cancelled; CHECK(!RUN());
    if(c.release) c.release(c.context,x.jobId);
    puts("PASS host square V1: ABI, views, result, ownership, cancellation");
    return 0;
}

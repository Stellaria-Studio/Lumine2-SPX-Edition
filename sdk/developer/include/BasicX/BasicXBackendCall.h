// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "BasicX/BasicXBackendExtension.h"
#ifdef __cplusplus
extern "C" {
#endif

// Optional extension to realization enumeration. ABI v2 modules remain loadable.
// No C++ objects, optimizer settings or qualification bits cross the boundary.
#define BASICX_CALL_ABI 3u
enum BasicXViewAccess { BX_READ=1, BX_WRITE=2, BX_READ_WRITE=3 };
enum BasicXResourceClass { BX_ADDRESS=0, BX_NATIVE_BUFFER=1, BX_NATIVE_IMAGE=2 };
enum BasicXCallEffects { BX_EFFECT_STATE_READ=1, BX_EFFECT_STATE_WRITE=2, BX_EFFECT_EXTERNAL=4 };

typedef struct BasicXResourceV3 {
    uint32_t kind, access;
    uint64_t nativeHandle, byteOffset, byteLength, allocationBytes;
    uint64_t aliasGroup;
} BasicXResourceV3;

typedef struct BasicXCallViewV3 {
    BasicXProviderTensorView tensor;
    BasicXResourceV3 resource;
    const char *codec, *layout;
    uint32_t bitsPerValue, groupSize;
    double tensorScale;
} BasicXCallViewV3;

typedef struct BasicXCallV3 {
    uint32_t abiVersion, structBytes;
    const char *identifier, *semantic, *parameters, *deviceKey;
    uint32_t inputCount, outputCount;
    const BasicXCallViewV3 *views; // inputs followed by outputs
    const BasicXProviderExecution *invocation; // NULL during query
    BasicXResourceV3 workspace;
} BasicXCallV3;
typedef struct BasicXRequirementsV3 {
    uint32_t abiVersion, structBytes, effects, reserved;
    uint64_t workspaceBytes, workspaceAlignment;
    uint64_t sharedBytesPerGroup;
} BasicXRequirementsV3;

// Export basicx_query_v3 and basicx_execute_v3 together. Query sees shape,
// byte strides and physical encoding only. It must not submit work. Returning
// zero rejects the exact invocation. Events use the V2 waitCompletion callback.
typedef int (*BasicXQueryV3)(void *,const BasicXCallV3 *,BasicXRequirementsV3 *);
typedef int (*BasicXExecuteV3)(void *,const BasicXCallV3 *,uint64_t *,char *,uint32_t);
// Optional adapter export basicx_resource_v3. Translate an allocation token
// into a borrowed native resource. The adapter retains ownership.
typedef int (*BasicXDescribeResourceV3)(void *,void *,BasicXResourceV3 *);
#ifdef __cplusplus
}
#endif

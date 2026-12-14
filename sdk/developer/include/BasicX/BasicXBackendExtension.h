#pragma once
#include "BasicX/BasicXBackendRegistrationABI.h"
#include "BasicX/BasicXFrameworkInteropABI.h"

#ifdef __cplusplus
extern "C" {
#endif
#define BASICX_EXTENSION_VERSION 2u
#define BASICX_EXTENSION_EXTERNAL 0u
#define BASICX_EXTENSION_PROVIDER 1u
#define BASICX_EXTENSION_STSL 2u
#define BASICX_MAX_OPERANDS 8u
// Operator identifiers are supplied by the SPX catalog.

// Independent optional exports. Host initializes abiVersion and structBytes.
// deviceKey must distinguish adapter API, device and ordinal. All strings UTF-8,
// fixed identifiers printable ASCII, all callbacks non-throwing.
typedef struct BasicXDeviceCapabilityV2 {
    uint32_t abiVersion, structBytes;
    char deviceKey[96], api[32], architecture[64], driver[64];
    char precisions[128], matrixInstructions[128];
    uint32_t domain, ordinal, subgroup, queues, unifiedMemory, sharingFlags;
    uint64_t memoryBytes, bandwidthBytesSec, sharedBytesPerGroup;
} BasicXDeviceCapabilityV2;

// All allocations are requested and retired by the host. A completed copy
// is visible on the supplied queue. drain must end access even on failure.
// importBuffer is optional and borrows the source until releaseBuffer.
typedef struct BasicXDeviceAdapterV2 {
    uint32_t abiVersion, structBytes;
    char deviceKey[96];
    void *context;
    int (*openQueue)(void *, uint64_t *);
    void (*closeQueue)(void *, uint64_t);
    int (*allocate)(void *, uint64_t queue, uint64_t bytes, uint64_t alignment, void **);
    int (*importBuffer)(void *, uint64_t queue, const BasicXProviderTensorView *, void **);
    void (*releaseBuffer)(void *, uint64_t queue, void *);
    int (*copy)(void *, uint64_t queue, void *destination, const void *source,
                uint64_t bytes, uint32_t toDevice);
    int (*drain)(void *, uint64_t queue);
} BasicXDeviceAdapterV2;

typedef struct BasicXOperandV2 {
    uint32_t dataType, rank;
    char layout[48], codec[32];
    uint64_t alignment;
} BasicXOperandV2;

typedef struct BasicXRealizationV2 {
    uint32_t abiVersion, structBytes;
    char identifier[96], semantic[128], deviceKey[96];
    uint32_t origin, inputCount, outputCount, groupSize;
    BasicXOperandV2 operands[BASICX_MAX_OPERANDS]; // inputs followed by outputs
    uint64_t maxBatch, maxRows, maxWidth, widthMultiple;
    uint64_t workingSetBytes, scratchBytes, sharedBytesPerGroup;
    uint32_t registersPerThread, threadgroup[3];
    char arithmetic[48], accumulator[32];
    BasicXProviderCallbacks execution;
    // Optional canonical StSL bytes and identities, owned by module.
    const char *executionContractJson, *target, *nativeEntry, *targetPackDigest;
    const char *artifactKey, *realizationKey, *deviceCacheKey;
    const void *code;
    uint64_t codeBytes;
} BasicXRealizationV2;

typedef int (*BasicXDescribeDeviceV2)(uint32_t, BasicXDeviceCapabilityV2 *);
typedef int (*BasicXDescribeAdapterV2)(uint32_t, BasicXDeviceAdapterV2 *);
typedef int (*BasicXDescribeRealizationV2)(uint32_t, BasicXRealizationV2 *);
// Optional exports: basicx_describe_device_v2, basicx_describe_adapter_v2,
// basicx_describe_realization_v2. No policy, scores or trust flags.
#ifdef __cplusplus
}
#endif

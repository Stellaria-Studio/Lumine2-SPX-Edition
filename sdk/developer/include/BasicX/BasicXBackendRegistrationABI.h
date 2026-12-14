#pragma once
#include "BasicX/BasicXProviderExecutionABI.h"

#define BASICX_BACKEND_REGISTRATION_VERSION 1u
#define BASICX_BACKEND_HOST 0u
#define BASICX_BACKEND_METAL 2u
#define BASICX_BACKEND_CUDA 3u
#define BASICX_BACKEND_EXTERNAL 4u

#ifdef __cplusplus
extern "C" {
#endif

// One entry per exact operator realization. The module owns its context.
// The host supplies borrowed buffers and a stream through BasicXProviderExecution.
// A registration is a capability claim, never a grant or a quality certificate.
typedef struct BasicXBackendRegistrationV1 {
  uint32_t abiVersion, structBytes;
  char identifier[96], semantic[128], deviceTarget[64], layout[64];
  char storagePrecision[32], computePrecision[32], artifactSha256[65];
  uint32_t domain, deviceOrdinal, tensorDataType, maximumRank;
  uint64_t workingSetBytes, scratchBytes;
  uint32_t registersPerThread, sharedBytesPerGroup;
  uint32_t supportsComposition, supportsInPlace;
  BasicXProviderCallbacks execution;
} BasicXBackendRegistrationV1;

// Optional export supplied by the module. Return zero for an unknown index.
// The host initializes abiVersion and structBytes. Do not write beyond them.
typedef int (*BasicXDescribeBackendV1)(uint32_t index, BasicXBackendRegistrationV1 *output);

#ifdef __cplusplus
}
#endif

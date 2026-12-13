#pragma once

#include <stdint.h>

#define BASICX_PROVIDER_EXECUTION_ABI_VERSION 1u
#define BASICX_PROVIDER_TENSOR_MAX_RANK 8u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BasicXProviderTensorView {
  uint32_t abiVersion;
  uint32_t domain;
  uint32_t dataType;
  uint32_t rank;
  uint64_t handle;
  uint64_t generation;
  uint64_t mutationVersion;
  uint64_t extentBytes;
  int64_t shape[8];
  int64_t byteStrides[8];
  void *data;
  uint32_t writable;
  uint32_t deviceOrdinal;
} BasicXProviderTensorView;

// Views are borrowed for this call and through waitCompletion. Providers must
// not retain pointers beyond completion. Mutation is declared before execution.
// Streams/events are backend objects, never scheduling authorities.
// Callbacks must not throw across this C ABI. Error paths still complete and
// fence device accesses before returning from waitCompletion.
typedef struct BasicXProviderExecution {
  uint32_t abiVersion;
  uint32_t inputCount;
  uint32_t outputCount;
  uint32_t reserved;
  const char *jobId;
  const char *taskId;
  const char *semantic;
  const char *parameters;
  const BasicXProviderTensorView *inputs;
  const BasicXProviderTensorView *outputs;
  uint64_t nativeStream;
  void *cancelContext;
  int (*isCancelled)(void *context);
} BasicXProviderExecution;

typedef struct BasicXProviderCallbacks {
  uint32_t abiVersion;
  uint32_t structBytes;
  void *context;
  int (*prepare)(void *, const char *jobId, char *error, uint32_t errorBytes);
  int (*execute)(void *, const BasicXProviderExecution *,
                 uint64_t *completionEvent, char *error, uint32_t errorBytes);
  // Must consume/release its event and finish all accesses, also on failure or
  // cancellation. Returning zero indicates execution failure, not early return.
  int (*waitCompletion)(void *, uint64_t nativeStream, uint64_t completionEvent,
                        char *error, uint32_t errorBytes);
  void (*cancel)(void *, const char *jobId);
  void (*release)(void *, const char *jobId);
} BasicXProviderCallbacks;

#ifdef __cplusplus
}
#endif

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BASICX_FRAMEWORK_INTEROP_ABI_VERSION 1u
#define BASICX_FRAMEWORK_MAX_TENSOR_RANK 8u

enum BasicXFrameworkKind {
  BasicXFrameworkPyTorch = 0u,
  BasicXFrameworkONNX = 1u,
};

enum BasicXExternalTensorDataType {
  BasicXExternalTensorFloat32 = 0u,
  BasicXExternalTensorFloat16 = 1u,
  BasicXExternalTensorBFloat16 = 2u,
  BasicXExternalTensorInt64 = 3u,
  BasicXExternalTensorInt32 = 4u,
  BasicXExternalTensorInt8 = 5u,
  BasicXExternalTensorUInt8 = 6u,
  BasicXExternalTensorBool = 7u,
};

enum BasicXExternalTensorDevice {
  BasicXExternalTensorCPU = 0u,
  BasicXExternalTensorMetal = 1u,
  BasicXExternalTensorCUDA = 2u,
  BasicXExternalTensorVulkan = 3u,
  BasicXExternalTensorDirectML = 4u,
};

enum BasicXExternalTensorFlags {
  BasicXExternalTensorReadOnly = 1u << 0u,
  BasicXExternalTensorContiguous = 1u << 1u,
  BasicXExternalTensorHasExplicitStrides = 1u << 2u,
  BasicXExternalTensorBorrowed = 1u << 3u,
};

typedef void (*BasicXExternalTensorRetainFn)(void* owner);
typedef void (*BasicXExternalTensorReleaseFn)(void* owner);

/*
 * Framework adapters fill this POD descriptor without exposing PyTorch,
 * ONNX Runtime, DLPack, Metal, CUDA, or DirectML C++ objects to BasicX.
 * A provider may import the native allocation without a copy when device and
 * stream ownership are compatible. Consumers must honor sizeBytes.
 */
typedef struct BasicXExternalTensorDescriptor {
  uint32_t abiVersion;
  uint32_t sizeBytes;
  uint32_t dataType;
  uint32_t device;
  int32_t deviceIndex;
  uint32_t rank;
  uint32_t flags;
  uint32_t reserved;
  int64_t shape[BASICX_FRAMEWORK_MAX_TENSOR_RANK];
  int64_t strides[BASICX_FRAMEWORK_MAX_TENSOR_RANK];
  /* Allocation base; aliasing views use the same base plus byteOffset.
     A device-native handle denotes that backend's allocation base. */
  void* data;
  uint64_t byteOffset;
  void* nativeStream;
  void* owner;
  BasicXExternalTensorRetainFn retain;
  BasicXExternalTensorReleaseFn release;
} BasicXExternalTensorDescriptor;

enum BasicXExternalGraphFlags {
  BasicXExternalGraphInference = 1u << 0u,
  BasicXExternalGraphTraining = 1u << 1u,
  BasicXExternalGraphAllowFallback = 1u << 2u,
};

/*
 * modelData is an immutable PyTorch-export or ONNX model payload. The adapter
 * owns it for the duration of import. contentHash is an optional lowercase
 * SHA-256 string used for BasicX plan/DDC identity.
 */
typedef struct BasicXExternalGraphDescriptor {
  uint32_t abiVersion;
  uint32_t sizeBytes;
  uint32_t framework;
  uint32_t flags;
  uint32_t opsetVersion;
  uint32_t reserved;
  const void* modelData;
  uint64_t modelSizeBytes;
  const char* contentHash;
} BasicXExternalGraphDescriptor;

#ifdef __cplusplus
} /* extern "C" */
#endif

#pragma once
#include "BasicX/SPXModelContainerCABI.h"

#if defined(_WIN32) && defined(BASICX_READER_BUILD)
#define BASICX_READER_API __declspec(dllexport)
#else
#define BASICX_READER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// All pointers are borrowed until reader_close. Verified mapped data is immutable.
// Integer fields are little-endian. Dimensions are logical, strides are in bytes.
typedef struct BasicXSPXFieldV1 {
    const char *name, *dtype;
    uint64_t offset, bytes, alignment;
    uint32_t rank;
    uint64_t shape[16], stride[16];
} BasicXSPXFieldV1;

typedef struct BasicXSPXTensorV1 {
    const char *name, *codec, *scaleCodec, *layout, *sha256;
    uint64_t section, bytes;
    uint32_t rank, groupSize, fieldCount, paddingColumns;
    uint64_t shape[16];
    double tensorScale;
    const BasicXSPXFieldV1 *fields;
} BasicXSPXTensorV1;

// The parent container must outlive the reader. No second mapping.
BASICX_READER_API void *basicx_spx_reader_create_v1(const void *container);
BASICX_READER_API void basicx_spx_reader_close_v1(void *reader);
BASICX_READER_API uint64_t basicx_spx_reader_count_v1(const void *reader);
BASICX_READER_API const BasicXSPXTensorV1 *basicx_spx_reader_tensor_v1(const void *reader, uint64_t index);
BASICX_READER_API const void *basicx_spx_reader_field_v1(const void *reader, uint64_t index, uint32_t field);
// Offline reference only. 'offset' and 'count' are logical element counts.
BASICX_READER_API int basicx_spx_reader_decode_v1(const void *reader, uint64_t index, uint64_t offset,
                               uint64_t count, float *output);
BASICX_READER_API const char *basicx_spx_reader_error_v1(void);
#ifdef __cplusplus
}
#endif
#undef BASICX_READER_API

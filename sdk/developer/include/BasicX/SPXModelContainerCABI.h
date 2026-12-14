#pragma once

#include <stdint.h>

#if defined(_WIN32) && defined(BASICX_SPX_CONTAINER_BUILD)
#define BASICX_SPX_CONTAINER_API __declspec(dllexport)
#else
#define BASICX_SPX_CONTAINER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BasicXSPXSectionV1 {
    const char* name;
    const char* sha256;
    uint64_t offset;
    uint64_t bytes;
    uint32_t kind;
    uint32_t alignment;
} BasicXSPXSectionV1;

typedef struct BasicXSPXFileSectionV1 {
    const char* name;
    const char* source_path;
    const char* expected_sha256;
    uint64_t source_offset;
    uint64_t bytes;
    uint32_t kind;
    uint32_t alignment;
} BasicXSPXFileSectionV1;

// File paths are UTF-8. Names, hashes and verified views are borrowed
// read-only for the lifetime of the open handle.
BASICX_SPX_CONTAINER_API void* basicx_spx_container_open_v1(const char* path);
BASICX_SPX_CONTAINER_API void basicx_spx_container_close_v1(void* container);
BASICX_SPX_CONTAINER_API uint64_t basicx_spx_container_count_v1(const void* container);
BASICX_SPX_CONTAINER_API const char* basicx_spx_container_root_v1(const void* container);
BASICX_SPX_CONTAINER_API int basicx_spx_container_info_v1(const void* container, uint64_t section, BasicXSPXSectionV1* result);
BASICX_SPX_CONTAINER_API const void* basicx_spx_container_read_v1(const void* container, uint64_t section);
BASICX_SPX_CONTAINER_API int basicx_spx_container_write_v1(const char* path, const BasicXSPXFileSectionV1* sections, uint64_t count);
BASICX_SPX_CONTAINER_API const char* basicx_spx_container_error_v1(void);

#undef BASICX_SPX_CONTAINER_API

#ifdef __cplusplus
}
#endif

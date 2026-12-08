/* SPDX-License-Identifier: Apache-2.0 */
#ifndef BASICX_INFERENCE_H
#define BASICX_INFERENCE_H

#include <stdint.h>

#if defined(_WIN32) && defined(BASICX_INFERENCE_EXPORTS)
#define BX_INF_API __declspec(dllexport)
#elif defined(_WIN32)
#define BX_INF_API __declspec(dllimport)
#else
#define BX_INF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bx_engine bx_engine;
typedef struct bx_session bx_session;

enum bx_inference_status {
    BX_INF_OK = 0, BX_INF_PENDING = 1, BX_INF_BUFFER_TOO_SMALL = 2,
    BX_INF_INVALID = -1, BX_INF_UNAVAILABLE = -2, BX_INF_BUSY = -3, BX_INF_NOT_FOUND = -4
};

enum bx_request_flags { BX_ACTION_ONLY = 1, BX_REASONING_CONTEXT = 2 };
enum bx_capability_flags {
    BX_SUPPORTS_ACTION_ONLY = 1, BX_SUPPORTS_REASONING = 2, BX_SUPPORTS_SSE = 4,
    BX_SUPPORTS_RAW_FRAME = 8, BX_SUPPORTS_EXECUTION_FEEDBACK = 16
};
enum bx_image_format { BX_PNG = 1, BX_JPEG = 2, BX_RGB = 3, BX_RGBA = 4, BX_BGRA = 5 };
enum bx_action_outcome { BX_EXECUTED = 1, BX_NO_PROGRESS = 2, BX_REJECTED = 3, BX_SKIPPED = 4 };

typedef struct bx_engine_config {
    uint32_t size;
    uint32_t api_version;
    uint32_t loopback_port;
    uint32_t timeout_ms;
} bx_engine_config;

typedef struct bx_capabilities {
    uint32_t size;
    uint32_t context_tokens;
    uint32_t flags;
    uint32_t max_image_bytes;
    uint32_t max_output_tokens;
} bx_capabilities;

typedef struct bx_session_config {
    uint32_t size;
    uint32_t system_prompt_bytes;
    const char *system_prompt_utf8;
} bx_session_config;

typedef struct bx_request {
    uint32_t size;
    uint32_t flags;
    uint32_t image_format;
    uint32_t image_bytes;
    const uint8_t *image;
    const char *followup_utf8;
    uint32_t followup_bytes;
    uint32_t max_tokens;
    uint64_t observation_index;
} bx_request;

/* Like bx_request, with RGB/RGBA/BGRA rows. The last row includes padding.
   request.image_bytes must equal height * stride. */
typedef struct bx_frame_request {
    uint32_t size;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    bx_request request;
} bx_frame_request;

typedef struct bx_completion {
    uint32_t size;
    uint32_t http_status;  /* Zero for transport failure. */
    uint32_t response_bytes;
    uint32_t cancelled;
    double elapsed_ms;
} bx_completion;

typedef struct bx_metrics {
    uint32_t size;
    uint32_t in_flight;
    uint64_t submitted;
    uint64_t completed;
    uint64_t failed;
    uint64_t cancelled;
    double last_round_trip_ms;
} bx_metrics;

/* Version 1 connects to an already-running BasicX service on 127.0.0.1.
   Set size fields to sizeof(the corresponding structure). Prompt and image
   inputs are copied before return. The service owns one active context. */
BX_INF_API uint32_t bx_get_api_version(void);
BX_INF_API int bx_engine_create(const bx_engine_config *config, bx_engine **engine);
BX_INF_API int bx_engine_get_capabilities(bx_engine *engine, bx_capabilities *capabilities);
BX_INF_API void bx_engine_destroy(bx_engine *engine);
BX_INF_API int bx_session_create(bx_engine *engine, const bx_session_config *config, bx_session **session);
BX_INF_API int bx_session_submit(bx_session *session, const bx_request *request, uint64_t *request_id);
BX_INF_API int bx_session_submit_frame(bx_session *session, const bx_frame_request *frame, uint64_t *request_id);
/* A complete result can be read again until the next submit or reset.
   Output is UTF-8 JSON with response_bytes bytes; no trailing NUL is required. */
BX_INF_API int bx_session_poll(bx_session *session, uint64_t request_id, bx_completion *completion,
                               char *response_utf8, uint32_t capacity);
/* OK means cancellation was accepted before commit; read terminal state with poll. */
BX_INF_API int bx_session_cancel(bx_session *session, uint64_t request_id);
/* Report what happened to a completed action before replacing it with a new
   submit or resetting. Repeating the same outcome is safe. */
BX_INF_API int bx_session_report_action(bx_session *session, uint64_t request_id, uint32_t outcome);
BX_INF_API int bx_session_reset(bx_session *session);
BX_INF_API int bx_session_get_metrics(bx_session *session, bx_metrics *metrics);
BX_INF_API void bx_session_destroy(bx_session *session);

#ifdef __cplusplus
}
#endif
#endif

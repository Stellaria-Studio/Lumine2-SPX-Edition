#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef BASICX_LIVE_EXPORTS
#define BX_LIVE_API __declspec(dllexport)
#else
#define BX_LIVE_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bx_live_session bx_live_session;

enum bx_live_result {
    BX_LIVE_OK = 0,
    BX_LIVE_INVALID = -1,
    BX_LIVE_UNAVAILABLE = -2
};

enum bx_live_phase {
    BX_LIVE_ATTACHING = 0,
    BX_LIVE_READY = 1,
    BX_LIVE_LOADING = 2,
    BX_LIVE_RUNNING = 3,
    BX_LIVE_PAUSED = 4,
    BX_LIVE_STOPPED = 5,
    BX_LIVE_FAILED = 6
};

enum bx_live_thinking_state {
    BX_LIVE_THINKING_IDLE = 0,
    BX_LIVE_THINKING_STREAMING = 1,
    BX_LIVE_THINKING_COMPLETE = 2,
    BX_LIVE_THINKING_DISCARDED = 3
};

typedef struct bx_live_options {
    uint32_t size;
    float temperature;
    float top_p;
    float action_deadline_ms;
    float thinking_budget_ms;
    uint32_t observation_height; /* 0 uses the release profile; 360 and 720 are fixed. */
    uint32_t capture_cursor;     /* 0 hides the cursor; 1 includes it. */
} bx_live_options;

typedef struct bx_live_snapshot {
    uint32_t size;
    uint32_t phase;
    uint32_t capture_ready;
    uint32_t input_enabled;
    char status_utf8[384];
    char action_utf8[2048];
    char thinking_utf8[2048];
    uint32_t action_sequence;
    uint32_t thinking_sequence;
    uint32_t context_tokens;
    uint32_t context_capacity;
    float inference_ms;
    float input_ms;
    uint32_t turns;
    uint32_t graph_fallbacks;
    uint32_t thinking_state;
    uint32_t thinking_tokens;
    char thinking_detail_utf8[8192];
} bx_live_snapshot;

/* One caller thread per session. The selected HWND must remain owned by the
   same process. Capture attaches immediately; the first prompt starts work. */
BX_LIVE_API int bx_live_open(uintptr_t window, bx_live_session **session);
/* Desktop 0B01.2+. After explicit local consent, attach to a paired server
   using the absolute client.json path. Input is restricted to this window.
   The first task resets this client's inference context. */
BX_LIVE_API int bx_live_open_paired(uintptr_t window, const wchar_t *config, bx_live_session **session);
/* A valid UTF-8 task or follow-up, at most 4096 bytes. */
BX_LIVE_API int bx_live_prompt(bx_live_session *session, const char *prompt, uint32_t bytes);
/* Pause releases tracked controls. Resume waits for a fresh observation. */
BX_LIVE_API int bx_live_set_enabled(bx_live_session *session, uint32_t enabled);
/* Sampling and budgets apply at a turn boundary. Set capture options before
   the initial prompt to use them for that session's observation graph. */
BX_LIVE_API int bx_live_set_options(bx_live_session *session, const bx_live_options *options);
BX_LIVE_API int bx_live_poll(bx_live_session *session, bx_live_snapshot *snapshot);
/* Stops the private session and releases it. May wait for retirement. */
BX_LIVE_API void bx_live_close(bx_live_session *session);

#ifdef __cplusplus
}
#endif

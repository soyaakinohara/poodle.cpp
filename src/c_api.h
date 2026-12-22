#pragma once
#include <stdint.h>

#ifdef _WIN32
  #ifdef GLIMMER_BUILD_DLL
    #define GLIMMER_API __declspec(dllexport)
  #else
    #define GLIMMER_API __declspec(dllimport)
  #endif
#else
  #define GLIMMER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* glimmer_handle;

GLIMMER_API glimmer_handle glimmer_create(
    const char* model_path,
    const char* dflash_path,
    const char* cvec_path,
    float cvec_dose,
    int max_ctx,
    int use_cuda_graph
);

GLIMMER_API glimmer_handle glimmer_create_ex(
    const char* model_path,
    const char* dflash_path,
    const char* cvec_path,
    float cvec_dose,
    const char* mmproj_path,
    int max_ctx,
    int tp_size,
    int use_cuda_graph
);

GLIMMER_API int  glimmer_has_vision(glimmer_handle h);
GLIMMER_API float glimmer_get_live_prefill_tps(glimmer_handle h);
GLIMMER_API void glimmer_cancel(glimmer_handle h);
GLIMMER_API void glimmer_clear_cancel(glimmer_handle h);
GLIMMER_API int  glimmer_prefill_tokens_chunk(glimmer_handle h, const int* tokens, int n_tokens, int is_last);
GLIMMER_API int  glimmer_prefill_image(glimmer_handle h, const float* rgb_hwc, int width, int height, int is_last, int* out_n_tokens);

GLIMMER_API void glimmer_destroy(glimmer_handle h);
GLIMMER_API void glimmer_reset(glimmer_handle h);
GLIMMER_API int  glimmer_prefill(glimmer_handle h, const int* tokens, int n_tokens);
GLIMMER_API int  glimmer_prefill_cached(glimmer_handle h, const int* tokens, int n_tokens, int* out_cached_tokens);
GLIMMER_API int  glimmer_decode_step(glimmer_handle h, int token_id);
GLIMMER_API int  glimmer_decode_dflash_step(glimmer_handle h, int anchor_token, int* out_tokens, int* out_drafted);
GLIMMER_API void glimmer_get_last_logits(glimmer_handle h, float* out_logits);
GLIMMER_API int  glimmer_sample_last_logits(glimmer_handle h, float temp, float top_p, int top_k, uint64_t seed);
GLIMMER_API int  glimmer_sample_last_logits_ex(
    glimmer_handle h,
    float temp,
    float top_p,
    int top_k,
    float min_p,
    float repeat_penalty,
    const int* recent_tokens,
    int n_recent,
    uint64_t seed
);

#ifdef __cplusplus
}
#endif

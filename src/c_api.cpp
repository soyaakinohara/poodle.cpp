#define GLIMMER_BUILD_DLL
#include "c_api.h"
#include "engine.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>

extern "C" {

glimmer_handle glimmer_create_ex(
    const char* model_path,
    const char* dflash_path,
    const char* cvec_path,
    float cvec_dose,
    const char* mmproj_path,
    int max_ctx,
    int tp_size,
    int use_cuda_graph
) {
    auto* eng = new glimmer::GlimmerEngine();
    glimmer::EngineConfig cfg;
    cfg.model_path     = model_path ? model_path : "";
    cfg.dflash_path    = dflash_path ? dflash_path : "";
    cfg.cvec_path      = cvec_path ? cvec_path : "";
    cfg.mmproj_path    = mmproj_path ? mmproj_path : "";
    cfg.cvec_dose      = cvec_dose;
    cfg.max_ctx        = (max_ctx > 0) ? max_ctx : 32768;
    cfg.tp_size        = (tp_size == 1) ? 1 : 2;
    cfg.use_cuda_graph = (use_cuda_graph != 0);
    try {
        if (!eng->init(cfg)) {
            delete eng;
            return nullptr;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[Engine] EXCEPTION during init: %s\n", e.what());
        delete eng;
        return nullptr;
    } catch (...) {
        fprintf(stderr, "[Engine] UNKNOWN EXCEPTION during init!\n");
        delete eng;
        return nullptr;
    }
    return static_cast<glimmer_handle>(eng);
}

glimmer_handle glimmer_create(
    const char* model_path,
    const char* dflash_path,
    const char* cvec_path,
    float cvec_dose,
    int max_ctx,
    int use_cuda_graph
) {
    return glimmer_create_ex(model_path, dflash_path, cvec_path, cvec_dose, "", max_ctx, 2, use_cuda_graph);
}

int glimmer_has_vision(glimmer_handle h) {
    if (!h) return 0;
    return static_cast<glimmer::GlimmerEngine*>(h)->vision_enabled() ? 1 : 0;
}

float glimmer_get_live_prefill_tps(glimmer_handle h) {
    if (!h) return 0.0f;
    return static_cast<glimmer::GlimmerEngine*>(h)->live_prefill_tps();
}

void glimmer_cancel(glimmer_handle h) {
    if (h) static_cast<glimmer::GlimmerEngine*>(h)->request_cancel();
}

void glimmer_clear_cancel(glimmer_handle h) {
    if (h) static_cast<glimmer::GlimmerEngine*>(h)->clear_cancel();
}

int glimmer_prefill_tokens_chunk(glimmer_handle h, const int* tokens, int n_tokens, int is_last) {
    if (!h || !tokens || n_tokens <= 0) return 0;
    std::vector<int> vec(tokens, tokens + n_tokens);
    return static_cast<glimmer::GlimmerEngine*>(h)->prefill_tokens_chunk(vec, is_last != 0);
}

int glimmer_prefill_image(glimmer_handle h, const float* rgb_hwc, int width, int height, int is_last, int* out_n_tokens) {
    if (!h || !rgb_hwc || width <= 0 || height <= 0) {
        if (out_n_tokens) *out_n_tokens = 0;
        return 0;
    }
    return static_cast<glimmer::GlimmerEngine*>(h)->prefill_image(rgb_hwc, width, height, is_last != 0, out_n_tokens);
}

void glimmer_destroy(glimmer_handle h) {
    if (h) delete static_cast<glimmer::GlimmerEngine*>(h);
}

void glimmer_reset(glimmer_handle h) {
    if (h) static_cast<glimmer::GlimmerEngine*>(h)->reset_kv();
}

int glimmer_prefill(glimmer_handle h, const int* tokens, int n_tokens) {
    if (!h || !tokens || n_tokens <= 0) return 0;
    std::vector<int> vec(tokens, tokens + n_tokens);
    return static_cast<glimmer::GlimmerEngine*>(h)->prefill(vec);
}

int glimmer_prefill_cached(glimmer_handle h, const int* tokens, int n_tokens, int* out_cached_tokens) {
    if (!h || !tokens || n_tokens <= 0) {
        if (out_cached_tokens) *out_cached_tokens = 0;
        return 0;
    }
    std::vector<int> vec(tokens, tokens + n_tokens);
    int cached = 0;
    int tok = static_cast<glimmer::GlimmerEngine*>(h)->prefill_cached(vec, cached);
    if (out_cached_tokens) *out_cached_tokens = cached;
    return tok;
}

int glimmer_decode_step(glimmer_handle h, int token_id) {
    if (!h) return 0;
    return static_cast<glimmer::GlimmerEngine*>(h)->decode_step(token_id);
}

int glimmer_decode_dflash_step(glimmer_handle h, int anchor_token, int* out_tokens, int* out_drafted) {
    if (!h || !out_tokens) return 0;
    std::vector<int> acc;
    int drafted = 0;
    int got = static_cast<glimmer::GlimmerEngine*>(h)->decode_dflash_step(anchor_token, acc, drafted);
    for (int i = 0; i < got; ++i) out_tokens[i] = acc[i];
    if (out_drafted) *out_drafted = drafted;
    return got;
}

void glimmer_get_last_logits(glimmer_handle h, float* out_logits) {
    if (!h || !out_logits) return;
    std::vector<float> tmp;
    static_cast<glimmer::GlimmerEngine*>(h)->copy_last_logits_to_host(tmp);
    std::copy(tmp.begin(), tmp.end(), out_logits);
}

int glimmer_sample_last_logits_ex(
    glimmer_handle h,
    float temp,
    float top_p,
    int top_k,
    float min_p,
    float repeat_penalty,
    const int* recent_tokens,
    int n_recent,
    uint64_t seed
) {
    if (!h) return 0;
    std::vector<float> logits;
    static_cast<glimmer::GlimmerEngine*>(h)->copy_last_logits_to_host(logits);
    int V = (int)logits.size();

    if (repeat_penalty > 1.0f && recent_tokens && n_recent > 0) {
        std::vector<int> uniq(recent_tokens, recent_tokens + n_recent);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int tid : uniq) {
            if (tid >= 0 && tid < V) {
                if (logits[tid] > 0.0f) logits[tid] /= repeat_penalty;
                else logits[tid] *= repeat_penalty;
            }
        }
    }

    if (temp <= 1e-5f || top_k == 1) {
        return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    int k = (top_k > 0 && top_k < V) ? top_k : 256;
    std::vector<std::pair<float, int>> cands(V);
    for (int i = 0; i < V; ++i) cands[i] = {logits[i], i};
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cands.resize(k);

    float max_l = cands[0].first;
    float sum_p = 0.0f;
    std::vector<float> probs(k);
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((cands[i].first - max_l) / temp);
        sum_p += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum_p;

    // Min-P filtering (relative to top-1 probability)
    if (min_p > 0.0f && min_p < 1.0f && !probs.empty()) {
        float thresh = probs[0] * min_p;
        int cut = 1;
        for (int i = 1; i < (int)probs.size(); ++i) {
            if (probs[i] >= thresh) cut = i + 1;
            else break;
        }
        probs.resize(cut);
        cands.resize(cut);
        float renorm = 0.0f;
        for (float p : probs) renorm += p;
        for (float& p : probs) p /= renorm;
    }

    // Top-P (nucleus) filtering
    if (top_p > 0.0f && top_p < 1.0f && !probs.empty()) {
        float cum = 0.0f;
        int cut = (int)probs.size();
        for (int i = 0; i < (int)probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
        probs.resize(cut);
        cands.resize(cut);
        float renorm = 0.0f;
        for (float p : probs) renorm += p;
        for (float& p : probs) p /= renorm;
    }

    std::mt19937_64 rng(seed ? seed : std::random_device{}());
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (size_t i = 0; i < probs.size(); ++i) {
        u -= probs[i];
        if (u <= 0.0) return cands[i].second;
    }
    return cands[0].second;
}

int glimmer_sample_last_logits(glimmer_handle h, float temp, float top_p, int top_k, uint64_t seed) {
    return glimmer_sample_last_logits_ex(h, temp, top_p, top_k, 0.0f, 1.0f, nullptr, 0, seed);
}

} // extern "C"

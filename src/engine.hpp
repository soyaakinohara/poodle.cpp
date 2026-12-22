#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <atomic>
#include <string>
#include <vector>
#include "model_config.hpp"
#include "vision.hpp"

namespace glimmer {

struct EngineConfig {
    std::string model_path;
    std::string dflash_path;      // optional dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
    std::string cvec_path;        // optional alesha-pro refusal-direction.gguf
    std::string mmproj_path;      // optional mmproj-Muse-Glimmer-1.5-30B-*.gguf
    float       cvec_dose = 0.0f; // e.g. 1.0f
    int         max_ctx   = 32768; // configurable up to 524288+ (SWA layers always 4096-slot ring)
    int         max_prefill_chunk = 2048;
    int         tp_size   = 2;    // 1 (single GPU, e.g. RTX 5090) or 2 (dual GPU TP=2)
    bool        use_cuda_graph = true;
};

struct DFlashLayerWeights {
    Q4KMatrixSoA wq, wk, wv, wo;
    Q4KMatrixSoA ffn_gate, ffn_up, ffn_down;
    float*    attn_norm      = nullptr;
    float*    ffn_norm       = nullptr;
    float*    attn_q_norm    = nullptr;
    float*    attn_k_norm    = nullptr;
    float*    attn_conv_base = nullptr; // [2, 2, HIDDEN_DIM]
    float*    ffn_conv_base  = nullptr; // [2, 2, HIDDEN_DIM]
    half*     attn_conv_proj = nullptr; // Pre-converted FP16 [DF_CONV_PROJ_DIM, HIDDEN_DIM]
    half*     ffn_conv_proj  = nullptr; // Pre-converted FP16 [DF_CONV_PROJ_DIM, HIDDEN_DIM]
};

struct DFlashState {
    bool enabled = false;
    Q4KMatrixSoA fc;                      // [HIDDEN_DIM, 5 * HIDDEN_DIM]
    float*    enc_out_norm    = nullptr;  // [HIDDEN_DIM]
    float*    out_norm        = nullptr;  // [HIDDEN_DIM]
    half*     selector_hidden = nullptr;  // Pre-converted FP16 [DF_SELECTOR_RANK, HIDDEN_DIM]
    // Keep selector_prev & selector_next in host RAM (saves 206 MB VRAM, 10us CPU walk!)
    std::vector<uint16_t> h_sel_prev;     // BF16 [VOCAB_SIZE, DF_SELECTOR_RANK]
    std::vector<uint16_t> h_sel_next;     // BF16 [VOCAB_SIZE, DF_SELECTOR_RANK]

    DFlashLayerWeights layers[DF_NUM_LAYERS];
    half* k_cache[DF_NUM_LAYERS] = {};    // [SWA_WINDOW, DF_KV_DIM]
    half* v_cache[DF_NUM_LAYERS] = {};    // [SWA_WINDOW, DF_KV_DIM]
    half* k_snap[DF_NUM_LAYERS]  = {};    // [SWA_WINDOW, DF_KV_DIM] prompt-cache snapshot
    half* v_snap[DF_NUM_LAYERS]  = {};    // [SWA_WINDOW, DF_KV_DIM] prompt-cache snapshot

    // GPU0 activation buffers
    int*        d_block_ids = nullptr; // [DF_BLOCK_SIZE]
    half*       d_inp_g     = nullptr; // [DF_BLOCK_SIZE, HIDDEN_DIM]
    half*       d_res       = nullptr; // [DF_BLOCK_SIZE, HIDDEN_DIM]
    half*       d_norm      = nullptr; // [DF_BLOCK_SIZE, HIDDEN_DIM]
    half*       d_conv_dyn  = nullptr; // [DF_BLOCK_SIZE, DF_CONV_PROJ_DIM]
    half*       d_conv_out  = nullptr; // [DF_BLOCK_SIZE, HIDDEN_DIM]
    half*       d_q         = nullptr; // [DF_BLOCK_SIZE, DF_Q_DIM]
    half*       d_k         = nullptr; // [DF_BLOCK_SIZE, DF_KV_DIM]
    half*       d_v         = nullptr; // [DF_BLOCK_SIZE, DF_KV_DIM]
    half*       d_attn_out  = nullptr; // [DF_BLOCK_SIZE, DF_Q_DIM]
    half*       d_wo_out    = nullptr; // [DF_BLOCK_SIZE, HIDDEN_DIM]
    half*       d_ffn_mid   = nullptr; // [DF_BLOCK_SIZE, FFN_DIM]
    half*       d_ffn_g     = nullptr; // [DF_BLOCK_SIZE, FFN_DIM]
    half*       d_ffn_u     = nullptr; // [DF_BLOCK_SIZE, FFN_DIM]
    half*       d_sel_gate  = nullptr; // [DF_BLOCK_SIZE, DF_SELECTOR_RANK]
    half*       d_bf16_scr  = nullptr; // [DF_CONV_PROJ_DIM, HIDDEN_DIM] (22 MB)
    block_q8_1* d_q8_df     = nullptr; // [DF_BLOCK_SIZE, (5*HIDDEN_DIM)/32]

    // Per-GPU top-16 buffers for TP=2 draft lm_head (15 positions x 16)
    int*   d_topk_idx[TP_SIZE] = {};
    float* d_topk_val[TP_SIZE] = {};
    int*   h_topk_idx[TP_SIZE] = {};
    float* h_topk_val[TP_SIZE] = {};
    half*  h_sel_gate          = nullptr; // host-pinned [DF_BLOCK_SIZE, DF_SELECTOR_RANK]
    cudaGraph_t     draft_graph[TP_SIZE] = {};
    cudaGraphExec_t draft_exec[TP_SIZE]  = {};
    bool            draft_captured       = false;
    int*            h_block_ids          = nullptr; // host-pinned [DF_BLOCK_SIZE]
};

struct LayerWeights {
    Q4KMatrixSoA qkv_gate; // [TP_QKV_GATE_DIM, HIDDEN_DIM/256]
    Q4KMatrixSoA wo;       // [HIDDEN_DIM, TP_Q_DIM/256]
    Q4KMatrixSoA ffn_gate; // [TP_FFN_DIM, HIDDEN_DIM/256]
    Q4KMatrixSoA ffn_up;   // [TP_FFN_DIM, HIDDEN_DIM/256]
    Q4KMatrixSoA ffn_down; // [HIDDEN_DIM, TP_FFN_DIM/256]

    float* attn_norm      = nullptr; // [HIDDEN_DIM]
    float* attn_post_norm = nullptr; // [HIDDEN_DIM]
    float* attn_q_norm    = nullptr; // [HEAD_DIM]
    float* attn_k_norm    = nullptr; // [HEAD_DIM]
    float* ffn_norm       = nullptr; // [HIDDEN_DIM]
    float* ffn_post_norm  = nullptr; // [HIDDEN_DIM]
    float* cvec_dir       = nullptr; // [HIDDEN_DIM] (nullable)
};

struct GPUState {
    int rank = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    float* d_fp8_scales = nullptr; // [2]: {scale_W, scale_X} for FP8 cublasLtMatmul

    // Model weights
    block_q4_K*  tok_embd = nullptr; // GPU0 only (AoS for row lookup)
    Q4KMatrixSoA lm_head;            // [TP_VOCAB_SIZE, HIDDEN_DIM/256]
    float*       out_norm = nullptr; // [HIDDEN_DIM]
    LayerWeights layers[NUM_LAYERS];

    // KV Cache (SWA: FP16, Global: Q4_0)
    half* k_cache[NUM_LAYERS] = {};
    half* v_cache[NUM_LAYERS] = {};
    half* swa_k_snap[NUM_LAYERS] = {}; // SWA-only prompt-cache snapshot (40.9 MB/GPU)
    half* swa_v_snap[NUM_LAYERS] = {};
    int   kv_cap[NUM_LAYERS]  = {};

    // Activation buffers (sized for max_prefill_chunk)
    int*        d_token_ids = nullptr; // [max_chunk]
    int*        d_pos       = nullptr; // [1]
    half*       d_res       = nullptr; // [max_chunk, HIDDEN_DIM]
    half*       d_norm      = nullptr; // [max_chunk, HIDDEN_DIM]
    half*       d_qkv_gate  = nullptr; // [max_chunk, TP_QKV_GATE_DIM]
    half*       d_attn_out  = nullptr; // [max_chunk, TP_Q_DIM]
    half*       d_partial   = nullptr; // [max_chunk, HIDDEN_DIM]
    half*       d_ffn_mid   = nullptr; // [max_chunk, TP_FFN_DIM]
    half*       d_ffn_gate  = nullptr; // [max_chunk, TP_FFN_DIM] (for M > 1)
    half*       d_ffn_up    = nullptr; // [max_chunk, TP_FFN_DIM] (for M > 1)
    half*       d_logits    = nullptr; // [max_chunk, TP_VOCAB_SIZE]
    int*        d_argmax_i  = nullptr; // [max_chunk]
    float*      d_argmax_v  = nullptr; // [max_chunk]
    block_q8_1* d_q8_buf    = nullptr; // [max_chunk, TP_FFN_DIM / 32]

    // Device staging buffers for M>=64 Q4_0 DMA AllReduce
    uint8_t* d_ar_send = nullptr; // [max_chunk * Q4_AR_ROW_BYTES]
    uint8_t* d_ar_recv = nullptr; // [max_chunk * Q4_AR_ROW_BYTES]

    // FP16 scratch for M > 16 prefill cublasGemmEx (sized for max matrix = TP_FFN_DIM * HIDDEN_DIM)
    half*  d_scratch_f16 = nullptr;

    // CUDA Graphs for M=1 decode and M=16 DFlash-2 verification!
    cudaGraph_t     decode_graph = nullptr;
    cudaGraphExec_t decode_exec  = nullptr;
    bool            graph_captured = false;
    cudaGraph_t     verify_graph = nullptr;
    cudaGraphExec_t verify_exec  = nullptr;
    bool            verify_captured = false;

    // DFlash-2 target feature capture buffer (GPU0 only): [max_chunk, 5 * HIDDEN_DIM]
    half*  d_target_feats = nullptr;
};

class GlimmerEngine {
public:
    GlimmerEngine() = default;
    ~GlimmerEngine();

    bool init(const EngineConfig& cfg);
    void shutdown();

    void reset_kv();
    int  current_pos() const { return pos_; }

    // Prefill prompt tokens (returns greedy next token ID, and optionally top logits)
    int prefill(const std::vector<int>& tokens);

    // Prefill with automatic prefix KV cache reuse (sets out_cached_tokens to reused prefix length)
    int prefill_cached(const std::vector<int>& tokens, int& out_cached_tokens);

    // Multimodal chunked prefill helpers (append text tokens or preprocessed RGB image embeddings)
    int prefill_tokens_chunk(const std::vector<int>& tokens, bool is_last);
    int prefill_image(const float* rgb_hwc, int width, int height, bool is_last, int* out_n_tokens = nullptr);

    // Decode 1 token (uses CUDA Graph if enabled!)
    int decode_step(int token_id);

    // DFlash-2 speculative decode step: drafts 15 tokens, verifies 16 on TP=1/2, returns 1..16 accepted tokens!
    // Returns number of accepted tokens (appended to out_tokens) and sets out_drafted = 15.
    int decode_dflash_step(int anchor_token, std::vector<int>& out_tokens, int& out_drafted);

    bool dflash_enabled() const { return df_.enabled; }
    bool vision_enabled() const { return vision_.enabled(); }
    int  tp_size() const { return tp_size_; }
    float live_prefill_tps() const { return live_prefill_tps_.load(std::memory_order_relaxed); }

    static constexpr int CANCELLED_TOKEN = -2;
    void request_cancel() { cancel_requested_.store(true, std::memory_order_release); }
    void clear_cancel()   { cancel_requested_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancel_requested_.load(std::memory_order_acquire); }

    // Copy last step's full 202,048 logits to host (for sampling / verification)
    void copy_last_logits_to_host(std::vector<float>& out_logits);

    // Set control vector dose dynamically (0.0 = disabled, 1.0 = full alesha ortho projection)
    void set_cvec_dose(float dose) { cfg_.cvec_dose = dose; }

private:
    struct SwaCheckpoint {
        int pos = 0;
        int saved_slots = 0; // SWA_WINDOW (2048) for intermediate, SWA_RING_CAP (4096) for slot-end
        std::vector<uint8_t> swa_k[TP_SIZE];
        std::vector<uint8_t> swa_v[TP_SIZE];
        std::vector<uint8_t> df_k;
        std::vector<uint8_t> df_v;

        size_t mem_bytes() const {
            size_t b = df_k.size() + df_v.size();
            for (int r = 0; r < TP_SIZE; ++r) b += swa_k[r].size() + swa_v[r].size();
            return b;
        }
        int max_valid_reuse(int max_lcp) const {
            if (pos <= 0 || max_lcp <= 0) return 0;
            int slack = (pos <= saved_slots) ? pos : std::max(0, saved_slots - SWA_WINDOW);
            int lo = std::max(1, pos - slack);
            if (max_lcp >= pos) return pos;
            if (max_lcp >= lo)  return max_lcp;
            return 0;
        }
    };

    struct HostKVSlot {
        std::vector<int> tokens;
        std::vector<uint8_t> global_k[TP_SIZE];
        std::vector<uint8_t> global_v[TP_SIZE];
        std::vector<SwaCheckpoint> checkpoints;
        uint64_t last_used_seq = 0;

        size_t mem_bytes() const {
            size_t b = tokens.size() * sizeof(int);
            for (int r = 0; r < TP_SIZE; ++r) b += global_k[r].size() + global_v[r].size();
            for (const auto& cp : checkpoints) b += cp.mem_bytes();
            return b;
        }
    };

    void forward_tokens(const int* h_tokens, int M, bool compute_logits, bool all_logits = false);
    void forward_embeddings(const half* h_embd, int M, bool compute_logits);
    void capture_decode_graph();
    void run_forward_on_gpu(int rank, int M, bool compute_logits, bool all_logits = false, bool from_embd = false);
    bool init_dflash(const std::string& path);
    void shutdown_dflash();
    void df_inject(int n_tokens, int start_pos, int feat_offset = 0);
    void df_draft(int anchor_token, int cur_pos, int out_draft[DF_BLOCK_SIZE - 1]);
    void run_df_draft_on_gpu(int rank);
    void set_device_pos(int new_pos);
    void save_prompt_snapshot();
    void restore_prompt_snapshot();
    SwaCheckpoint capture_swa_checkpoint(int at_pos, bool full_ring);
    void restore_swa_checkpoint(const SwaCheckpoint& cp);
    void evict_active_to_host();
    void restore_host_slot(int slot_idx, int reuse_len, const SwaCheckpoint& cp);
    void enforce_cache_budget();
    size_t total_cache_bytes() const;
    void dma_barrier();

    std::atomic<int> dma_bar_arrived_{0};
    std::atomic<int> dma_bar_gen_{0};
    std::atomic<float> live_prefill_tps_{0.0f};
    std::atomic<bool> cancel_requested_{false};

    std::vector<int> snap_tokens_; // Exact token prefix stored in Global KV + SWA/DFlash snapshots
    std::vector<SwaCheckpoint> active_checkpoints_;
    std::vector<HostKVSlot> host_slots_;
    uint64_t cache_seq_ = 0;
    size_t cache_ram_budget_bytes_ = (size_t)4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GB default Host RAM cache budget

    double prof_draft_ms_  = 0.0;
    double prof_verify_ms_ = 0.0;
    double prof_inject_ms_ = 0.0;
    int    prof_steps_     = 0;

    EngineConfig cfg_;
    int tp_size_         = 2;
    int tp_q_heads_      = TP_Q_HEADS;
    int tp_kv_heads_     = TP_KV_HEADS;
    int tp_q_dim_        = TP_Q_DIM;
    int tp_kv_dim_       = TP_KV_DIM;
    int tp_qkv_gate_dim_ = TP_QKV_GATE_DIM;
    int tp_ffn_dim_      = TP_FFN_DIM;
    int tp_vocab_size_   = TP_VOCAB_SIZE;
    GPUState gpus_[TP_SIZE];
    DFlashState df_;
    VisionEncoder vision_;
    int pos_ = 0;

    // Host-pinned zero-copy communication buffers (double-buffered for race-free AllReduce)
    half*         h_ar_buf_[2][TP_SIZE] = {}; // [slot 0/1][rank 0/1], size max_chunk * HIDDEN_DIM
    volatile int* h_ar_flags_ = nullptr;      // [2]
    half*         h_bcast_buf_ = nullptr;     // [max_chunk * HIDDEN_DIM]
    volatile int* h_bcast_flag_ = nullptr;    // [1]
    int*          h_argmax_i_[TP_SIZE] = {};  // host-pinned [max_chunk]
    float*        h_argmax_v_[TP_SIZE] = {};  // host-pinned [max_chunk]
    int*          h_tok_pin_ = nullptr;       // host-pinned [max_chunk]
};

} // namespace glimmer

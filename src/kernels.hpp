#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdint>
#include "model_config.hpp"

namespace glimmer {

// Look up token IDs from Q4_K token_embd [HIDDEN_DIM, VOCAB_SIZE] and apply unweighted RMSNorm(eps=1e-5)
void launch_embed_rms_norm(
    const block_q4_K* tok_embd,
    const int* d_token_ids,
    half* d_out,             // [M, HIDDEN_DIM]
    int M,
    cudaStream_t stream
);

// Standalone RMSNorm: out = rms_norm(in, eps) * weight
void launch_rms_norm(
    const half* d_in,        // [M, D]
    const float* d_weight,   // [D] (nullable for unweighted)
    half* d_out,             // [M, D]
    int M,
    int D,
    float eps,
    cudaStream_t stream
);

// Quantize FP16 [M, K] -> Q8_1 [M, K/32]
void launch_quantize_q8_1(
    const half* d_in,
    block_q8_1* d_out,
    int M,
    int K,
    cudaStream_t stream
);

// Q4_K SoA Matrix-Vector / Matrix Multiply:
// out[M, N] = in[M, K] @ W[N, K]^T
// M=1: 423 GB/s SoA LDG.128 + __dp4a
// M=2..16: SoA LDG.128 + smem Q8_1 + __dp4a
// M>16: SoA dequant -> FP16 + cublasGemmEx (Tensor Core)
void launch_q4k_linear(
    const half* d_in,
    block_q8_1* d_in_q8,
    const Q4KMatrixSoA& W,
    half* d_out,
    half* d_scratch_f16,
    cublasHandle_t cublas,
    cublasLtHandle_t cublas_lt,
    float* d_fp8_scales,
    int M,
    int N,
    int K,
    cudaStream_t stream
);

// Fused SwiGLU Q4_K SoA Linear:
// out[M, N] = silu(in[M, K] @ W_gate^T) * (in[M, K] @ W_up^T)
void launch_q4k_swiglu(
    const half* d_in,
    block_q8_1* d_in_q8,
    const Q4KMatrixSoA& W_gate,
    const Q4KMatrixSoA& W_up,
    half* d_out,
    half* d_gate_buf,
    half* d_up_buf,
    half* d_scratch_f16,
    cublasHandle_t cublas,
    cublasLtHandle_t cublas_lt,
    float* d_fp8_scales,
    int M,
    int N,
    int K,
    cudaStream_t stream
);

// Fused QK-Norm + RoPE (LLAMA_ROPE_TYPE_NORM) + KV Cache Write
// Takes fused QKVGate buffer [M, TP_QKV_GATE_DIM] = [Q(2048), K(128), V(128), Gate(2048)]
// Applies QK-norm + RoPE in-place on Q, writes normed+RoPEd K and V into KV cache
void launch_qk_norm_rope_kv(
    half* d_qkv_gate,        // [M, tp_qkv_gate_dim]
    const float* d_q_norm,   // [HEAD_DIM]
    const float* d_k_norm,   // [HEAD_DIM]
    half* d_k_cache,         // [tp_kv_heads, kv_capacity, HEAD_DIM] (or KVBlockQ4)
    half* d_v_cache,         // [tp_kv_heads, kv_capacity, HEAD_DIM] (or KVBlockQ4)
    const int* d_pos,        // [1] device pointer to start position (CUDA Graph friendly!)
    int M,
    int kv_capacity,         // SWA_RING_CAP (4096) for SWA layers, max_ctx for Global layers
    bool is_swa,
    cudaStream_t stream,
    int tp_kv_heads = 1
);

// Fused Causal Attention (GQA 16:1, SWA or Global) + Sigmoid Attention Output Gate!
// Reads Q and Gate from d_qkv_gate [M, tp_qkv_gate_dim], attends over d_k_cache/d_v_cache,
// multiplies by sigmoid(Gate), writes d_attn_out [M, tp_q_dim]
void launch_gated_attention(
    const half* d_qkv_gate,  // [M, tp_qkv_gate_dim]
    const half* d_k_cache,   // [tp_kv_heads, kv_capacity, HEAD_DIM]
    const half* d_v_cache,   // [tp_kv_heads, kv_capacity, HEAD_DIM]
    half* d_attn_out,        // [M, tp_q_dim]
    const int* d_pos,        // [1] device pointer to start position
    int M,
    int kv_capacity,
    bool is_swa,
    cudaStream_t stream,
    int host_pos = -1,       // >= 0 when M>=64 non-graph prefill (enables Tensor Core 2D GEMM Attention!)
    half* d_scratch_f16 = nullptr,
    cublasHandle_t cublas = nullptr,
    int tp_kv_heads = 1
);

// Single-GPU (TP=1) Fused Epilogue (no AllReduce: Post-Norm + Residual Add + Optional CVec + Next Pre-Norm)
void launch_local_epilogue(
    const half* d_partial,       // [M, HIDDEN_DIM]
    const half* d_residual_in,   // [M, HIDDEN_DIM]
    const float* d_post_norm_w,  // [HIDDEN_DIM]
    const float* d_next_norm_w,  // [HIDDEN_DIM] (nullable)
    const float* d_cvec_dir,     // [HIDDEN_DIM] (nullable)
    float cvec_dose,
    half* d_residual_out,        // [M, HIDDEN_DIM]
    half* d_norm_out,            // [M, HIDDEN_DIM] (nullable)
    int M,
    cudaStream_t stream
);

// Crown Jewel Fused Epilogue:
// 1. AllReduce d_partial [M, HIDDEN_DIM] across 2 GPUs via host-pinned spin-wait (FP16 for M=1, FP8 for M>=2)
// 2. Post-Norm: rms_norm(sum, eps=1e-8) * d_post_norm_w
// 3. Residual Add: h = post_normed + d_residual_in
// 4. Optional Alesha Orthogonal Projection: if d_cvec_dir != nullptr, h -= dose * (h . v) * v
// 5. Write d_residual_out = h
// 6. Optional Next Pre-Norm: if d_next_norm_w != nullptr, d_norm_out = rms_norm(h, eps=1e-5) * d_next_norm_w
void launch_fused_allreduce_epilogue(
    const half* d_partial,       // [M, HIDDEN_DIM]
    const half* d_residual_in,   // [M, HIDDEN_DIM]
    const float* d_post_norm_w,  // [HIDDEN_DIM]
    const float* d_next_norm_w,  // [HIDDEN_DIM] (nullable -> skips next pre-norm)
    const float* d_cvec_dir,     // [HIDDEN_DIM] (nullable -> skips ortho projection)
    float cvec_dose,
    half* d_residual_out,        // [M, HIDDEN_DIM]
    half* d_norm_out,            // [M, HIDDEN_DIM] (nullable if d_next_norm_w == nullptr)
    void* pinned_my,             // host-pinned buffer for this rank
    const void* pinned_peer,     // host-pinned buffer for peer rank
    volatile int* pinned_flags,  // host-pinned [2] flags
    int rank,
    int step_id,
    int M,
    cudaStream_t stream
);

// Prefill (M >= 64) Q5_0 (4+1 bit) DMA AllReduce pack + epilogue (1.46x less PCIe than FP8, 2.1x more accurate than Q4_0!)
void launch_pack_ar_q5(
    const half* d_partial,       // [M, HIDDEN_DIM]
    uint8_t* d_q5_out,           // [M, Q5_AR_ROW_BYTES]
    int M,
    cudaStream_t stream
);

void launch_epilogue_q5_vram(
    const half* d_partial,       // [M, HIDDEN_DIM]
    const uint8_t* d_peer_q5,    // [M, Q5_AR_ROW_BYTES] (in local VRAM!)
    const half* d_residual_in,   // [M, HIDDEN_DIM]
    const float* d_post_norm_w,  // [HIDDEN_DIM]
    const float* d_next_norm_w,  // [HIDDEN_DIM] (nullable)
    const float* d_cvec_dir,     // [HIDDEN_DIM] (nullable)
    float cvec_dose,
    half* d_residual_out,        // [M, HIDDEN_DIM]
    half* d_norm_out,            // [M, HIDDEN_DIM] (nullable)
    int M,
    cudaStream_t stream
);

// Apply logit_scale + softcap (20.0 * tanh(x * logit_scale / 20.0)) and compute local argmax
void launch_logit_post_and_argmax(
    half* d_logits,          // [M, local_vocab] (in-place post-processed)
    int* d_argmax_idx,       // [M] local token index (0..local_vocab-1)
    float* d_argmax_val,     // [M] local max logit value
    int M,
    int vocab_offset,        // 0 for GPU0, TP_VOCAB_SIZE for GPU1
    cudaStream_t stream,
    int local_vocab = TP_VOCAB_SIZE
);

// Host-pinned broadcast from GPU0 -> GPU1 (for token_embd output [M, HIDDEN_DIM])
void launch_broadcast_gpu0_to_gpu1(
    half* d_buf,             // [M, HIDDEN_DIM] (src on GPU0, dst on GPU1)
    half* pinned_buf,        // [M, HIDDEN_DIM]
    volatile int* pinned_flags,
    int rank,
    int step_id,
    int M,
    cudaStream_t stream
);

// Raw Q4_K embedding lookup (NO RMSNorm, for DFlash-2 noise block)
void launch_embed_raw_q4k(
    const block_q4_K* tok_embd,
    const int* d_token_ids,
    half* d_out,             // [M, HIDDEN_DIM]
    int M,
    cudaStream_t stream
);

// FP16 linear via cublasGemmEx: out[M, N] = in[M, K] (FP16) @ W[N, K]^T (FP16)
void launch_f16_linear(
    const half* d_in,
    const half* d_W_f16,
    half* d_out,
    cublasHandle_t cublas,
    int M,
    int N,
    int K,
    cudaStream_t stream
);

// DFlash-2 2-tap causal group convolution (side 0 = pre, side 1 = post)
void launch_dflash2_conv(
    const half* d_hidden,    // [B, HIDDEN_DIM]
    const half* d_dynamic,   // [B, DF_CONV_PROJ_DIM]
    const float* d_base,     // [2, DF_CONV_KERNEL, HIDDEN_DIM]
    half* d_out,             // [B, HIDDEN_DIM]
    int B,
    int side,
    cudaStream_t stream
);

// DFlash-2 QK-Norm + RoPE (32 Q heads, 8 KV heads) - takes device pointer d_pos for CUDA Graph!
void launch_df_qk_norm_rope(
    half* d_q,               // [M, DF_Q_DIM]
    half* d_k,               // [M, DF_KV_DIM]
    const float* d_q_norm,   // [HEAD_DIM]
    const float* d_k_norm,   // [HEAD_DIM]
    const int* d_pos,        // [1] device pointer to cur_pos
    int M,
    cudaStream_t stream
);

// DFlash-2 Inject KV: K RMSNorm + RoPE + store K,V into SWA ring buffer
void launch_df_k_norm_rope_store(
    const half* d_k,         // [M, DF_KV_DIM]
    const half* d_v,         // [M, DF_KV_DIM]
    const float* d_k_norm,   // [HEAD_DIM]
    half* d_k_cache,         // [SWA_WINDOW, DF_KV_DIM]
    half* d_v_cache,         // [SWA_WINDOW, DF_KV_DIM]
    int start_pos,
    int M,
    cudaStream_t stream
);

// DFlash-2 Non-Causal GQA 4:1 Attention over [cached injected KV, current block KV] - device d_pos!
void launch_df_attention(
    const half* d_q,         // [B, DF_Q_DIM]
    const half* d_k_block,   // [B, DF_KV_DIM]
    const half* d_v_block,   // [B, DF_KV_DIM]
    const half* d_k_cache,   // [SWA_WINDOW, DF_KV_DIM]
    const half* d_v_cache,   // [SWA_WINDOW, DF_KV_DIM]
    half* d_out,             // [B, DF_Q_DIM]
    const int* d_pos,        // [1] device pointer to cur_pos
    int B,
    cudaStream_t stream,
    half* d_scratch = nullptr
);

// Residual add: out = a + b
void launch_add_f16(
    const half* d_a,
    const half* d_b,
    half* d_out,
    size_t n,
    cudaStream_t stream
);

// Top-16 logits extraction per row (with logit_scale applied, NO softcap for DFlash-2 pre-selector)
void launch_topk16_logits(
    const half* d_logits,    // [M, local_vocab]
    int* d_topk_idx,         // [M, 16]
    float* d_topk_val,       // [M, 16]
    int M,
    int vocab_offset,
    float logit_scale,
    cudaStream_t stream,
    int local_vocab = TP_VOCAB_SIZE
);

// Increment device position counter by delta (for CUDA Graph decode loop)
void launch_add_pos(int* d_pos, int delta, cudaStream_t stream);

} // namespace glimmer

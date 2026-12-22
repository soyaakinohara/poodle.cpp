#pragma once
#include <cstdint>
#include <vector_types.h>

namespace glimmer {

// Fixed Muse Glimmer 1.5 30B architecture constants (compile-time specialized!)
constexpr int NUM_LAYERS      = 52;
constexpr int HIDDEN_DIM      = 6656;
constexpr int FFN_DIM         = 19968;
constexpr int NUM_Q_HEADS     = 32;
constexpr int NUM_KV_HEADS    = 2;
constexpr int HEAD_DIM        = 128;
constexpr int Q_DIM           = NUM_Q_HEADS * HEAD_DIM;   // 4096
constexpr int KV_DIM          = NUM_KV_HEADS * HEAD_DIM;  // 256
constexpr int VOCAB_SIZE      = 202048;
constexpr int SWA_WINDOW      = 2048;
constexpr int SWA_RING_CAP    = 4096; // SWA_WINDOW + max_prefill_chunk (prevents ring overwrite during M=2048 prefill!)
constexpr float RMS_EPS       = 1e-5f;
constexpr float POST_NORM_EPS = 1e-8f;
constexpr float ROPE_BASE     = 500000.0f;
constexpr float LOGIT_SCALE   = 0.1961161345243454f;
constexpr float LOGIT_SOFTCAP = 20.0f;

// TP=2 per-GPU constants
constexpr int TP_SIZE         = 2;
constexpr int TP_Q_HEADS      = NUM_Q_HEADS / TP_SIZE;    // 16
constexpr int TP_KV_HEADS     = NUM_KV_HEADS / TP_SIZE;   // 1
constexpr int TP_Q_DIM        = Q_DIM / TP_SIZE;          // 2048
constexpr int TP_KV_DIM       = KV_DIM / TP_SIZE;         // 128
constexpr int TP_QKV_GATE_DIM = TP_Q_DIM + TP_KV_DIM + TP_KV_DIM + TP_Q_DIM; // 4352
constexpr int TP_FFN_DIM      = FFN_DIM / TP_SIZE;        // 9984
constexpr int TP_VOCAB_SIZE   = VOCAB_SIZE / TP_SIZE;     // 101024
// Q5_0 (4+1 bit) AllReduce row layout for M>=64 DMA prefill:
// 208 groups of 32 elems = 416B FP16 scales + 3328B low-4b qs + 832B high-1b masks = 4576B (16B aligned, 1.46x smaller than FP8!)
constexpr int Q5_AR_GROUPS          = HIDDEN_DIM / 32;          // 208
constexpr size_t Q5_AR_SCALES_BYTES = Q5_AR_GROUPS * 2;         // 416  (16B aligned)
constexpr size_t Q5_AR_Q4_BYTES     = Q5_AR_GROUPS * 16;        // 3328 (16B aligned)
constexpr size_t Q5_AR_Q1_BYTES     = Q5_AR_GROUPS * 4;         // 832  (16B aligned)
constexpr size_t Q5_AR_ROW_BYTES    = Q5_AR_SCALES_BYTES + Q5_AR_Q4_BYTES + Q5_AR_Q1_BYTES; // 4576 (16B aligned)

// Layer i is SWA if (i % 4) != 3; Global full-context on layers 3, 7, 11, ..., 51 (13 layers)
inline constexpr bool is_swa_layer(int layer) {
    return (layer % 4) != 3;
}

// Q4_0 Global KV cache block for 1 token x 1 KV head (HEAD_DIM=128 = 4 groups of 32 dims)
// 4 FP16 scales (8B) + 8B pad + 64B packed 4-bit qs = 80 bytes (16B aligned, 3.2x smaller than FP16!)
struct alignas(16) KVBlockQ4 {
    uint16_t d[4];    // FP16 scale per 32-dim group
    uint8_t  pad[8];  // align qs to 16 bytes
    uint8_t  qs[64];  // 128 x 4-bit biased (+8) signed quants
};
static_assert(sizeof(KVBlockQ4) == 80, "KVBlockQ4 must be 80 bytes");

// Q4_K constants (exact match to ggml block_q4_K)
constexpr int QK_K = 256;
constexpr int K_SCALE_SIZE = 12;

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;                    // fp16 super-block scale
    uint16_t dmin;                 // fp16 super-block min
    uint8_t  scales[K_SCALE_SIZE]; // 6-bit quantized scales & mins
    uint8_t  qs[QK_K / 2];         // 4-bit quantized weights (128 bytes)
};
#pragma pack(pop)
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

// 16-byte aligned Q8_1 activation block for __dp4a (int4 coalesced loads!)
struct alignas(16) block_q8_1 {
    int8_t   qs[32];  // 32 int8 quantized activations
    uint32_t ds;      // packed __half2 {d, s = d * sum(qs)}
    uint32_t pad[3];  // pad to 48 bytes (multiple of 16B)
};
static_assert(sizeof(block_q8_1) == 48, "block_q8_1 must be 48 bytes");

// GPU-resident Structure-of-Arrays Q4_K matrix (exact same 144B/block footprint, 128B aligned!)
struct Q4KMatrixSoA {
    uint4* qs  = nullptr; // [N * (K/256) * 8]  (128B per super-block)
    uint4* hdr = nullptr; // [N * (K/256)]      (16B per super-block)
    float  fp8_scale = 1.0f; // pre-computed max_abs(W) / 448.0f for FP8 prefill GEMM
};

// DFlash-2 constants (exact match to dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
constexpr int DF_NUM_LAYERS       = 5;
constexpr int DF_NUM_Q_HEADS      = 32;
constexpr int DF_NUM_KV_HEADS     = 8;
constexpr int DF_HEAD_DIM         = 128;
constexpr int DF_Q_DIM            = 4096;
constexpr int DF_KV_DIM           = 1024;
constexpr int DF_BLOCK_SIZE       = 16;
constexpr int DF_CONV_KERNEL      = 2;
constexpr int DF_CONV_GROUP       = 16;
constexpr int DF_CONV_GROUPS      = HIDDEN_DIM / DF_CONV_GROUP; // 416
constexpr int DF_CONV_PROJ_DIM    = 2 * DF_CONV_KERNEL * DF_CONV_GROUPS; // 1664
constexpr int DF_SELECTOR_RANK    = 256;
constexpr int DF_SELECTOR_TOP_K   = 16;
constexpr int DF_NUM_TARGET_LAYERS = 5;
constexpr int DF_TARGET_LAYERS[DF_NUM_TARGET_LAYERS] = {2, 14, 26, 38, 50};
constexpr int DF_MASK_TOKEN_ID    = 201818;

} // namespace glimmer

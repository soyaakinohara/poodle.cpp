#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <string>
#include <vector>

namespace glimmer {

constexpr int VIS_PATCH_SIZE   = 14;
constexpr int VIS_MERGE_SIZE   = 2;
constexpr int VIS_EMBED_DIM    = 1536;
constexpr int VIS_FFN_DIM      = 8960;
constexpr int VIS_NUM_LAYERS   = 50;
constexpr int VIS_NUM_HEADS    = 16;
constexpr int VIS_HEAD_DIM     = 96;
constexpr int VIS_SPARSE_FAC   = 4;
constexpr int VIS_POS_GRID     = 32; // 32x32 = 1024 learned pos embeddings
constexpr int VIS_ADAPTER_DIM  = 4096;
constexpr int VIS_OUT_DIM      = 6656; // Matches LLM HIDDEN_DIM
constexpr float VIS_LN_EPS     = 1e-5f;
constexpr float VIS_ROPE_BASE  = 10000.0f;

struct VisionBlockWeights {
    float* ln1_w     = nullptr; // [1536]
    float* ln1_b     = nullptr; // [1536]
    __nv_bfloat16* wq = nullptr; // [1536, 1536]
    float* bq        = nullptr; // [1536]
    __nv_bfloat16* wk = nullptr; // [1536, 1536]
    float* bk        = nullptr; // [1536]
    __nv_bfloat16* wv = nullptr; // [1536, 1536]
    float* bv        = nullptr; // [1536]
    __nv_bfloat16* wo = nullptr; // [1536, 1536]
    float* bo        = nullptr; // [1536]
    float* ln2_w     = nullptr; // [1536]
    float* ln2_b     = nullptr; // [1536]
    __nv_bfloat16* ffn_up = nullptr; // [8960, 1536]
    float* ffn_up_b  = nullptr; // [8960]
    __nv_bfloat16* ffn_dn = nullptr; // [1536, 8960]
    float* ffn_dn_b  = nullptr; // [1536]
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    bool init(const std::string& mmproj_path, int device_id);
    void shutdown();
    bool enabled() const { return enabled_; }
    int  device_id() const { return device_id_; }

    // Encode a preprocessed RGB image (float32, [H, W, 3] in [-1, 1], W & H multiples of 28)
    // Outputs [n_out, VIS_OUT_DIM] FP16 embeddings in host vector out_embd, returns n_out.
    int encode_image(const float* rgb_hwc, int width, int height, std::vector<half>& out_embd);

private:
    bool enabled_   = false;
    int  device_id_ = 0;
    cudaStream_t   stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    __nv_bfloat16* patch_w_ = nullptr; // [1536, 588] (pre-summed w0 + w1)
    std::vector<float> h_pos_embd_; // [32 * 32 * 1536] F32 on host for fast bilinear resize

    float* pre_ln_w_   = nullptr;
    float* pre_ln_b_   = nullptr;
    float* post_ln_w_  = nullptr;
    float* post_ln_b_  = nullptr;

    VisionBlockWeights layers_[VIS_NUM_LAYERS];

    __nv_bfloat16* mm0_w_ = nullptr; // [4096, 6144]
    __nv_bfloat16* mm1_w_ = nullptr; // [4096, 4096]
    __nv_bfloat16* mm2_w_ = nullptr; // [6656, 4096]
};

} // namespace glimmer

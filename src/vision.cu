#include "vision.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace glimmer {

#define VIS_CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[Vision CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return false; \
    } \
} while (0)

#define VIS_CUDA_CHECK_INT(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[Vision CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 0; \
    } \
} while (0)

static size_t tensor_nelements(const TensorInfo& t) {
    size_t n = 1;
    for (uint64_t d : t.dims) n *= (size_t)d;
    return n;
}

static __nv_bfloat16* upload_as_bf16(const TensorInfo& t) {
    size_t n = tensor_nelements(t);
    __nv_bfloat16* d_ptr = nullptr;
    cudaMalloc(&d_ptr, n * sizeof(__nv_bfloat16));
    if (t.type == GGMLType::BF16) {
        cudaMemcpy(d_ptr, t.data, n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    } else if (t.type == GGMLType::F32) {
        std::vector<__nv_bfloat16> tmp(n);
        const float* src = reinterpret_cast<const float*>(t.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(src[i]);
        cudaMemcpy(d_ptr, tmp.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    } else if (t.type == GGMLType::F16) {
        std::vector<__nv_bfloat16> tmp(n);
        const half* src = reinterpret_cast<const half*>(t.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(__half2float(src[i]));
        cudaMemcpy(d_ptr, tmp.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    } else if (t.type == GGMLType::Q8_0) {
        std::vector<__nv_bfloat16> tmp(n);
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* bp = t.data + b * 34;
            half dh; std::memcpy(&dh, bp, 2);
            float d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) tmp[b * 32 + j] = __float2bfloat16(float(qs[j]) * d);
        }
        cudaMemcpy(d_ptr, tmp.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    }
    return d_ptr;
}

static std::vector<float> read_tensor_f32_vis(const TensorInfo& t) {
    size_t n = tensor_nelements(t);
    std::vector<float> tmp(n);
    if (t.type == GGMLType::F32) {
        std::memcpy(tmp.data(), t.data, n * sizeof(float));
    } else if (t.type == GGMLType::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)src[i] << 16;
            std::memcpy(&tmp[i], &u, sizeof(float));
        }
    } else if (t.type == GGMLType::F16) {
        const half* src = reinterpret_cast<const half*>(t.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = __half2float(src[i]);
    } else if (t.type == GGMLType::Q8_0) {
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* bp = t.data + b * 34;
            half dh; std::memcpy(&dh, bp, 2);
            float d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) tmp[b * 32 + j] = float(qs[j]) * d;
        }
    }
    return tmp;
}

static float* upload_f32_vis(const TensorInfo& t) {
    std::vector<float> tmp = read_tensor_f32_vis(t);
    float* d_ptr = nullptr;
    cudaMalloc(&d_ptr, tmp.size() * sizeof(float));
    cudaMemcpy(d_ptr, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d_ptr;
}

// ============================================================================
// Vision CUDA Kernels (Native BF16 - FP32 dynamic range, zero overflow!)
// ============================================================================

__global__ void vis_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x; // 0..255
    const __nv_bfloat16* x = in + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += __bfloat162float(x[i]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float s_red[8];
    int wid = tid >> 5, lid = tid & 31;
    if (lid == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lid == 0) s_red[0] = v / float(D);
    }
    __syncthreads();
    float mean = s_red[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = __bfloat162float(x[i]) - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if (lid == 0) s_red[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lid == 0) s_red[0] = rsqrtf(v / float(D) + eps);
    }
    __syncthreads();
    float inv_std = s_red[0];

    for (int i = tid; i < D; i += 256) {
        float val = (__bfloat162float(x[i]) - mean) * inv_std * w[i] + b[i];
        y[i] = __float2bfloat16(val);
    }
}

__global__ void vis_add_bias_residual_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ res,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int col = (int)(idx % D);
    res[idx] = __float2bfloat16(__bfloat162float(res[idx]) + __bfloat162float(src[idx]) + b[col]);
}

__global__ void vis_bias_gelu_erf_bf16_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ b, int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    float v = __bfloat162float(x[idx]);
    if (b) v += b[(int)(idx % D)];
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16(g);
}

__global__ void vis_qkv_bias_rope2d_transpose_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,   // [N, 1536]
    const float* __restrict__ bias,         // [1536]
    const int* __restrict__ pos_w,          // [N] 1-indexed
    const int* __restrict__ pos_h,          // [N] 1-indexed
    __nv_bfloat16* __restrict__ out,        // [16, N, 96]
    int N,
    bool apply_rope
) {
    int n = blockIdx.x;
    int h = blockIdx.y; // 0..15
    int tid = threadIdx.x; // 0..47 (48 pairs = 96 dims)
    if (n >= N) return;

    int base_in = h * VIS_HEAD_DIM;
    float v0 = __bfloat162float(in[(size_t)n * VIS_EMBED_DIM + base_in + 2 * tid])     + bias[base_in + 2 * tid];
    float v1 = __bfloat162float(in[(size_t)n * VIS_EMBED_DIM + base_in + 2 * tid + 1]) + bias[base_in + 2 * tid + 1];

    float r0 = v0, r1 = v1;
    if (apply_rope) {
        int half_pairs = VIS_HEAD_DIM / 4; // 24
        bool is_h = (tid >= half_pairs);
        int pair_i = is_h ? (tid - half_pairs) : tid;
        int pos = is_h ? pos_h[n] : pos_w[n];
        float freq = powf(VIS_ROPE_BASE, -float(2 * pair_i) / float(VIS_HEAD_DIM / 2));
        float angle = float(pos) * freq;
        float s, c;
        sincosf(angle, &s, &c);
        r0 = v0 * c - v1 * s;
        r1 = v0 * s + v1 * c;
    }

    __nv_bfloat16* dst = out + ((size_t)h * N + n) * VIS_HEAD_DIM;
    dst[2 * tid]     = __float2bfloat16(r0);
    dst[2 * tid + 1] = __float2bfloat16(r1);
}

__global__ void vis_softmax_rows_bf16_kernel(__nv_bfloat16* __restrict__ S, int total_rows, int k_len) {
    int r = blockIdx.x;
    if (r >= total_rows) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5, lid = tid & 31;
    __nv_bfloat16* row = S + (size_t)r * k_len;

    float mx = -1e30f;
    for (int i = tid; i < k_len; i += 256) mx = fmaxf(mx, __bfloat162float(row[i]));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    __shared__ float s_red[8];
    if (lid == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (lid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];

    float sm = 0.0f;
    for (int i = tid; i < k_len; i += 256) sm += expf(__bfloat162float(row[i]) - mx);
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffff, sm, off);
    if (lid == 0) s_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lid == 0) s_red[0] = 1.0f / v;
    }
    __syncthreads();
    float inv = s_red[0];

    for (int i = tid; i < k_len; i += 256) {
        row[i] = __float2bfloat16(expf(__bfloat162float(row[i]) - mx) * inv);
    }
}

__global__ void vis_transpose_out_bf16_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * VIS_EMBED_DIM;
    if (idx >= total) return;
    int n = (int)(idx / VIS_EMBED_DIM);
    int c = (int)(idx % VIS_EMBED_DIM);
    int h = c / VIS_HEAD_DIM;
    int d = c % VIS_HEAD_DIM;
    out[idx] = in[((size_t)h * N + n) * VIS_HEAD_DIM + d];
}

__global__ void vis_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const int* __restrict__ perm,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    int c = (int)(idx % D);
    out[idx] = in[(size_t)perm[n] * D + c];
}

__global__ void vis_pixel_shuffle_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const int* __restrict__ ds_perm,
    __nv_bfloat16* __restrict__ out,
    int n_out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int out_dim = VIS_EMBED_DIM * 4; // 6144
    size_t total = (size_t)n_out * out_dim;
    if (idx >= total) return;
    int o = (int)(idx / out_dim);
    int rem = (int)(idx % out_dim);
    int c = rem >> 2; // 0..1535
    int s = rem & 3;  // 0..3
    int src_row = ds_perm[o * 4 + s];
    out[idx] = in[(size_t)src_row * VIS_EMBED_DIM + c];
}

__global__ void vis_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ in, half* __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2half(__bfloat162float(in[idx]));
}

// ============================================================================
// VisionEncoder Lifecycle
// ============================================================================

VisionEncoder::~VisionEncoder() {
    shutdown();
}

void VisionEncoder::shutdown() {
    if (!enabled_ && !stream_) return;
    cudaSetDevice(device_id_);
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    cudaFree(patch_w_);   patch_w_   = nullptr;
    cudaFree(pre_ln_w_);  pre_ln_w_  = nullptr;
    cudaFree(pre_ln_b_);  pre_ln_b_  = nullptr;
    cudaFree(post_ln_w_); post_ln_w_ = nullptr;
    cudaFree(post_ln_b_); post_ln_b_ = nullptr;
    for (int il = 0; il < VIS_NUM_LAYERS; ++il) {
        auto& l = layers_[il];
        cudaFree(l.ln1_w);    cudaFree(l.ln1_b);
        cudaFree(l.wq);       cudaFree(l.bq);
        cudaFree(l.wk);       cudaFree(l.bk);
        cudaFree(l.wv);       cudaFree(l.bv);
        cudaFree(l.wo);       cudaFree(l.bo);
        cudaFree(l.ln2_w);    cudaFree(l.ln2_b);
        cudaFree(l.ffn_up);   cudaFree(l.ffn_up_b);
        cudaFree(l.ffn_dn);   cudaFree(l.ffn_dn_b);
        l = VisionBlockWeights{};
    }
    cudaFree(mm0_w_); mm0_w_ = nullptr;
    cudaFree(mm1_w_); mm1_w_ = nullptr;
    cudaFree(mm2_w_); mm2_w_ = nullptr;
    h_pos_embd_.clear();
    enabled_ = false;
}

bool VisionEncoder::init(const std::string& mmproj_path, int device_id) {
    shutdown();
    device_id_ = device_id;

    GGUFFile gguf;
    if (!gguf.open(mmproj_path)) {
        fprintf(stderr, "[Vision] Failed to open mmproj GGUF: %s\n", mmproj_path.c_str());
        return false;
    }

    VIS_CUDA_CHECK(cudaSetDevice(device_id_));
    VIS_CUDA_CHECK(cudaStreamCreate(&stream_));
    cublasCreate(&cublas_);
    cublasSetStream(cublas_, stream_);
    cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);

    // 1. Patch embedding: sum patch_embd.weight + patch_embd.weight.1 (exact pt=2 temporal Conv3d for still image)
    const auto& tw0 = gguf.require_tensor("v.patch_embd.weight");
    const TensorInfo* tw1 = gguf.get_tensor("v.patch_embd.weight.1");
    std::vector<float> p0 = read_tensor_f32_vis(tw0);
    std::vector<float> p1 = (tw1 && tensor_nelements(*tw1) == p0.size()) ? read_tensor_f32_vis(*tw1) : std::vector<float>();
    size_t patch_elems = p0.size();
    std::vector<__nv_bfloat16> h_pw(patch_elems);
    for (size_t i = 0; i < patch_elems; ++i) {
        h_pw[i] = __float2bfloat16(p0[i] + (p1.empty() ? 0.0f : p1[i]));
    }
    VIS_CUDA_CHECK(cudaMalloc(&patch_w_, patch_elems * sizeof(__nv_bfloat16)));
    VIS_CUDA_CHECK(cudaMemcpy(patch_w_, h_pw.data(), patch_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 2. Learned 32x32 position embeddings on host
    const auto& tpos = gguf.require_tensor("v.position_embd.weight");
    h_pos_embd_ = read_tensor_f32_vis(tpos);

    // 3. Pre/Post LayerNorm
    pre_ln_w_  = upload_f32_vis(gguf.require_tensor("v.pre_ln.weight"));
    pre_ln_b_  = upload_f32_vis(gguf.require_tensor("v.pre_ln.bias"));
    post_ln_w_ = upload_f32_vis(gguf.require_tensor("v.post_ln.weight"));
    post_ln_b_ = upload_f32_vis(gguf.require_tensor("v.post_ln.bias"));

    // 4. 50 ViT Blocks (native BF16!)
    for (int il = 0; il < VIS_NUM_LAYERS; ++il) {
        std::string p = "v.blk." + std::to_string(il) + ".";
        auto& l = layers_[il];
        l.ln1_w    = upload_f32_vis(gguf.require_tensor(p + "ln1.weight"));
        l.ln1_b    = upload_f32_vis(gguf.require_tensor(p + "ln1.bias"));
        l.wq       = upload_as_bf16(gguf.require_tensor(p + "attn_q.weight"));
        l.bq       = upload_f32_vis(gguf.require_tensor(p + "attn_q.bias"));
        l.wk       = upload_as_bf16(gguf.require_tensor(p + "attn_k.weight"));
        l.bk       = upload_f32_vis(gguf.require_tensor(p + "attn_k.bias"));
        l.wv       = upload_as_bf16(gguf.require_tensor(p + "attn_v.weight"));
        l.bv       = upload_f32_vis(gguf.require_tensor(p + "attn_v.bias"));
        l.wo       = upload_as_bf16(gguf.require_tensor(p + "attn_out.weight"));
        l.bo       = upload_f32_vis(gguf.require_tensor(p + "attn_out.bias"));
        l.ln2_w    = upload_f32_vis(gguf.require_tensor(p + "ln2.weight"));
        l.ln2_b    = upload_f32_vis(gguf.require_tensor(p + "ln2.bias"));
        l.ffn_up   = upload_as_bf16(gguf.require_tensor(p + "ffn_up.weight"));
        l.ffn_up_b = upload_f32_vis(gguf.require_tensor(p + "ffn_up.bias"));
        l.ffn_dn   = upload_as_bf16(gguf.require_tensor(p + "ffn_down.weight"));
        l.ffn_dn_b = upload_f32_vis(gguf.require_tensor(p + "ffn_down.bias"));
    }

    // 5. Adapter MLP (6144 -> 4096 -> 4096 -> 6656, native BF16!)
    mm0_w_ = upload_as_bf16(gguf.require_tensor("mm.0.weight"));
    mm1_w_ = upload_as_bf16(gguf.require_tensor("mm.1.weight"));
    mm2_w_ = upload_as_bf16(gguf.require_tensor("mm.2.weight"));

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    printf("[Vision] Loaded Muse-Glimmer-1.5 mmproj (50-layer BF16 ViT) on GPU %d (%.2f GB used / %.2f GB free)\n",
           device_id_, (total_b - free_b) / 1e9, free_b / 1e9);
    enabled_ = true;
    return true;
}

int VisionEncoder::encode_image(const float* rgb_hwc, int width, int height, std::vector<half>& out_embd) {
    if (!enabled_ || !rgb_hwc || width <= 0 || height <= 0) return 0;
    const int P = VIS_PATCH_SIZE; // 14
    const int ds = VIS_MERGE_SIZE; // 2
    if ((width % (P * ds)) != 0 || (height % (P * ds)) != 0) {
        fprintf(stderr, "[Vision] Image dims (%dx%d) must be multiples of %d\n", width, height, P * ds);
        return 0;
    }

    const int grid_w = width / P;
    const int grid_h = height / P;
    const int n_tok  = grid_w * grid_h;
    const int n_out  = (grid_w / ds) * (grid_h / ds);
    const int patch_dim = 3 * P * P; // 588

    // 1. Extract image patches on CPU into [n_tok, 3, 14, 14] BF16
    std::vector<__nv_bfloat16> h_patches((size_t)n_tok * patch_dim);
    for (int py = 0; py < grid_h; ++py) {
        for (int px = 0; px < grid_w; ++px) {
            __nv_bfloat16* dst = h_patches.data() + (size_t)(py * grid_w + px) * patch_dim;
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < P; ++ky) {
                    int iy = py * P + ky;
                    for (int kx = 0; kx < P; ++kx) {
                        int ix = px * P + kx;
                        dst[(c * P + ky) * P + kx] = __float2bfloat16(rgb_hwc[((size_t)iy * width + ix) * 3 + c]);
                    }
                }
            }
        }
    }

    // 2. Bilinear resize learned 32x32 position embeddings -> [grid_h, grid_w, 1536]
    std::vector<__nv_bfloat16> h_pos_resized((size_t)n_tok * VIS_EMBED_DIM);
    for (int gy = 0; gy < grid_h; ++gy) {
        float fy = (gy + 0.5f) * float(VIS_POS_GRID) / float(grid_h) - 0.5f;
        fy = std::max(0.0f, std::min(float(VIS_POS_GRID - 1), fy));
        int y0 = (int)std::floor(fy);
        int y1 = std::min(VIS_POS_GRID - 1, y0 + 1);
        float wy1 = fy - y0, wy0 = 1.0f - wy1;
        for (int gx = 0; gx < grid_w; ++gx) {
            float fx = (gx + 0.5f) * float(VIS_POS_GRID) / float(grid_w) - 0.5f;
            fx = std::max(0.0f, std::min(float(VIS_POS_GRID - 1), fx));
            int x0 = (int)std::floor(fx);
            int x1 = std::min(VIS_POS_GRID - 1, x0 + 1);
            float wx1 = fx - x0, wx0 = 1.0f - wx1;

            const float* p00 = h_pos_embd_.data() + (size_t)(y0 * VIS_POS_GRID + x0) * VIS_EMBED_DIM;
            const float* p01 = h_pos_embd_.data() + (size_t)(y0 * VIS_POS_GRID + x1) * VIS_EMBED_DIM;
            const float* p10 = h_pos_embd_.data() + (size_t)(y1 * VIS_POS_GRID + x0) * VIS_EMBED_DIM;
            const float* p11 = h_pos_embd_.data() + (size_t)(y1 * VIS_POS_GRID + x1) * VIS_EMBED_DIM;
            __nv_bfloat16* dst = h_pos_resized.data() + (size_t)(gy * grid_w + gx) * VIS_EMBED_DIM;
            float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            for (int d = 0; d < VIS_EMBED_DIM; ++d) {
                dst[d] = __float2bfloat16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
            }
        }
    }

    // 3. Window permutation & pixel-shuffle indices
    const int win = VIS_POS_GRID; // 32
    const int nwin_h = (grid_h + win - 1) / win;
    const int nwin_w = (grid_w + win - 1) / win;
    std::vector<int> sp_perm; sp_perm.reserve(n_tok);
    std::vector<int> sp_slens;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    int gy = wy * win + hh, gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        sp_perm.push_back(gy * grid_w + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }
    std::vector<int> rpos_w(n_tok), rpos_h(n_tok), inv_perm(n_tok);
    for (int i = 0; i < n_tok; ++i) {
        int orig = sp_perm[i];
        rpos_w[i] = (orig % grid_w) + 1;
        rpos_h[i] = (orig / grid_w) + 1;
        inv_perm[orig] = i;
    }
    std::vector<int> ds_perm; ds_perm.reserve(n_tok);
    for (int oy = 0; oy < grid_h / ds; ++oy)
        for (int ox = 0; ox < grid_w / ds; ++ox)
            for (int ry = 0; ry < ds; ++ry)
                for (int rx = 0; rx < ds; ++rx)
                    ds_perm.push_back((oy * ds + ry) * grid_w + (ox * ds + rx));

    // 4. Allocate temporary BF16 GPU activation buffers
    VIS_CUDA_CHECK_INT(cudaSetDevice(device_id_));
    __nv_bfloat16 *d_patches = nullptr, *d_x = nullptr, *d_x2 = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_qt = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_at = nullptr;
    __nv_bfloat16 *d_ff = nullptr, *d_S = nullptr;
    __nv_bfloat16 *d_ds = nullptr, *d_m0 = nullptr, *d_m1 = nullptr, *d_out_bf16 = nullptr;
    half *d_out_f16 = nullptr;
    int  *d_sp = nullptr, *d_inv = nullptr, *d_dsp = nullptr, *d_pw = nullptr, *d_ph = nullptr;

    const int Q_TILE = 512;
    cudaMalloc(&d_patches,  (size_t)n_tok * patch_dim * sizeof(__nv_bfloat16));
    cudaMalloc(&d_x,        (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_x2,       (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_norm,     (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_q,        (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_k,        (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_v,        (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_qt,       (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_kt,       (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_vt,       (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_at,       (size_t)n_tok * VIS_EMBED_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_ff,       (size_t)n_tok * VIS_FFN_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_S,        (size_t)VIS_NUM_HEADS * Q_TILE * n_tok * sizeof(__nv_bfloat16));
    cudaMalloc(&d_ds,       (size_t)n_out * (VIS_EMBED_DIM * 4) * sizeof(__nv_bfloat16));
    cudaMalloc(&d_m0,       (size_t)n_out * VIS_ADAPTER_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_m1,       (size_t)n_out * VIS_ADAPTER_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_bf16, (size_t)n_out * VIS_OUT_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_f16,  (size_t)n_out * VIS_OUT_DIM * sizeof(half));
    cudaMalloc(&d_sp,       (size_t)n_tok * sizeof(int));
    cudaMalloc(&d_inv,      (size_t)n_tok * sizeof(int));
    cudaMalloc(&d_dsp,      (size_t)n_tok * sizeof(int));
    cudaMalloc(&d_pw,       (size_t)n_tok * sizeof(int));
    cudaMalloc(&d_ph,       (size_t)n_tok * sizeof(int));

    cudaMemcpyAsync(d_patches, h_patches.data(),     h_patches.size() * sizeof(__nv_bfloat16),     cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_x2,      h_pos_resized.data(), h_pos_resized.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_sp,      sp_perm.data(),       n_tok * sizeof(int),                          cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_inv,     inv_perm.data(),      n_tok * sizeof(int),                          cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_dsp,     ds_perm.data(),       n_tok * sizeof(int),                          cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pw,      rpos_w.data(),        n_tok * sizeof(int),                          cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ph,      rpos_h.data(),        n_tok * sizeof(int),                          cudaMemcpyHostToDevice, stream_);

    const float one = 1.0f, zero = 0.0f;
    const float attn_scale = 1.0f / std::sqrt(float(VIS_HEAD_DIM));

    auto gemm = [&](const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N, int K, float beta = 0.0f) {
        cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &one,
            W, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };

    // Patchify + add pos_embd
    gemm(d_patches, patch_w_, d_x2, n_tok, VIS_EMBED_DIM, patch_dim, 1.0f);

    // Sparse window permutation
    int tot_emb = n_tok * VIS_EMBED_DIM;
    vis_gather_rows_bf16_kernel<<<(tot_emb + 255) / 256, 256, 0, stream_>>>(d_x2, d_sp, d_x, n_tok, VIS_EMBED_DIM);

    // Pre-LN
    vis_layernorm_bf16_kernel<<<n_tok, 256, 0, stream_>>>(d_x, pre_ln_w_, pre_ln_b_, d_x, n_tok, VIS_EMBED_DIM, VIS_LN_EPS);

    // 50 ViT Transformer Blocks
    for (int il = 0; il < VIS_NUM_LAYERS; ++il) {
        const auto& l = layers_[il];
        const bool is_global = (il == VIS_NUM_LAYERS - 1) || (((il + 1) % VIS_SPARSE_FAC) == 0);

        vis_layernorm_bf16_kernel<<<n_tok, 256, 0, stream_>>>(d_x, l.ln1_w, l.ln1_b, d_norm, n_tok, VIS_EMBED_DIM, VIS_LN_EPS);
        gemm(d_norm, l.wq, d_q, n_tok, VIS_EMBED_DIM, VIS_EMBED_DIM);
        gemm(d_norm, l.wk, d_k, n_tok, VIS_EMBED_DIM, VIS_EMBED_DIM);
        gemm(d_norm, l.wv, d_v, n_tok, VIS_EMBED_DIM, VIS_EMBED_DIM);

        dim3 qkv_grid(n_tok, VIS_NUM_HEADS);
        vis_qkv_bias_rope2d_transpose_bf16_kernel<<<qkv_grid, VIS_HEAD_DIM / 2, 0, stream_>>>(d_q, l.bq, d_pw, d_ph, d_qt, n_tok, true);
        vis_qkv_bias_rope2d_transpose_bf16_kernel<<<qkv_grid, VIS_HEAD_DIM / 2, 0, stream_>>>(d_k, l.bk, d_pw, d_ph, d_kt, n_tok, true);
        vis_qkv_bias_rope2d_transpose_bf16_kernel<<<qkv_grid, VIS_HEAD_DIM / 2, 0, stream_>>>(d_v, l.bv, d_pw, d_ph, d_vt, n_tok, false);

        auto run_attn_span = [&](int span_off, int span_len) {
            const long long stride_qkv = (long long)n_tok * VIS_HEAD_DIM;
            for (int q0 = 0; q0 < span_len; q0 += Q_TILE) {
                int ql = std::min(Q_TILE, span_len - q0);
                const __nv_bfloat16* q_ptr = d_qt + (size_t)(span_off + q0) * VIS_HEAD_DIM;
                const __nv_bfloat16* k_ptr = d_kt + (size_t)span_off * VIS_HEAD_DIM;
                const __nv_bfloat16* v_ptr = d_vt + (size_t)span_off * VIS_HEAD_DIM;
                __nv_bfloat16* o_ptr       = d_at + (size_t)(span_off + q0) * VIS_HEAD_DIM;
                const long long stride_S = (long long)ql * span_len;

                cublasGemmStridedBatchedEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    span_len, ql, VIS_HEAD_DIM,
                    &attn_scale,
                    k_ptr, CUDA_R_16BF, VIS_HEAD_DIM, stride_qkv,
                    q_ptr, CUDA_R_16BF, VIS_HEAD_DIM, stride_qkv,
                    &zero,
                    d_S,   CUDA_R_16BF, span_len,     stride_S,
                    VIS_NUM_HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                vis_softmax_rows_bf16_kernel<<<VIS_NUM_HEADS * ql, 256, 0, stream_>>>(d_S, VIS_NUM_HEADS * ql, span_len);

                cublasGemmStridedBatchedEx(
                    cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                    VIS_HEAD_DIM, ql, span_len,
                    &one,
                    v_ptr, CUDA_R_16BF, VIS_HEAD_DIM, stride_qkv,
                    d_S,   CUDA_R_16BF, span_len,     stride_S,
                    &zero,
                    o_ptr, CUDA_R_16BF, VIS_HEAD_DIM, stride_qkv,
                    VIS_NUM_HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        };

        if (is_global) {
            run_attn_span(0, n_tok);
        } else {
            int off = 0;
            for (int sl : sp_slens) {
                run_attn_span(off, sl);
                off += sl;
            }
        }

        vis_transpose_out_bf16_kernel<<<(tot_emb + 255) / 256, 256, 0, stream_>>>(d_at, d_norm, n_tok);
        gemm(d_norm, l.wo, d_q, n_tok, VIS_EMBED_DIM, VIS_EMBED_DIM);
        vis_add_bias_residual_bf16_kernel<<<(tot_emb + 255) / 256, 256, 0, stream_>>>(d_q, l.bo, d_x, n_tok, VIS_EMBED_DIM);

        vis_layernorm_bf16_kernel<<<n_tok, 256, 0, stream_>>>(d_x, l.ln2_w, l.ln2_b, d_norm, n_tok, VIS_EMBED_DIM, VIS_LN_EPS);
        gemm(d_norm, l.ffn_up, d_ff, n_tok, VIS_FFN_DIM, VIS_EMBED_DIM);
        int tot_ff = n_tok * VIS_FFN_DIM;
        vis_bias_gelu_erf_bf16_kernel<<<(tot_ff + 255) / 256, 256, 0, stream_>>>(d_ff, l.ffn_up_b, n_tok, VIS_FFN_DIM);
        gemm(d_ff, l.ffn_dn, d_q, n_tok, VIS_EMBED_DIM, VIS_FFN_DIM);
        vis_add_bias_residual_bf16_kernel<<<(tot_emb + 255) / 256, 256, 0, stream_>>>(d_q, l.ffn_dn_b, d_x, n_tok, VIS_EMBED_DIM);
    }

    // Post-LN + inverse permutation back to raster order
    vis_layernorm_bf16_kernel<<<n_tok, 256, 0, stream_>>>(d_x, post_ln_w_, post_ln_b_, d_x, n_tok, VIS_EMBED_DIM, VIS_LN_EPS);
    vis_gather_rows_bf16_kernel<<<(tot_emb + 255) / 256, 256, 0, stream_>>>(d_x, d_inv, d_x2, n_tok, VIS_EMBED_DIM);

    // 2x2 pixel-shuffle downsample -> [n_out, 6144]
    int tot_ds = n_out * (VIS_EMBED_DIM * 4);
    vis_pixel_shuffle_bf16_kernel<<<(tot_ds + 255) / 256, 256, 0, stream_>>>(d_x2, d_dsp, d_ds, n_out);

    // Adapter MLP: 6144 -> 4096 (GELU) -> 4096 (GELU) -> 6656
    int tot_ad = n_out * VIS_ADAPTER_DIM;
    gemm(d_ds, mm0_w_, d_m0, n_out, VIS_ADAPTER_DIM, VIS_EMBED_DIM * 4);
    vis_bias_gelu_erf_bf16_kernel<<<(tot_ad + 255) / 256, 256, 0, stream_>>>(d_m0, nullptr, n_out, VIS_ADAPTER_DIM);
    gemm(d_m0, mm1_w_, d_m1, n_out, VIS_ADAPTER_DIM, VIS_ADAPTER_DIM);
    vis_bias_gelu_erf_bf16_kernel<<<(tot_ad + 255) / 256, 256, 0, stream_>>>(d_m1, nullptr, n_out, VIS_ADAPTER_DIM);
    gemm(d_m1, mm2_w_, d_out_bf16, n_out, VIS_OUT_DIM, VIS_ADAPTER_DIM);

    size_t out_elems = (size_t)n_out * VIS_OUT_DIM;
    vis_bf16_to_f16_kernel<<<(out_elems + 255) / 256, 256, 0, stream_>>>(d_out_bf16, d_out_f16, out_elems);

    out_embd.resize(out_elems);
    cudaMemcpyAsync(out_embd.data(), d_out_f16, out_elems * sizeof(half), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    cudaFree(d_patches); cudaFree(d_x);   cudaFree(d_x2);  cudaFree(d_norm);
    cudaFree(d_q);       cudaFree(d_k);   cudaFree(d_v);
    cudaFree(d_qt);      cudaFree(d_kt);  cudaFree(d_vt);  cudaFree(d_at);
    cudaFree(d_ff);      cudaFree(d_S);
    cudaFree(d_ds);      cudaFree(d_m0);  cudaFree(d_m1);
    cudaFree(d_out_bf16); cudaFree(d_out_f16);
    cudaFree(d_sp);      cudaFree(d_inv); cudaFree(d_dsp); cudaFree(d_pw); cudaFree(d_ph);
    return n_out;
}

} // namespace glimmer

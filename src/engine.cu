#include "engine.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

namespace glimmer {

namespace {

// Repack Q4_K rows [num_rows, k_blocks] into N8-Native MMA layout:
//   hdr_n8 [num_rows/8, k_blocks, 8] uint4
//   qs_n8  [num_rows/8, k_blocks, 2, 32] uint4
void pack_q4k_n8_and_upload(
    const block_q4_K* src,
    size_t src_row_stride_blks,
    size_t num_rows,
    size_t k_blocks,
    Q4KMatrixSoA& dst,
    size_t dst_block_offset = 0
) {
    size_t total_blocks = num_rows * k_blocks;
    size_t n_tiles = num_rows / 8;
    std::vector<uint4> h_hdr(total_blocks);
    std::vector<uint4> h_qs(total_blocks * 8);

    float max_abs = 0.0f;
    for (size_t n8 = 0; n8 < n_tiles; ++n8) {
        for (size_t b = 0; b < k_blocks; ++b) {
            size_t tile_idx = n8 * k_blocks + b;
            uint4* dst_hdr = &h_hdr[tile_idx * 8];
            uint4* dst_qs  = &h_qs[tile_idx * 64];
            for (int gid = 0; gid < 8; ++gid) {
                const block_q4_K& blk = src[(n8 * 8 + gid) * src_row_stride_blks + b];
                std::memcpy(&dst_hdr[gid], &blk, 16);
                float d_val    = __half2float(*reinterpret_cast<const half*>(&blk.d));
                float dmin_val = __half2float(*reinterpret_cast<const half*>(&blk.dmin));
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc, mn;
                    if (j < 4) {
                        sc = blk.scales[j] & 63;
                        mn = blk.scales[j + 4] & 63;
                    } else {
                        sc = (blk.scales[j + 4] & 0xF) | ((blk.scales[j - 4] >> 6) << 4);
                        mn = (blk.scales[j + 4] >> 4)  | ((blk.scales[j]     >> 6) << 4);
                    }
                    float hi = std::fabs(d_val * float(sc) * 15.0f - dmin_val * float(mn));
                    float lo = std::fabs(dmin_val * float(mn));
                    max_abs = std::max(max_abs, std::max(hi, lo));
                }
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
                for (int tid4 = 0; tid4 < 4; ++tid4) {
                    int lane = gid * 4 + tid4;
                    dst_qs[lane]      = make_uint4(q32[0 * 8 + tid4], q32[0 * 8 + 4 + tid4],
                                                   q32[1 * 8 + tid4], q32[1 * 8 + 4 + tid4]);
                    dst_qs[32 + lane] = make_uint4(q32[2 * 8 + tid4], q32[2 * 8 + 4 + tid4],
                                                   q32[3 * 8 + tid4], q32[3 * 8 + 4 + tid4]);
                }
            }
        }
    }
    dst.fp8_scale = std::max(dst.fp8_scale, (max_abs > 1e-6f) ? (max_abs / 448.0f) : 1e-6f);
    CUDA_CHECK(cudaMemcpy(dst.hdr + dst_block_offset,     h_hdr.data(), total_blocks * 16,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dst.qs  + dst_block_offset * 8, h_qs.data(),  total_blocks * 128, cudaMemcpyHostToDevice));
}

void alloc_q4k_soa(Q4KMatrixSoA& m, size_t n_blocks) {
    CUDA_CHECK(cudaMalloc(&m.qs,  n_blocks * 128));
    CUDA_CHECK(cudaMalloc(&m.hdr, n_blocks * 16));
    m.fp8_scale = 1e-6f;
}

void free_q4k_soa(Q4KMatrixSoA& m) {
    cudaFree(m.qs);  m.qs = nullptr;
    cudaFree(m.hdr); m.hdr = nullptr;
}

// ============================================================================
// Universal GGML Row Dequantizers & Q4_K Re-Quantizer (for mixed-quant GGUFs)
// ============================================================================

inline float f16_bits_to_f32(uint16_t h) {
    half hv;
    std::memcpy(&hv, &h, 2);
    return __half2float(hv);
}

inline uint16_t f32_to_f16_bits(float f) {
    half hv = __float2half(f);
    uint16_t h;
    std::memcpy(&h, &hv, 2);
    return h;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

size_t ggml_row_bytes(GGMLType type, size_t k) {
    switch (type) {
        case GGMLType::F32:  return k * 4;
        case GGMLType::F16:  return k * 2;
        case GGMLType::BF16: return k * 2;
        case GGMLType::Q4_0:   return (k / 32) * 18;
        case GGMLType::Q4_1:   return (k / 32) * 20;
        case GGMLType::Q5_0:   return (k / 32) * 22;
        case GGMLType::Q5_1:   return (k / 32) * 24;
        case GGMLType::Q8_0:   return (k / 32) * 34;
        case GGMLType::Q2_K:   return (k / QK_K) * 84;
        case GGMLType::Q3_K:   return (k / QK_K) * 110;
        case GGMLType::Q4_K:   return (k / QK_K) * sizeof(block_q4_K);
        case GGMLType::Q5_K:   return (k / QK_K) * 176;
        case GGMLType::Q6_K:   return (k / QK_K) * 210;
        case GGMLType::IQ4_NL: return (k / 32) * 18;
        case GGMLType::IQ4_XS: return (k / QK_K) * 136;
        default:
            throw std::runtime_error("Unsupported GGMLType for dequantization: " + std::to_string((uint32_t)type));
    }
}

void dequantize_row_to_f32(const uint8_t* src, GGMLType type, size_t k, float* dst) {
    switch (type) {
        case GGMLType::F32:
            std::memcpy(dst, src, k * sizeof(float));
            return;
        case GGMLType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < k; ++i) dst[i] = f16_bits_to_f32(p[i]);
            return;
        }
        case GGMLType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < k; ++i) {
                uint32_t u = (uint32_t)p[i] << 16;
                std::memcpy(&dst[i], &u, 4);
            }
            return;
        }
        case GGMLType::Q4_0: {
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                float d = f16_bits_to_f32(dh);
                const uint8_t* qs = bp + 2;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = (float((qs[j] & 0x0F)) - 8.0f) * d;
                    y[j + 16] = (float((qs[j] >> 4))   - 8.0f) * d;
                }
            }
            return;
        }
        case GGMLType::Q4_1: {
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 20;
                uint16_t dh, mh; std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2);
                float d = f16_bits_to_f32(dh), m = f16_bits_to_f32(mh);
                const uint8_t* qs = bp + 4;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = float(qs[j] & 0x0F) * d + m;
                    y[j + 16] = float(qs[j] >> 4)   * d + m;
                }
            }
            return;
        }
        case GGMLType::Q5_0: {
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 22;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                uint32_t qh; std::memcpy(&qh, bp + 2, 4);
                float d = f16_bits_to_f32(dh);
                const uint8_t* qs = bp + 6;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j)        & 1) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1) << 4;
                    y[j]      = float(((qs[j] & 0x0F) | xh0) - 16) * d;
                    y[j + 16] = float(((qs[j] >> 4)   | xh1) - 16) * d;
                }
            }
            return;
        }
        case GGMLType::Q5_1: {
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 24;
                uint16_t dh, mh; std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2);
                uint32_t qh; std::memcpy(&qh, bp + 4, 4);
                float d = f16_bits_to_f32(dh), m = f16_bits_to_f32(mh);
                const uint8_t* qs = bp + 8;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j)        & 1) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1) << 4;
                    y[j]      = float((qs[j] & 0x0F) | xh0) * d + m;
                    y[j + 16] = float((qs[j] >> 4)   | xh1) * d + m;
                }
            }
            return;
        }
        case GGMLType::Q2_K: {
            size_t nb = k / QK_K;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 84;
                const uint8_t* scales = bp + 0;
                const uint8_t* q      = bp + 16;
                uint16_t dh, dmh; std::memcpy(&dh, bp + 80, 2); std::memcpy(&dmh, bp + 82, 2);
                float d = f16_bits_to_f32(dh), dmin = f16_bits_to_f32(dmh);
                float* y = dst + b * QK_K;
                int is = 0;
                for (int n = 0; n < QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * float(sc & 0xF), ml = dmin * float(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * float((int8_t)((q[l] >> shift) & 3)) - ml;
                        sc = scales[is++];
                        dl = d * float(sc & 0xF); ml = dmin * float(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * float((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GGMLType::Q3_K: {
            size_t nb = k / QK_K;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 110;
                const uint8_t* hm  = bp + 0;
                const uint8_t* q   = bp + 32;
                uint32_t aux[4];
                std::memcpy(aux, bp + 96, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                aux[0] = (aux[0] & 0x0f0f0f0fu)        | (((tmp >> 0) & 0x03030303u) << 4);
                aux[1] = (aux[1] & 0x0f0f0f0fu)        | (((tmp >> 2) & 0x03030303u) << 4);
                const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
                uint16_t dh; std::memcpy(&dh, bp + 108, 2);
                float d_all = f16_bits_to_f32(dh);
                float* y = dst + b * QK_K;
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * float(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * float((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * float(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * float((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GGMLType::IQ4_NL: {
            static constexpr int8_t kvals[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                float d = f16_bits_to_f32(dh);
                const uint8_t* qs = bp + 2;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * float(kvals[qs[j] & 0x0F]);
                    y[j + 16] = d * float(kvals[qs[j] >> 4]);
                }
            }
            return;
        }
        case GGMLType::IQ4_XS: {
            static constexpr int8_t kvals[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            size_t nb = k / QK_K;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 136;
                uint16_t dh, sh; std::memcpy(&dh, bp, 2); std::memcpy(&sh, bp + 2, 2);
                const uint8_t* sl = bp + 4;
                const uint8_t* qs = bp + 8;
                float d = f16_bits_to_f32(dh);
                float* y = dst + b * QK_K;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * float(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    for (int j = 0; j < 16; ++j) {
                        y[ib * 32 + j]      = dl * float(kvals[q[j] & 0x0F]);
                        y[ib * 32 + j + 16] = dl * float(kvals[q[j] >> 4]);
                    }
                }
            }
            return;
        }
        case GGMLType::Q8_0: {
            size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                float d = f16_bits_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* y = dst + b * 32;
                for (int j = 0; j < 32; ++j) y[j] = float(qs[j]) * d;
            }
            return;
        }
        case GGMLType::Q4_K: {
            size_t nb = k / QK_K;
            const block_q4_K* blks = reinterpret_cast<const block_q4_K*>(src);
            for (size_t b = 0; b < nb; ++b) {
                const auto& blk = blks[b];
                float d = __half2float(blk.d), dmin = __half2float(blk.dmin);
                float* y = dst + b * QK_K;
                auto get_sm = [&](int j, uint8_t& sc, uint8_t& mn) {
                    if (j < 4) { sc = blk.scales[j] & 63; mn = blk.scales[j + 4] & 63; }
                    else { sc = (blk.scales[j + 4] & 0xF) | ((blk.scales[j - 4] >> 6) << 4);
                           mn = (blk.scales[j + 4] >> 4)  | ((blk.scales[j]     >> 6) << 4); }
                };
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc1, mn1, sc2, mn2;
                    get_sm(c * 2, sc1, mn1);
                    get_sm(c * 2 + 1, sc2, mn2);
                    float d1 = d * sc1, m1 = dmin * mn1;
                    float d2 = d * sc2, m2 = dmin * mn2;
                    const uint8_t* ql = blk.qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        y[c * 64 + l]      = d1 * float(ql[l] & 0x0F) - m1;
                        y[c * 64 + 32 + l] = d2 * float(ql[l] >> 4)   - m2;
                    }
                }
            }
            return;
        }
        case GGMLType::Q5_K: {
            size_t nb = k / QK_K;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 176;
                uint16_t dh, dmh;
                std::memcpy(&dh,  bp + 0, 2);
                std::memcpy(&dmh, bp + 2, 2);
                float d = f16_bits_to_f32(dh), dmin = f16_bits_to_f32(dmh);
                const uint8_t* scales = bp + 4;
                const uint8_t* qh     = bp + 16;
                const uint8_t* qs     = bp + 48;
                float* y = dst + b * QK_K;
                auto get_sm = [&](int j, uint8_t& sc, uint8_t& mn) {
                    if (j < 4) { sc = scales[j] & 63; mn = scales[j + 4] & 63; }
                    else { sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
                           mn = (scales[j + 4] >> 4)  | ((scales[j]     >> 6) << 4); }
                };
                uint8_t u1 = 1, u2 = 2;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc1, mn1, sc2, mn2;
                    get_sm(c * 2, sc1, mn1);
                    get_sm(c * 2 + 1, sc2, mn2);
                    float d1 = d * sc1, m1 = dmin * mn1;
                    float d2 = d * sc2, m2 = dmin * mn2;
                    const uint8_t* ql = qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        y[c * 64 + l]      = d1 * float((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                        y[c * 64 + 32 + l] = d2 * float((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GGMLType::Q6_K: {
            size_t nb = k / QK_K;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210;
                const uint8_t* ql = bp + 0;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                uint16_t dh; std::memcpy(&dh, bp + 208, 2);
                float d = f16_bits_to_f32(dh);
                float* y = dst + b * QK_K;
                for (int n = 0; n < QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * float(sc[is + 0]) * float(q1);
                        y[l + 32] = d * float(sc[is + 2]) * float(q2);
                        y[l + 64] = d * float(sc[is + 4]) * float(q3);
                        y[l + 96] = d * float(sc[is + 6]) * float(q4);
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            throw std::runtime_error("Unsupported GGMLType in dequantize_row_to_f32: " + std::to_string((uint32_t)type));
    }
}

void quantize_row_q4_K(const float* x, block_q4_K* out, size_t k) {
    size_t nb = k / QK_K;
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK_K;
        auto& blk = out[b];
        float scales_f[8], mins_f[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float* xs = xb + j * 32;
            float vmin = xs[0], vmax = xs[0];
            for (int l = 1; l < 32; ++l) {
                if (xs[l] < vmin) vmin = xs[l];
                if (xs[l] > vmax) vmax = xs[l];
            }
            if (vmin > 0.0f) vmin = 0.0f;
            float sc = (vmax - vmin) / 15.0f;
            float mn = -vmin;
            scales_f[j] = sc;
            mins_f[j]   = mn;
            if (sc > max_scale) max_scale = sc;
            if (mn > max_min)   max_min   = mn;
        }
        float d_f    = (max_scale > 0.0f) ? (max_scale / 63.0f) : 0.0f;
        float dmin_f = (max_min   > 0.0f) ? (max_min   / 63.0f) : 0.0f;
        uint16_t dh  = f32_to_f16_bits(d_f);
        uint16_t dmh = f32_to_f16_bits(dmin_f);
        std::memcpy(&blk.d,    &dh,  2);
        std::memcpy(&blk.dmin, &dmh, 2);
        float d_eff    = f16_bits_to_f32(dh);
        float dmin_eff = f16_bits_to_f32(dmh);
        float inv_d    = (d_eff    > 0.0f) ? (1.0f / d_eff)    : 0.0f;
        float inv_dmin = (dmin_eff > 0.0f) ? (1.0f / dmin_eff) : 0.0f;

        uint8_t sc_q[8], mn_q[8];
        for (int j = 0; j < 8; ++j) {
            int sq = (int)std::lround(scales_f[j] * inv_d);
            int mq = (int)std::lround(mins_f[j]   * inv_dmin);
            sc_q[j] = (uint8_t)std::max(0, std::min(63, sq));
            mn_q[j] = (uint8_t)std::max(0, std::min(63, mq));
        }
        for (int j = 0; j < 4; ++j) {
            blk.scales[j]     = sc_q[j] | ((sc_q[j + 4] >> 4) << 6);
            blk.scales[j + 4] = mn_q[j] | ((mn_q[j + 4] >> 4) << 6);
            blk.scales[j + 8] = (sc_q[j + 4] & 0xF) | ((mn_q[j + 4] & 0xF) << 4);
        }

        for (int c = 0; c < 4; ++c) {
            float d1 = d_eff * sc_q[c * 2],     m1 = dmin_eff * mn_q[c * 2];
            float d2 = d_eff * sc_q[c * 2 + 1], m2 = dmin_eff * mn_q[c * 2 + 1];
            float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
            const float* x1 = xb + c * 64;
            const float* x2 = xb + c * 64 + 32;
            uint8_t* ql = blk.qs + c * 32;
            for (int l = 0; l < 32; ++l) {
                int q1 = std::max(0, std::min(15, (int)std::lround((x1[l] + m1) * inv1)));
                int q2 = std::max(0, std::min(15, (int)std::lround((x2[l] + m2) * inv2)));
                ql[l] = (uint8_t)(q1 | (q2 << 4));
            }
        }
    }
}

void convert_rows_to_q4k_parallel(
    const TensorInfo& t,
    size_t row_start,
    size_t num_rows,
    size_t col_blk_start,
    size_t num_k_blocks,
    std::vector<block_q4_K>& out
) {
    size_t total_k = (size_t)t.dims[0];
    size_t row_bytes = ggml_row_bytes(t.type, total_k);
    out.resize(num_rows * num_k_blocks);
    unsigned int n_threads = std::min<unsigned int>(std::max<unsigned int>(1, std::thread::hardware_concurrency()), 16);
    if (num_rows < 64) n_threads = 1;

    auto worker = [&](size_t r0, size_t r1) {
        std::vector<float> fbuf(total_k);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* src_row = t.data + (row_start + r) * row_bytes;
            dequantize_row_to_f32(src_row, t.type, total_k, fbuf.data());
            quantize_row_q4_K(fbuf.data() + col_blk_start * QK_K,
                              out.data() + r * num_k_blocks,
                              num_k_blocks * QK_K);
        }
    };

    if (n_threads <= 1) {
        worker(0, num_rows);
    } else {
        std::vector<std::thread> threads;
        size_t chunk = (num_rows + n_threads - 1) / n_threads;
        for (unsigned int ti = 0; ti < n_threads; ++ti) {
            size_t r0 = ti * chunk;
            size_t r1 = std::min(num_rows, r0 + chunk);
            if (r0 < r1) threads.emplace_back(worker, r0, r1);
        }
        for (auto& th : threads) th.join();
    }
}

void upload_q4k_rows_soa(const TensorInfo& t, int row_start, int num_rows, Q4KMatrixSoA& dst, size_t dst_block_offset = 0) {
    size_t k_blocks = (size_t)t.dims[0] / QK_K;
    if (t.type == GGMLType::Q4_K) {
        const block_q4_K* src = reinterpret_cast<const block_q4_K*>(t.data) + (size_t)row_start * k_blocks;
        pack_q4k_n8_and_upload(src, k_blocks, (size_t)num_rows, k_blocks, dst, dst_block_offset);
    } else {
        std::vector<block_q4_K> tmp;
        convert_rows_to_q4k_parallel(t, (size_t)row_start, (size_t)num_rows, 0, k_blocks, tmp);
        pack_q4k_n8_and_upload(tmp.data(), k_blocks, (size_t)num_rows, k_blocks, dst, dst_block_offset);
    }
}

void upload_q4k_cols_soa(const TensorInfo& t, int blk_start, int num_k_blocks, Q4KMatrixSoA& dst) {
    size_t total_k_blocks = (size_t)t.dims[0] / QK_K;
    size_t num_rows = (size_t)t.dims[1];
    if (t.type == GGMLType::Q4_K) {
        const block_q4_K* src = reinterpret_cast<const block_q4_K*>(t.data) + blk_start;
        pack_q4k_n8_and_upload(src, total_k_blocks, num_rows, (size_t)num_k_blocks, dst, 0);
    } else {
        std::vector<block_q4_K> tmp;
        convert_rows_to_q4k_parallel(t, 0, num_rows, (size_t)blk_start, (size_t)num_k_blocks, tmp);
        pack_q4k_n8_and_upload(tmp.data(), (size_t)num_k_blocks, num_rows, (size_t)num_k_blocks, dst, 0);
    }
}

float* upload_f32_tensor(const TensorInfo& t) {
    size_t ne = 1;
    for (uint64_t d : t.dims) ne *= (size_t)d;
    float* d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, ne * sizeof(float)));
    if (t.type == GGMLType::F32) {
        CUDA_CHECK(cudaMemcpy(d_ptr, t.data, ne * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> tmp(ne);
        dequantize_row_to_f32(t.data, t.type, ne, tmp.data());
        CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
    }
    return d_ptr;
}

half* upload_bf16_as_f16_tensor(const TensorInfo& t) {
    size_t ne = 1;
    for (uint64_t d : t.dims) ne *= (size_t)d;
    std::vector<half> tmp(ne);
    if (t.type == GGMLType::F16) {
        std::memcpy(tmp.data(), t.data, ne * sizeof(half));
    } else if (t.type == GGMLType::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
        for (size_t i = 0; i < ne; ++i) {
            uint32_t u = (uint32_t)src[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            tmp[i] = __float2half(f);
        }
    } else {
        std::vector<float> fbuf(ne);
        dequantize_row_to_f32(t.data, t.type, ne, fbuf.data());
        for (size_t i = 0; i < ne; ++i) tmp[i] = __float2half(fbuf[i]);
    }
    half* d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, ne * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), ne * sizeof(half), cudaMemcpyHostToDevice));
    return d_ptr;
}

void load_tensor_as_bf16_host(const TensorInfo& t, std::vector<uint16_t>& dst) {
    size_t ne = 1;
    for (uint64_t d : t.dims) ne *= (size_t)d;
    dst.resize(ne);
    if (t.type == GGMLType::BF16) {
        std::memcpy(dst.data(), t.data, ne * sizeof(uint16_t));
    } else {
        std::vector<float> fbuf(ne);
        dequantize_row_to_f32(t.data, t.type, ne, fbuf.data());
        for (size_t i = 0; i < ne; ++i) dst[i] = f32_to_bf16_bits(fbuf[i]);
    }
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace

GlimmerEngine::~GlimmerEngine() {
    shutdown();
}

void GlimmerEngine::shutdown_dflash() {
    if (!df_.enabled) return;
    cudaSetDevice(0);
    free_q4k_soa(df_.fc);
    cudaFree(df_.enc_out_norm);    df_.enc_out_norm = nullptr;
    cudaFree(df_.out_norm);        df_.out_norm = nullptr;
    cudaFree(df_.selector_hidden); df_.selector_hidden = nullptr;
    df_.h_sel_prev.clear();
    df_.h_sel_next.clear();
    for (int il = 0; il < DF_NUM_LAYERS; ++il) {
        auto& l = df_.layers[il];
        free_q4k_soa(l.wq); free_q4k_soa(l.wk); free_q4k_soa(l.wv); free_q4k_soa(l.wo);
        free_q4k_soa(l.ffn_gate); free_q4k_soa(l.ffn_up); free_q4k_soa(l.ffn_down);
        cudaFree(l.attn_norm); cudaFree(l.ffn_norm);
        cudaFree(l.attn_q_norm); cudaFree(l.attn_k_norm);
        cudaFree(l.attn_conv_base); cudaFree(l.ffn_conv_base);
        cudaFree(l.attn_conv_proj); cudaFree(l.ffn_conv_proj);
        l = DFlashLayerWeights{};
        cudaFree(df_.k_cache[il]); df_.k_cache[il] = nullptr;
        cudaFree(df_.v_cache[il]); df_.v_cache[il] = nullptr;
        cudaFree(df_.k_snap[il]);  df_.k_snap[il]  = nullptr;
        cudaFree(df_.v_snap[il]);  df_.v_snap[il]  = nullptr;
    }
    cudaFree(df_.d_block_ids); df_.d_block_ids = nullptr;
    cudaFree(df_.d_inp_g);     df_.d_inp_g = nullptr;
    cudaFree(df_.d_res);       df_.d_res = nullptr;
    cudaFree(df_.d_norm);      df_.d_norm = nullptr;
    cudaFree(df_.d_conv_dyn);  df_.d_conv_dyn = nullptr;
    cudaFree(df_.d_conv_out);  df_.d_conv_out = nullptr;
    cudaFree(df_.d_q);         df_.d_q = nullptr;
    cudaFree(df_.d_k);         df_.d_k = nullptr;
    cudaFree(df_.d_v);         df_.d_v = nullptr;
    cudaFree(df_.d_attn_out);  df_.d_attn_out = nullptr;
    cudaFree(df_.d_wo_out);    df_.d_wo_out = nullptr;
    cudaFree(df_.d_ffn_mid);   df_.d_ffn_mid = nullptr;
    cudaFree(df_.d_ffn_g);     df_.d_ffn_g = nullptr;
    cudaFree(df_.d_ffn_u);     df_.d_ffn_u = nullptr;
    cudaFree(df_.d_sel_gate);  df_.d_sel_gate = nullptr;
    cudaFree(df_.d_bf16_scr);  df_.d_bf16_scr = nullptr;
    cudaFree(df_.d_q8_df);     df_.d_q8_df = nullptr;
    if (df_.h_sel_gate)  { cudaFreeHost(df_.h_sel_gate);  df_.h_sel_gate = nullptr; }
    if (df_.h_block_ids) { cudaFreeHost(df_.h_block_ids); df_.h_block_ids = nullptr; }
    for (int r = 0; r < TP_SIZE; ++r) {
        cudaSetDevice(r);
        if (df_.draft_exec[r])  { cudaGraphExecDestroy(df_.draft_exec[r]); df_.draft_exec[r] = nullptr; }
        if (df_.draft_graph[r]) { cudaGraphDestroy(df_.draft_graph[r]);    df_.draft_graph[r] = nullptr; }
        cudaFree(df_.d_topk_idx[r]); df_.d_topk_idx[r] = nullptr;
        cudaFree(df_.d_topk_val[r]); df_.d_topk_val[r] = nullptr;
        if (df_.h_topk_idx[r]) { cudaFreeHost(df_.h_topk_idx[r]); df_.h_topk_idx[r] = nullptr; }
        if (df_.h_topk_val[r]) { cudaFreeHost(df_.h_topk_val[r]); df_.h_topk_val[r] = nullptr; }
    }
    df_.draft_captured = false;
    df_.enabled = false;
}

void GlimmerEngine::shutdown() {
    vision_.shutdown();
    shutdown_dflash();
    for (int r = 0; r < tp_size_; ++r) {
        auto& g = gpus_[r];
        if (!g.stream) continue;
        cudaSetDevice(r);
        if (g.decode_exec)  { cudaGraphExecDestroy(g.decode_exec); g.decode_exec = nullptr; }
        if (g.decode_graph) { cudaGraphDestroy(g.decode_graph);    g.decode_graph = nullptr; }
        g.graph_captured = false;
        if (g.verify_exec)  { cudaGraphExecDestroy(g.verify_exec); g.verify_exec = nullptr; }
        if (g.verify_graph) { cudaGraphDestroy(g.verify_graph);    g.verify_graph = nullptr; }
        g.verify_captured = false;
        if (g.cublas) { cublasDestroy(g.cublas); g.cublas = nullptr; }
        if (g.cublas_lt) { cublasLtDestroy(g.cublas_lt); g.cublas_lt = nullptr; }
        cudaFree(g.d_fp8_scales); g.d_fp8_scales = nullptr;
        if (g.stream) { cudaStreamDestroy(g.stream); g.stream = nullptr; }
        cudaFree(g.tok_embd);      g.tok_embd = nullptr;
        free_q4k_soa(g.lm_head);
        cudaFree(g.out_norm);      g.out_norm = nullptr;
        cudaFree(g.d_token_ids);   g.d_token_ids = nullptr;
        cudaFree(g.d_pos);         g.d_pos = nullptr;
        cudaFree(g.d_res);         g.d_res = nullptr;
        cudaFree(g.d_norm);        g.d_norm = nullptr;
        cudaFree(g.d_qkv_gate);    g.d_qkv_gate = nullptr;
        cudaFree(g.d_attn_out);    g.d_attn_out = nullptr;
        cudaFree(g.d_partial);     g.d_partial = nullptr;
        cudaFree(g.d_ffn_mid);     g.d_ffn_mid = nullptr;
        cudaFree(g.d_ffn_gate);    g.d_ffn_gate = nullptr;
        cudaFree(g.d_ffn_up);      g.d_ffn_up = nullptr;
        cudaFree(g.d_logits);      g.d_logits = nullptr;
        cudaFree(g.d_argmax_i);    g.d_argmax_i = nullptr;
        cudaFree(g.d_argmax_v);    g.d_argmax_v = nullptr;
        cudaFree(g.d_q8_buf);      g.d_q8_buf = nullptr;
        cudaFree(g.d_ar_send);     g.d_ar_send = nullptr;
        cudaFree(g.d_ar_recv);     g.d_ar_recv = nullptr;
        cudaFree(g.d_scratch_f16); g.d_scratch_f16 = nullptr;
        cudaFree(g.d_target_feats); g.d_target_feats = nullptr;
        for (int il = 0; il < NUM_LAYERS; ++il) {
            auto& lw = g.layers[il];
            free_q4k_soa(lw.qkv_gate);
            free_q4k_soa(lw.wo);
            free_q4k_soa(lw.ffn_gate);
            free_q4k_soa(lw.ffn_up);
            free_q4k_soa(lw.ffn_down);
            cudaFree(lw.attn_norm);
            cudaFree(lw.attn_post_norm);
            cudaFree(lw.attn_q_norm);
            cudaFree(lw.attn_k_norm);
            cudaFree(lw.ffn_norm);
            cudaFree(lw.ffn_post_norm);
            cudaFree(lw.cvec_dir);
            lw = LayerWeights{};
            cudaFree(g.k_cache[il]); g.k_cache[il] = nullptr;
            cudaFree(g.v_cache[il]); g.v_cache[il] = nullptr;
            cudaFree(g.swa_k_snap[il]); g.swa_k_snap[il] = nullptr;
            cudaFree(g.swa_v_snap[il]); g.swa_v_snap[il] = nullptr;
        }
    }
    for (int s = 0; s < 2; ++s) {
        for (int r = 0; r < TP_SIZE; ++r) {
            if (h_ar_buf_[s][r]) { cudaFreeHost(h_ar_buf_[s][r]); h_ar_buf_[s][r] = nullptr; }
        }
    }
    if (h_ar_flags_)   { cudaFreeHost((void*)h_ar_flags_);   h_ar_flags_ = nullptr; }
    if (h_bcast_buf_)  { cudaFreeHost(h_bcast_buf_);         h_bcast_buf_ = nullptr; }
    if (h_bcast_flag_) { cudaFreeHost((void*)h_bcast_flag_); h_bcast_flag_ = nullptr; }
    if (h_tok_pin_)    { cudaFreeHost(h_tok_pin_);           h_tok_pin_ = nullptr; }
    for (int r = 0; r < tp_size_; ++r) {
        if (h_argmax_i_[r]) { cudaFreeHost(h_argmax_i_[r]); h_argmax_i_[r] = nullptr; }
        if (h_argmax_v_[r]) { cudaFreeHost(h_argmax_v_[r]); h_argmax_v_[r] = nullptr; }
    }
    snap_tokens_.clear();
    active_checkpoints_.clear();
    host_slots_.clear();
}

bool GlimmerEngine::init(const EngineConfig& cfg) {
    shutdown();
    cfg_ = cfg;
    tp_size_ = (cfg.tp_size == 1) ? 1 : 2;
    tp_q_heads_      = NUM_Q_HEADS / tp_size_;
    tp_kv_heads_     = NUM_KV_HEADS / tp_size_;
    tp_q_dim_        = tp_q_heads_ * HEAD_DIM;
    tp_kv_dim_       = tp_kv_heads_ * HEAD_DIM;
    tp_qkv_gate_dim_ = 2 * tp_q_dim_ + 2 * tp_kv_dim_;
    tp_ffn_dim_      = FFN_DIM / tp_size_;
    tp_vocab_size_   = VOCAB_SIZE / tp_size_;

    // Verify GPU count and enforce NVIDIA Blackwell (SM 10.x / 12.x) architecture!
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count < tp_size_) {
        fprintf(stderr, "[Engine] ERROR: Requested tp_size=%d GPU(s), but only %d CUDA device(s) detected.\n",
                tp_size_, dev_count);
        return false;
    }
    for (int r = 0; r < tp_size_; ++r) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, r));
        if (prop.major != 10 && prop.major != 12) {
            fprintf(stderr,
                    "[Engine] ERROR: glimmer-engine requires NVIDIA Blackwell GPUs (SM 10.x / 12.x).\n"
                    "         Device %d is '%s' (SM %d.%d), which is not supported.\n",
                    r, prop.name, prop.major, prop.minor);
            return false;
        }
        printf("[Engine] GPU %d verified: %s (SM %d.%d, %.2f GB VRAM) [TP=%d]\n",
               r, prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9, tp_size_);
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    GGUFFile gguf;
    if (!gguf.open(cfg.model_path)) return false;
    printf("[Engine] Opened GGUF (%zu tensors): %s\n", gguf.num_tensors(), cfg.model_path.c_str());

    GGUFFile cvec_gguf;
    bool has_cvec = false;
    if (!cfg.cvec_path.empty() && cfg.cvec_dose != 0.0f) {
        if (cvec_gguf.open(cfg.cvec_path)) {
            has_cvec = true;
            printf("[Engine] Loaded Control Vector (%zu tensors, dose=%.2f): %s\n",
                   cvec_gguf.num_tensors(), cfg.cvec_dose, cfg.cvec_path.c_str());
        } else {
            fprintf(stderr, "[Engine] Warning: failed to open cvec: %s\n", cfg.cvec_path.c_str());
        }
    }

    int max_m = cfg.max_prefill_chunk;
    size_t ar_bytes = (size_t)max_m * HIDDEN_DIM * sizeof(half);
    for (int s = 0; s < 2; ++s) {
        for (int r = 0; r < TP_SIZE; ++r) {
            CUDA_CHECK(cudaHostAlloc(&h_ar_buf_[s][r], ar_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        }
    }
    CUDA_CHECK(cudaHostAlloc((void**)&h_ar_flags_, 64 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_bcast_buf_, ar_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&h_bcast_flag_, 64 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_tok_pin_, max_m * sizeof(int), cudaHostAllocDefault));
    for (int r = 0; r < TP_SIZE; ++r) {
        CUDA_CHECK(cudaHostAlloc(&h_argmax_i_[r], max_m * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_argmax_v_[r], max_m * sizeof(float), cudaHostAllocDefault));
    }

    const auto& t_embd = gguf.require_tensor("token_embd.weight");
    const auto& t_out  = gguf.require_tensor("output.weight");
    const auto& t_onrm = gguf.require_tensor("output_norm.weight");

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        g.rank = r;
        CUDA_CHECK(cudaStreamCreate(&g.stream));
        cublasCreate(&g.cublas);
        cublasSetMathMode(g.cublas, CUBLAS_TENSOR_OP_MATH);
        cublasLtCreate(&g.cublas_lt);
        CUDA_CHECK(cudaMalloc(&g.d_fp8_scales, 4 * sizeof(float)));

        // Embeddings on GPU0 only (auto-convert non-Q4_K e.g. Q5_K/Q6_K/Q8_0 -> Q4_K)
        if (r == 0) {
            size_t embd_k_blocks = (size_t)t_embd.dims[0] / QK_K;
            size_t embd_rows     = (size_t)t_embd.dims[1];
            size_t embd_bytes    = embd_rows * embd_k_blocks * sizeof(block_q4_K);
            CUDA_CHECK(cudaMalloc(&g.tok_embd, embd_bytes));
            if (t_embd.type == GGMLType::Q4_K) {
                CUDA_CHECK(cudaMemcpy(g.tok_embd, t_embd.data, embd_bytes, cudaMemcpyHostToDevice));
            } else {
                std::vector<block_q4_K> tmp_embd;
                convert_rows_to_q4k_parallel(t_embd, 0, embd_rows, 0, embd_k_blocks, tmp_embd);
                CUDA_CHECK(cudaMemcpy(g.tok_embd, tmp_embd.data(), embd_bytes, cudaMemcpyHostToDevice));
            }
        }
        // Vocab-parallel lm_head (SoA)
        alloc_q4k_soa(g.lm_head, (size_t)tp_vocab_size_ * (HIDDEN_DIM / QK_K));
        upload_q4k_rows_soa(t_out, r * tp_vocab_size_, tp_vocab_size_, g.lm_head);
        g.out_norm = upload_f32_tensor(t_onrm);

        // Upload 52 layers sharded TP=1 or TP=2 in SoA layout
        for (int il = 0; il < NUM_LAYERS; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            auto& lw = g.layers[il];

            const auto& tq  = gguf.require_tensor(p + "attn_q.weight");
            const auto& tk  = gguf.require_tensor(p + "attn_k.weight");
            const auto& tv  = gguf.require_tensor(p + "attn_v.weight");
            const auto& tg  = gguf.require_tensor(p + "attn_gate.weight");
            const auto& two = gguf.require_tensor(p + "attn_output.weight");
            const auto& tfg = gguf.require_tensor(p + "ffn_gate.weight");
            const auto& tfu = gguf.require_tensor(p + "ffn_up.weight");
            const auto& tfd = gguf.require_tensor(p + "ffn_down.weight");

            size_t k_hidden_blks = HIDDEN_DIM / QK_K; // 26
            alloc_q4k_soa(lw.qkv_gate, (size_t)tp_qkv_gate_dim_ * k_hidden_blks);
            size_t off_blks = 0;
            upload_q4k_rows_soa(tq, r * tp_q_dim_,  tp_q_dim_,  lw.qkv_gate, off_blks); off_blks += (size_t)tp_q_dim_  * k_hidden_blks;
            upload_q4k_rows_soa(tk, r * tp_kv_dim_, tp_kv_dim_, lw.qkv_gate, off_blks); off_blks += (size_t)tp_kv_dim_ * k_hidden_blks;
            upload_q4k_rows_soa(tv, r * tp_kv_dim_, tp_kv_dim_, lw.qkv_gate, off_blks); off_blks += (size_t)tp_kv_dim_ * k_hidden_blks;
            upload_q4k_rows_soa(tg, r * tp_q_dim_,  tp_q_dim_,  lw.qkv_gate, off_blks);

            size_t wo_k_blks = tp_q_dim_ / QK_K; // 8 (TP=2) or 16 (TP=1)
            alloc_q4k_soa(lw.wo, (size_t)HIDDEN_DIM * wo_k_blks);
            upload_q4k_cols_soa(two, r * (int)wo_k_blks, (int)wo_k_blks, lw.wo);

            alloc_q4k_soa(lw.ffn_gate, (size_t)tp_ffn_dim_ * k_hidden_blks);
            upload_q4k_rows_soa(tfg, r * tp_ffn_dim_, tp_ffn_dim_, lw.ffn_gate);

            alloc_q4k_soa(lw.ffn_up, (size_t)tp_ffn_dim_ * k_hidden_blks);
            upload_q4k_rows_soa(tfu, r * tp_ffn_dim_, tp_ffn_dim_, lw.ffn_up);

            size_t fd_k_blks = tp_ffn_dim_ / QK_K; // 39 (TP=2) or 78 (TP=1)
            alloc_q4k_soa(lw.ffn_down, (size_t)HIDDEN_DIM * fd_k_blks);
            upload_q4k_cols_soa(tfd, r * (int)fd_k_blks, (int)fd_k_blks, lw.ffn_down);

            lw.attn_norm      = upload_f32_tensor(gguf.require_tensor(p + "attn_norm.weight"));
            lw.attn_post_norm = upload_f32_tensor(gguf.require_tensor(p + "post_attention_norm.weight"));
            lw.attn_q_norm    = upload_f32_tensor(gguf.require_tensor(p + "attn_q_norm.weight"));
            lw.attn_k_norm    = upload_f32_tensor(gguf.require_tensor(p + "attn_k_norm.weight"));
            lw.ffn_norm       = upload_f32_tensor(gguf.require_tensor(p + "ffn_norm.weight"));
            lw.ffn_post_norm  = upload_f32_tensor(gguf.require_tensor(p + "post_ffw_norm.weight"));

            // Control vector direction.<il> (layers 1..51)
            if (has_cvec && il >= 1) {
                const TensorInfo* cv = cvec_gguf.get_tensor("direction." + std::to_string(il));
                if (cv && cv->nbytes == HIDDEN_DIM * sizeof(float)) {
                    std::vector<float> v(HIDDEN_DIM);
                    std::memcpy(v.data(), cv->data, cv->nbytes);
                    double norm2 = 0.0;
                    for (float x : v) norm2 += double(x) * double(x);
                    float inv_n = (norm2 > 1e-12) ? float(1.0 / std::sqrt(norm2)) : 0.0f;
                    for (float& x : v) x *= inv_n;
                    CUDA_CHECK(cudaMalloc(&lw.cvec_dir, cv->nbytes));
                    CUDA_CHECK(cudaMemcpy(lw.cvec_dir, v.data(), cv->nbytes, cudaMemcpyHostToDevice));
                }
            }

            // KV Cache allocation: SWA = FP16 (4096-slot ring), Global = Q4_0 (80B/tok/kv_head)
            int cap = is_swa_layer(il) ? SWA_RING_CAP : cfg.max_ctx;
            g.kv_cap[il] = cap;
            size_t kv_bytes = is_swa_layer(il)
                ? ((size_t)cap * tp_kv_heads_ * HEAD_DIM * sizeof(half))
                : ((size_t)cap * tp_kv_heads_ * sizeof(KVBlockQ4));
            CUDA_CHECK(cudaMalloc(&g.k_cache[il], kv_bytes));
            CUDA_CHECK(cudaMalloc(&g.v_cache[il], kv_bytes));
            if (is_swa_layer(il)) {
                CUDA_CHECK(cudaMalloc(&g.swa_k_snap[il], kv_bytes));
                CUDA_CHECK(cudaMalloc(&g.swa_v_snap[il], kv_bytes));
            }
        }

        // Activations
        CUDA_CHECK(cudaMalloc(&g.d_token_ids, max_m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g.d_pos,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g.d_res,       (size_t)max_m * HIDDEN_DIM       * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_norm,      (size_t)max_m * HIDDEN_DIM       * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_qkv_gate,  (size_t)max_m * tp_qkv_gate_dim_ * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_attn_out,  (size_t)max_m * tp_q_dim_        * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_partial,   (size_t)max_m * HIDDEN_DIM       * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_ffn_mid,   (size_t)max_m * tp_ffn_dim_      * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_ffn_gate,  (size_t)max_m * tp_ffn_dim_      * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_ffn_up,    (size_t)max_m * tp_ffn_dim_      * sizeof(half)));
        int max_log_m = std::max(DF_BLOCK_SIZE, 16);
        CUDA_CHECK(cudaMalloc(&g.d_logits,    (size_t)max_log_m * tp_vocab_size_ * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&g.d_argmax_i,  max_m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g.d_argmax_v,  max_m * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g.d_q8_buf,    (size_t)max_log_m * (tp_ffn_dim_ / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&g.d_ar_send,   (size_t)max_m * Q5_AR_ROW_BYTES));
        CUDA_CHECK(cudaMalloc(&g.d_ar_recv,   (size_t)max_m * Q5_AR_ROW_BYTES));

        // FP16 scratch for cublasGemmEx / FP8 Lt (sized for max matrix = tp_ffn_dim * HIDDEN_DIM)
        CUDA_CHECK(cudaMalloc(&g.d_scratch_f16, (size_t)tp_ffn_dim_ * HIDDEN_DIM * sizeof(half)));
        if (r == 0 && !cfg.dflash_path.empty()) {
            CUDA_CHECK(cudaMalloc(&g.d_target_feats, (size_t)max_m * DF_NUM_TARGET_LAYERS * HIDDEN_DIM * sizeof(half)));
        }

        // Warm up cuBLAS & cuBLASLt handles on this GPU so they never lazy-initialize/sync during AllReduce!
        {
            float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(g.cublas, g.stream);
            cublasGemmEx(g.cublas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha,
                         g.d_scratch_f16, CUDA_R_16F, 16, g.d_res, CUDA_R_16F, 16, &beta,
                         g.d_partial, CUDA_R_16F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            float ones[2] = { 1.0f, 1.0f };
            CUDA_CHECK(cudaMemcpyAsync(g.d_fp8_scales, ones, 2 * sizeof(float), cudaMemcpyHostToDevice, g.stream));
            launch_q4k_linear(g.d_norm, g.d_q8_buf, g.layers[0].wo, g.d_partial, g.d_scratch_f16,
                              g.cublas, g.cublas_lt, g.d_fp8_scales, 64, HIDDEN_DIM, tp_q_dim_, g.stream);
            CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }

        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        printf("[Engine] GPU %d ready: %.2f GB used / %.2f GB total (%.2f GB free)\n",
               r, (total_b - free_b) / 1e9, total_b / 1e9, free_b / 1e9);
    }

    if (!cfg.dflash_path.empty()) {
        if (!init_dflash(cfg.dflash_path)) {
            fprintf(stderr, "[Engine] Failed to initialize DFlash-2!\n");
            return false;
        }
    }

    if (!cfg.mmproj_path.empty()) {
        int vis_dev = (tp_size_ >= 2) ? 1 : 0;
        if (!vision_.init(cfg.mmproj_path, vis_dev)) {
            fprintf(stderr, "[Engine] Warning: failed to initialize mmproj VisionEncoder; continuing text-only.\n");
        }
    }

    reset_kv();
    if (cfg_.use_cuda_graph) {
        capture_decode_graph();
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("[Engine] Initialization complete in %.2f s!\n", ms / 1000.0);
    return true;
}

void GlimmerEngine::reset_kv() {
    if (snap_tokens_.size() >= 1024 && cache_ram_budget_bytes_ > 0) {
        evict_active_to_host();
    }
    pos_ = 0;
    snap_tokens_.clear();
    active_checkpoints_.clear();
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMemsetAsync(gpus_[r].d_pos, 0, sizeof(int), gpus_[r].stream));
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
}

bool GlimmerEngine::init_dflash(const std::string& path) {
    GGUFFile gguf;
    if (!gguf.open(path)) return false;
    printf("[DFlash-2] Loading drafter (%zu tensors): %s\n", gguf.num_tensors(), path.c_str());

    CUDA_CHECK(cudaSetDevice(0));

    // FC [5*HIDDEN_DIM=33280, HIDDEN_DIM=6656]
    const auto& t_fc = gguf.require_tensor("fc.weight");
    alloc_q4k_soa(df_.fc, (size_t)HIDDEN_DIM * (DF_NUM_TARGET_LAYERS * HIDDEN_DIM / QK_K));
    upload_q4k_rows_soa(t_fc, 0, HIDDEN_DIM, df_.fc);

    df_.enc_out_norm    = upload_f32_tensor(gguf.require_tensor("enc.output_norm.weight"));
    df_.out_norm        = upload_f32_tensor(gguf.require_tensor("output_norm.weight"));
    df_.selector_hidden = upload_bf16_as_f16_tensor(gguf.require_tensor("selector_hidden.weight"));

    // Keep selector_predecessor & selector_successor in host RAM (0 VRAM, 10us walk!)
    const auto& t_sp = gguf.require_tensor("selector_predecessor.weight");
    const auto& t_sn = gguf.require_tensor("selector_successor.weight");
    load_tensor_as_bf16_host(t_sp, df_.h_sel_prev);
    load_tensor_as_bf16_host(t_sn, df_.h_sel_next);

    for (int il = 0; il < DF_NUM_LAYERS; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        auto& l = df_.layers[il];

        auto load_q4 = [&](const std::string& name, Q4KMatrixSoA& dst) {
            const auto& t = gguf.require_tensor(name);
            size_t n_blks = (t.dims[0] / QK_K) * t.dims[1];
            alloc_q4k_soa(dst, n_blks);
            upload_q4k_rows_soa(t, 0, (int)t.dims[1], dst);
        };
        load_q4(p + "attn_q.weight",      l.wq);
        load_q4(p + "attn_k.weight",      l.wk);
        load_q4(p + "attn_v.weight",      l.wv);
        load_q4(p + "attn_output.weight", l.wo);
        load_q4(p + "ffn_gate.weight",    l.ffn_gate);
        load_q4(p + "ffn_up.weight",      l.ffn_up);
        load_q4(p + "ffn_down.weight",    l.ffn_down);

        l.attn_norm      = upload_f32_tensor(gguf.require_tensor(p + "attn_norm.weight"));
        l.ffn_norm       = upload_f32_tensor(gguf.require_tensor(p + "ffn_norm.weight"));
        l.attn_q_norm    = upload_f32_tensor(gguf.require_tensor(p + "attn_q_norm.weight"));
        l.attn_k_norm    = upload_f32_tensor(gguf.require_tensor(p + "attn_k_norm.weight"));
        l.attn_conv_base = upload_f32_tensor(gguf.require_tensor(p + "attn_conv_base"));
        l.ffn_conv_base  = upload_f32_tensor(gguf.require_tensor(p + "ffn_conv_base"));
        l.attn_conv_proj = upload_bf16_as_f16_tensor(gguf.require_tensor(p + "attn_conv_proj.weight"));
        l.ffn_conv_proj  = upload_bf16_as_f16_tensor(gguf.require_tensor(p + "ffn_conv_proj.weight"));

        size_t kv_bytes = (size_t)SWA_WINDOW * DF_KV_DIM * sizeof(half);
        CUDA_CHECK(cudaMalloc(&df_.k_cache[il], kv_bytes));
        CUDA_CHECK(cudaMalloc(&df_.v_cache[il], kv_bytes));
        CUDA_CHECK(cudaMalloc(&df_.k_snap[il],  kv_bytes));
        CUDA_CHECK(cudaMalloc(&df_.v_snap[il],  kv_bytes));
    }

    int B = DF_BLOCK_SIZE;
    CUDA_CHECK(cudaMalloc(&df_.d_block_ids, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&df_.d_inp_g,     (size_t)B * HIDDEN_DIM       * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_res,       (size_t)B * HIDDEN_DIM       * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_norm,      (size_t)B * HIDDEN_DIM       * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_conv_dyn,  (size_t)B * DF_CONV_PROJ_DIM * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_conv_out,  (size_t)B * HIDDEN_DIM       * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_q,         (size_t)B * DF_Q_DIM         * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_k,         (size_t)B * DF_KV_DIM        * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_v,         (size_t)B * DF_KV_DIM        * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_attn_out,  (size_t)B * DF_Q_DIM         * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_wo_out,    (size_t)B * HIDDEN_DIM       * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_ffn_mid,   (size_t)B * FFN_DIM          * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_ffn_g,     (size_t)B * FFN_DIM          * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_ffn_u,     (size_t)B * FFN_DIM          * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_sel_gate,  (size_t)B * DF_SELECTOR_RANK * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_bf16_scr,  (size_t)DF_CONV_PROJ_DIM * HIDDEN_DIM * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&df_.d_q8_df,     (size_t)B * (DF_NUM_TARGET_LAYERS * HIDDEN_DIM / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaHostAlloc(&df_.h_sel_gate, (size_t)B * DF_SELECTOR_RANK * sizeof(half), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&df_.h_block_ids, B * sizeof(int), cudaHostAllocDefault));
    for (int i = 1; i < B; ++i) df_.h_block_ids[i] = DF_MASK_TOKEN_ID;

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&df_.d_topk_idx[r], B * DF_SELECTOR_TOP_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&df_.d_topk_val[r], B * DF_SELECTOR_TOP_K * sizeof(float)));
        CUDA_CHECK(cudaHostAlloc(&df_.h_topk_idx[r], B * DF_SELECTOR_TOP_K * sizeof(int),   cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&df_.h_topk_val[r], B * DF_SELECTOR_TOP_K * sizeof(float), cudaHostAllocDefault));
    }

    CUDA_CHECK(cudaSetDevice(0));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    printf("[DFlash-2] Ready on GPU 0! (%.2f GB used / %.2f GB free)\n",
           (total_b - free_b) / 1e9, free_b / 1e9);
    df_.enabled = true;
    return true;
}

void GlimmerEngine::set_device_pos(int new_pos) {
    pos_ = new_pos;
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMemcpyAsync(gpus_[r].d_pos, &new_pos, sizeof(int), cudaMemcpyHostToDevice, gpus_[r].stream));
    }
}

void GlimmerEngine::dma_barrier() {
    int g = dma_bar_gen_.load(std::memory_order_relaxed);
    if (dma_bar_arrived_.fetch_add(1, std::memory_order_acq_rel) == 1) {
        dma_bar_arrived_.store(0, std::memory_order_relaxed);
        dma_bar_gen_.fetch_add(1, std::memory_order_release);
    } else {
        while (dma_bar_gen_.load(std::memory_order_acquire) == g) {}
    }
}

void GlimmerEngine::run_forward_on_gpu(int r, int M, bool compute_logits, bool all_logits, bool from_embd) {
    auto& g = gpus_[r];
    cudaStream_t st = g.stream;

    // 1. Token Embedding (or pre-loaded vision embeddings) + unweighted RMSNorm on GPU0, broadcast if TP=2
    if (r == 0) {
        if (from_embd) {
            launch_rms_norm(g.d_res, nullptr, g.d_res, M, HIDDEN_DIM, RMS_EPS, st);
        } else {
            launch_embed_rms_norm(g.tok_embd, g.d_token_ids, g.d_res, M, st);
        }
    }
    if (tp_size_ == 2) {
        launch_broadcast_gpu0_to_gpu1(g.d_res, h_bcast_buf_, h_bcast_flag_, r, 1, M, st);
    }

    // Pre-attention norm for layer 0
    launch_rms_norm(g.d_res, g.layers[0].attn_norm, g.d_norm, M, HIDDEN_DIM, RMS_EPS, st);

    int ar_step = 0;
    for (int il = 0; il < NUM_LAYERS; ++il) {
        // Capture target layer input features on GPU0 for DFlash-2: {2, 14, 26, 38, 50}
        if (r == 0 && df_.enabled && g.d_target_feats) {
            for (int t = 0; t < DF_NUM_TARGET_LAYERS; ++t) {
                if (il == DF_TARGET_LAYERS[t]) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        g.d_target_feats + (size_t)t * HIDDEN_DIM,
                        (size_t)DF_NUM_TARGET_LAYERS * HIDDEN_DIM * sizeof(half),
                        g.d_res,
                        (size_t)HIDDEN_DIM * sizeof(half),
                        (size_t)HIDDEN_DIM * sizeof(half),
                        M,
                        cudaMemcpyDeviceToDevice, st));
                    break;
                }
            }
        }

        const auto& lw = g.layers[il];

        // 1. Fused QKV + Attention Gate GEMV/GEMM
        launch_q4k_linear(g.d_norm, g.d_q8_buf, lw.qkv_gate, g.d_qkv_gate, g.d_scratch_f16, g.cublas,
                          g.cublas_lt, g.d_fp8_scales, M, tp_qkv_gate_dim_, HIDDEN_DIM, st);

        // 2. QK-Norm + RoPE + KV Cache write
        launch_qk_norm_rope_kv(g.d_qkv_gate, lw.attn_q_norm, lw.attn_k_norm,
                               g.k_cache[il], g.v_cache[il], g.d_pos,
                               M, g.kv_cap[il], is_swa_layer(il), st, tp_kv_heads_);

        // 3. Fused GQA Attention + Sigmoid Attention Output Gate
        launch_gated_attention(g.d_qkv_gate, g.k_cache[il], g.v_cache[il],
                               g.d_attn_out, g.d_pos, M, g.kv_cap[il], is_swa_layer(il), st,
                               (M >= 64) ? pos_ : -1, g.d_scratch_f16, g.cublas, tp_kv_heads_);

        // 4. wo projection
        launch_q4k_linear(g.d_attn_out, g.d_q8_buf, lw.wo, g.d_partial, g.d_scratch_f16, g.cublas,
                          g.cublas_lt, g.d_fp8_scales, M, HIDDEN_DIM, tp_q_dim_, st);

        // 5. Fused (AllReduce if TP=2) + Attn Post-Norm + Residual Add + Pre-FFN Norm!
        ++ar_step;
        int slot = ar_step & 1;
        if (tp_size_ == 1) {
            launch_local_epilogue(
                g.d_partial, g.d_res, lw.attn_post_norm, lw.ffn_norm,
                nullptr, 0.0f, g.d_res, g.d_norm, M, st);
        } else if (M >= 64) {
            size_t ar_q5_bytes = (size_t)M * Q5_AR_ROW_BYTES;
            launch_pack_ar_q5(g.d_partial, g.d_ar_send, M, st);
            CUDA_CHECK(cudaMemcpyAsync(h_ar_buf_[slot][r], g.d_ar_send, ar_q5_bytes, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            dma_barrier();
            CUDA_CHECK(cudaMemcpyAsync(g.d_ar_recv, h_ar_buf_[slot][1 - r], ar_q5_bytes, cudaMemcpyHostToDevice, st));
            launch_epilogue_q5_vram(
                g.d_partial, g.d_ar_recv, g.d_res, lw.attn_post_norm, lw.ffn_norm,
                nullptr, 0.0f, g.d_res, g.d_norm, M, st);
        } else {
            launch_fused_allreduce_epilogue(
                g.d_partial, g.d_res, lw.attn_post_norm, lw.ffn_norm,
                nullptr, 0.0f,
                g.d_res, g.d_norm,
                h_ar_buf_[slot][r], h_ar_buf_[slot][1 - r], h_ar_flags_,
                r, ar_step, M, st);
        }

        // 6. Fused SwiGLU FFN (gate + up -> silu(gate)*up)
        launch_q4k_swiglu(g.d_norm, g.d_q8_buf, lw.ffn_gate, lw.ffn_up, g.d_ffn_mid,
                          g.d_ffn_gate, g.d_ffn_up, g.d_scratch_f16, g.cublas,
                          g.cublas_lt, g.d_fp8_scales, M, tp_ffn_dim_, HIDDEN_DIM, st);

        // 7. ffn_down projection
        launch_q4k_linear(g.d_ffn_mid, g.d_q8_buf, lw.ffn_down, g.d_partial, g.d_scratch_f16, g.cublas,
                          g.cublas_lt, g.d_fp8_scales, M, HIDDEN_DIM, tp_ffn_dim_, st);

        // 8. Fused (AllReduce if TP=2) + FFN Post-Norm + Residual Add + CVec Ortho Proj + Next Pre-Norm!
        ++ar_step;
        slot = ar_step & 1;
        const float* next_nw = (il + 1 < NUM_LAYERS) ? g.layers[il + 1].attn_norm : g.out_norm;
        const float* cv_ptr  = (cfg_.cvec_dose != 0.0f) ? lw.cvec_dir : nullptr;
        if (tp_size_ == 1) {
            launch_local_epilogue(
                g.d_partial, g.d_res, lw.ffn_post_norm, next_nw,
                cv_ptr, cfg_.cvec_dose, g.d_res, g.d_norm, M, st);
        } else if (M >= 64) {
            size_t ar_q5_bytes = (size_t)M * Q5_AR_ROW_BYTES;
            launch_pack_ar_q5(g.d_partial, g.d_ar_send, M, st);
            CUDA_CHECK(cudaMemcpyAsync(h_ar_buf_[slot][r], g.d_ar_send, ar_q5_bytes, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            dma_barrier();
            CUDA_CHECK(cudaMemcpyAsync(g.d_ar_recv, h_ar_buf_[slot][1 - r], ar_q5_bytes, cudaMemcpyHostToDevice, st));
            launch_epilogue_q5_vram(
                g.d_partial, g.d_ar_recv, g.d_res, lw.ffn_post_norm, next_nw,
                cv_ptr, cfg_.cvec_dose, g.d_res, g.d_norm, M, st);
        } else {
            launch_fused_allreduce_epilogue(
                g.d_partial, g.d_res, lw.ffn_post_norm, next_nw,
                cv_ptr, cfg_.cvec_dose,
                g.d_res, g.d_norm,
                h_ar_buf_[slot][r], h_ar_buf_[slot][1 - r], h_ar_flags_,
                r, ar_step, M, st);
        }
    }

    // Advance device position counter
    launch_add_pos(g.d_pos, M, st);

    // LM Head (vocab-parallel on TP=2, full vocab on TP=1)
    if (compute_logits) {
        int n_log = all_logits ? M : 1;
        const half* norm_src = all_logits ? g.d_norm : (g.d_norm + (size_t)(M - 1) * HIDDEN_DIM);
        launch_q4k_linear(norm_src, g.d_q8_buf, g.lm_head, g.d_logits, g.d_scratch_f16, g.cublas,
                          g.cublas_lt, g.d_fp8_scales, n_log, tp_vocab_size_, HIDDEN_DIM, st);
        launch_logit_post_and_argmax(g.d_logits, g.d_argmax_i, g.d_argmax_v,
                                     n_log, r * tp_vocab_size_, st, tp_vocab_size_);
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_i_[r], g.d_argmax_i, n_log * sizeof(int),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_v_[r], g.d_argmax_v, n_log * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
}

void GlimmerEngine::df_inject(int n_tokens, int start_pos, int feat_offset) {
    if (!df_.enabled || n_tokens <= 0) return;
    CUDA_CHECK(cudaSetDevice(0));
    auto& g0 = gpus_[0];
    cudaStream_t st = g0.stream;

    // Process in chunks of DF_BLOCK_SIZE (16) so we reuse mma_m16n8k32 with zero extra scratch!
    for (int off = 0; off < n_tokens; off += DF_BLOCK_SIZE) {
        int m = std::min(DF_BLOCK_SIZE, n_tokens - off);
        const half* feat_src = g0.d_target_feats + (size_t)(feat_offset + off) * DF_NUM_TARGET_LAYERS * HIDDEN_DIM;

        // fc: [m, 33280] -> [m, 6656] + enc_out_norm
        launch_q4k_linear(feat_src, df_.d_q8_df, df_.fc, df_.d_res, g0.d_scratch_f16, g0.cublas,
                          g0.cublas_lt, g0.d_fp8_scales, m, HIDDEN_DIM, DF_NUM_TARGET_LAYERS * HIDDEN_DIM, st);
        launch_rms_norm(df_.d_res, df_.enc_out_norm, df_.d_inp_g, m, HIDDEN_DIM, RMS_EPS, st);

        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            const auto& l = df_.layers[il];
            launch_q4k_linear(df_.d_inp_g, df_.d_q8_df, l.wk, df_.d_k, g0.d_scratch_f16, g0.cublas,
                              g0.cublas_lt, g0.d_fp8_scales, m, DF_KV_DIM, HIDDEN_DIM, st);
            launch_q4k_linear(df_.d_inp_g, df_.d_q8_df, l.wv, df_.d_v, g0.d_scratch_f16, g0.cublas,
                              g0.cublas_lt, g0.d_fp8_scales, m, DF_KV_DIM, HIDDEN_DIM, st);
            launch_df_k_norm_rope_store(df_.d_k, df_.d_v, l.attn_k_norm,
                                        df_.k_cache[il], df_.v_cache[il],
                                        start_pos + off, m, st);
        }
    }
}

void GlimmerEngine::run_df_draft_on_gpu(int r) {
    const int B = DF_BLOCK_SIZE; // 16
    const int N_POS = B - 1;     // 15
    auto& g = gpus_[r];
    cudaStream_t st = g.stream;

    if (r == 0) {
        launch_embed_raw_q4k(g.tok_embd, df_.d_block_ids, df_.d_res, B, st);

        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            const auto& l = df_.layers[il];

            launch_rms_norm(df_.d_res, l.attn_norm, df_.d_norm, B, HIDDEN_DIM, RMS_EPS, st);
            launch_f16_linear(df_.d_norm, l.attn_conv_proj, df_.d_conv_dyn, g.cublas,
                              B, DF_CONV_PROJ_DIM, HIDDEN_DIM, st);
            launch_dflash2_conv(df_.d_norm, df_.d_conv_dyn, l.attn_conv_base, df_.d_conv_out, B, 0, st);

            launch_q4k_linear(df_.d_conv_out, df_.d_q8_df, l.wq, df_.d_q, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, DF_Q_DIM,  HIDDEN_DIM, st);
            launch_q4k_linear(df_.d_conv_out, df_.d_q8_df, l.wk, df_.d_k, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, DF_KV_DIM, HIDDEN_DIM, st);
            launch_q4k_linear(df_.d_conv_out, df_.d_q8_df, l.wv, df_.d_v, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, DF_KV_DIM, HIDDEN_DIM, st);

            launch_df_qk_norm_rope(df_.d_q, df_.d_k, l.attn_q_norm, l.attn_k_norm, g.d_pos, B, st);
            launch_df_attention(df_.d_q, df_.d_k, df_.d_v, df_.k_cache[il], df_.v_cache[il], df_.d_attn_out, g.d_pos, B, st, g.d_scratch_f16);
            launch_q4k_linear(df_.d_attn_out, df_.d_q8_df, l.wo, df_.d_wo_out, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, HIDDEN_DIM, DF_Q_DIM, st);
            launch_dflash2_conv(df_.d_wo_out, df_.d_conv_dyn, l.attn_conv_base, df_.d_conv_out, B, 1, st);
            launch_add_f16(df_.d_conv_out, df_.d_res, df_.d_res, (size_t)B * HIDDEN_DIM, st);

            launch_rms_norm(df_.d_res, l.ffn_norm, df_.d_norm, B, HIDDEN_DIM, RMS_EPS, st);
            launch_f16_linear(df_.d_norm, l.ffn_conv_proj, df_.d_conv_dyn, g.cublas,
                              B, DF_CONV_PROJ_DIM, HIDDEN_DIM, st);
            launch_dflash2_conv(df_.d_norm, df_.d_conv_dyn, l.ffn_conv_base, df_.d_conv_out, B, 0, st);

            launch_q4k_swiglu(df_.d_conv_out, df_.d_q8_df, l.ffn_gate, l.ffn_up, df_.d_ffn_mid,
                              df_.d_ffn_g, df_.d_ffn_u, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, FFN_DIM, HIDDEN_DIM, st);
            launch_q4k_linear(df_.d_ffn_mid, df_.d_q8_df, l.ffn_down, df_.d_wo_out, g.d_scratch_f16, g.cublas, g.cublas_lt, g.d_fp8_scales, B, HIDDEN_DIM, FFN_DIM, st);
            launch_dflash2_conv(df_.d_wo_out, df_.d_conv_dyn, l.ffn_conv_base, df_.d_conv_out, B, 1, st);
            launch_add_f16(df_.d_conv_out, df_.d_res, df_.d_res, (size_t)B * HIDDEN_DIM, st);
        }

        launch_rms_norm(df_.d_res, df_.out_norm, df_.d_norm, B, HIDDEN_DIM, RMS_EPS, st);
        launch_f16_linear(df_.d_norm + HIDDEN_DIM, df_.selector_hidden, df_.d_sel_gate, g.cublas,
                          N_POS, DF_SELECTOR_RANK, HIDDEN_DIM, st);
        CUDA_CHECK(cudaMemcpyAsync(df_.h_sel_gate, df_.d_sel_gate, (size_t)N_POS * DF_SELECTOR_RANK * sizeof(half),
                                   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(g.d_norm, df_.d_norm + HIDDEN_DIM, (size_t)N_POS * HIDDEN_DIM * sizeof(half),
                                   cudaMemcpyDeviceToDevice, st));
    }

    if (tp_size_ == 2) {
        launch_broadcast_gpu0_to_gpu1(g.d_norm, h_bcast_buf_, h_bcast_flag_, r, 1, N_POS, st);
    }
    launch_q4k_linear(g.d_norm, g.d_q8_buf, g.lm_head, g.d_logits, g.d_scratch_f16, g.cublas,
                      g.cublas_lt, g.d_fp8_scales, N_POS, tp_vocab_size_, HIDDEN_DIM, st);
    launch_topk16_logits(g.d_logits, df_.d_topk_idx[r], df_.d_topk_val[r],
                         N_POS, r * tp_vocab_size_, 1.0f, st, tp_vocab_size_);
    CUDA_CHECK(cudaMemcpyAsync(df_.h_topk_idx[r], df_.d_topk_idx[r], N_POS * DF_SELECTOR_TOP_K * sizeof(int),
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(df_.h_topk_val[r], df_.d_topk_val[r], N_POS * DF_SELECTOR_TOP_K * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
}

void GlimmerEngine::df_draft(int anchor_token, int cur_pos, int out_draft[DF_BLOCK_SIZE - 1]) {
    (void)cur_pos;
    const int B = DF_BLOCK_SIZE; // 16
    const int N_POS = B - 1;     // 15

    df_.h_block_ids[0] = anchor_token;
    h_bcast_flag_[0] = 0;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(df_.d_block_ids, df_.h_block_ids, B * sizeof(int),
                               cudaMemcpyHostToDevice, gpus_[0].stream));

    if (cfg_.use_cuda_graph && df_.draft_captured) {
        CUDA_CHECK(cudaGraphLaunch(df_.draft_exec[0], gpus_[0].stream));
        if (tp_size_ == 2) {
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaGraphLaunch(df_.draft_exec[1], gpus_[1].stream));
        }
    } else {
        run_df_draft_on_gpu(0);
        if (tp_size_ == 2) {
            CUDA_CHECK(cudaSetDevice(1));
            run_df_draft_on_gpu(1);
        }
    }

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }

    // CPU Selector Walk (takes ~10 microseconds!)
    int prev_tok = anchor_token;
    float cond[DF_SELECTOR_RANK];
    for (int p = 0; p < N_POS; ++p) {
        struct Cand { float v; int id; };
        Cand all32[32];
        int n_cand = tp_size_ * 16;
        for (int k = 0; k < 16; ++k) {
            all32[k] = { df_.h_topk_val[0][p * 16 + k], df_.h_topk_idx[0][p * 16 + k] };
            if (tp_size_ == 2) {
                all32[16 + k] = { df_.h_topk_val[1][p * 16 + k], df_.h_topk_idx[1][p * 16 + k] };
            }
        }
        if (n_cand > 16) {
            std::partial_sort(all32, all32 + 16, all32 + n_cand,
                              [](const Cand& a, const Cand& b) { return a.v > b.v; });
        }

        const uint16_t* pvec = &df_.h_sel_prev[(size_t)prev_tok * DF_SELECTOR_RANK];
        const half* gvec = df_.h_sel_gate + (size_t)p * DF_SELECTOR_RANK;
        for (int d = 0; d < DF_SELECTOR_RANK; ++d) {
            cond[d] = bf16_to_f32(pvec[d]) * __half2float(gvec[d]);
        }

        float best_score = -1e30f;
        int best_id = all32[0].id;
        for (int k = 0; k < 16; ++k) {
            const uint16_t* svec = &df_.h_sel_next[(size_t)all32[k].id * DF_SELECTOR_RANK];
            float dot = 0.0f;
            for (int d = 0; d < DF_SELECTOR_RANK; ++d) {
                dot += bf16_to_f32(svec[d]) * cond[d];
            }
            float score = dot + all32[k].v;
            if (score > best_score) {
                best_score = score;
                best_id = all32[k].id;
            }
        }
        out_draft[p] = best_id;
        prev_tok = best_id;
    }
}

int GlimmerEngine::decode_dflash_step(int anchor_token, std::vector<int>& out_tokens, int& out_drafted) {
    if (!df_.enabled) {
        int next_t = decode_step(anchor_token);
        out_tokens.push_back(next_t);
        out_drafted = 0;
        return 1;
    }

    int start_pos = pos_;
    int draft[DF_BLOCK_SIZE - 1];
    auto t0 = std::chrono::high_resolution_clock::now();
    df_draft(anchor_token, start_pos, draft);
    auto t1 = std::chrono::high_resolution_clock::now();
    out_drafted = DF_BLOCK_SIZE - 1; // 15

    int block[DF_BLOCK_SIZE];
    block[0] = anchor_token;
    for (int i = 0; i < DF_BLOCK_SIZE - 1; ++i) block[i + 1] = draft[i];

    // Verify all 16 tokens in ONE CUDA Graph pass!
    bool verify_ok = gpus_[0].verify_captured && (tp_size_ == 1 || gpus_[1].verify_captured);
    if (cfg_.use_cuda_graph && verify_ok) {
        h_ar_flags_[0]   = 0;
        h_ar_flags_[1]   = 0;
        h_bcast_flag_[0] = 0;
        std::memcpy(h_tok_pin_, block, DF_BLOCK_SIZE * sizeof(int));

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpyAsync(gpus_[0].d_token_ids, h_tok_pin_, DF_BLOCK_SIZE * sizeof(int),
                                   cudaMemcpyHostToDevice, gpus_[0].stream));
        CUDA_CHECK(cudaGraphLaunch(gpus_[0].verify_exec, gpus_[0].stream));

        if (tp_size_ == 2) {
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaGraphLaunch(gpus_[1].verify_exec, gpus_[1].stream));
        }

        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
        }
        pos_ += DF_BLOCK_SIZE;
    } else {
        forward_tokens(block, DF_BLOCK_SIZE, true, true);
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    int target_pred[DF_BLOCK_SIZE];
    for (int i = 0; i < DF_BLOCK_SIZE; ++i) {
        if (tp_size_ == 1) {
            target_pred[i] = h_argmax_i_[0][i];
        } else {
            target_pred[i] = (h_argmax_v_[0][i] >= h_argmax_v_[1][i]) ? h_argmax_i_[0][i] : h_argmax_i_[1][i];
        }
    }

    int n_accept = 0;
    while (n_accept < DF_BLOCK_SIZE - 1 && draft[n_accept] == target_pred[n_accept]) {
        out_tokens.push_back(draft[n_accept]);
        ++n_accept;
    }
    int bonus = target_pred[n_accept];
    out_tokens.push_back(bonus);
    int total_committed = n_accept + 1;

    set_device_pos(start_pos + total_committed);
    df_inject(total_committed, start_pos);
    auto t3 = std::chrono::high_resolution_clock::now();

    prof_draft_ms_  += std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_verify_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
    prof_inject_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
    ++prof_steps_;
    if (prof_steps_ == 31) {
        printf("[DFlash-2 Profile avg/step] draft=%.2f ms | verify=%.2f ms | inject=%.2f ms | total=%.2f ms\n",
               prof_draft_ms_ / prof_steps_, prof_verify_ms_ / prof_steps_, prof_inject_ms_ / prof_steps_,
               (prof_draft_ms_ + prof_verify_ms_ + prof_inject_ms_) / prof_steps_);
    }

    return total_committed;
}

void GlimmerEngine::capture_decode_graph() {
    printf("[Engine] Capturing CUDA Graphs (M=1 decode%s, TP=%d)...\n",
           df_.enabled ? " + M=16 DFlash-2 verify" : "", tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        if (g.decode_exec)  { cudaGraphExecDestroy(g.decode_exec); g.decode_exec = nullptr; }
        if (g.decode_graph) { cudaGraphDestroy(g.decode_graph);    g.decode_graph = nullptr; }

        CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeGlobal));
        run_forward_on_gpu(r, 1, true, false);
        CUDA_CHECK(cudaStreamEndCapture(g.stream, &g.decode_graph));
        CUDA_CHECK(cudaGraphInstantiate(&g.decode_exec, g.decode_graph, nullptr, nullptr, 0));
        g.graph_captured = true;

        if (df_.enabled) {
            if (g.verify_exec)  { cudaGraphExecDestroy(g.verify_exec); g.verify_exec = nullptr; }
            if (g.verify_graph) { cudaGraphDestroy(g.verify_graph);    g.verify_graph = nullptr; }
            CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeGlobal));
            run_forward_on_gpu(r, DF_BLOCK_SIZE, true, true);
            CUDA_CHECK(cudaStreamEndCapture(g.stream, &g.verify_graph));
            CUDA_CHECK(cudaGraphInstantiate(&g.verify_exec, g.verify_graph, nullptr, nullptr, 0));
            g.verify_captured = true;

            if (df_.draft_exec[r])  { cudaGraphExecDestroy(df_.draft_exec[r]); df_.draft_exec[r] = nullptr; }
            if (df_.draft_graph[r]) { cudaGraphDestroy(df_.draft_graph[r]);    df_.draft_graph[r] = nullptr; }
            CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeGlobal));
            run_df_draft_on_gpu(r);
            CUDA_CHECK(cudaStreamEndCapture(g.stream, &df_.draft_graph[r]));
            CUDA_CHECK(cudaGraphInstantiate(&df_.draft_exec[r], df_.draft_graph[r], nullptr, nullptr, 0));
        }
    }
    if (df_.enabled) df_.draft_captured = true;
    printf("[Engine] CUDA Graphs captured on both GPUs!\n");
}

void GlimmerEngine::forward_tokens(const int* h_tokens, int M, bool compute_logits, bool all_logits) {
    // Reset host-pinned sync flags before launching both GPUs
    h_ar_flags_[0]   = 0;
    h_ar_flags_[1]   = 0;
    h_bcast_flag_[0] = 0;

    std::memcpy(h_tok_pin_, h_tokens, M * sizeof(int));
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(gpus_[0].d_token_ids, h_tok_pin_, M * sizeof(int),
                               cudaMemcpyHostToDevice, gpus_[0].stream));

    // Launch GPU 0 (and GPU 1 concurrently on TP=2 so Windows WDDM queue flushes never deadlock AllReduce)
    if (tp_size_ == 2) {
        std::thread t1([&]() {
            CUDA_CHECK(cudaSetDevice(1));
            run_forward_on_gpu(1, M, compute_logits, all_logits, false);
            CUDA_CHECK(cudaStreamSynchronize(gpus_[1].stream));
        });
        CUDA_CHECK(cudaSetDevice(0));
        run_forward_on_gpu(0, M, compute_logits, all_logits, false);
        CUDA_CHECK(cudaStreamSynchronize(gpus_[0].stream));
        t1.join();
    } else {
        CUDA_CHECK(cudaSetDevice(0));
        run_forward_on_gpu(0, M, compute_logits, all_logits, false);
        CUDA_CHECK(cudaStreamSynchronize(gpus_[0].stream));
    }

    pos_ += M;
}

void GlimmerEngine::forward_embeddings(const half* h_embd, int M, bool compute_logits) {
    h_ar_flags_[0]   = 0;
    h_ar_flags_[1]   = 0;
    h_bcast_flag_[0] = 0;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(gpus_[0].d_res, h_embd, (size_t)M * HIDDEN_DIM * sizeof(half),
                               cudaMemcpyHostToDevice, gpus_[0].stream));

    if (tp_size_ == 2) {
        std::thread t1([&]() {
            CUDA_CHECK(cudaSetDevice(1));
            run_forward_on_gpu(1, M, compute_logits, false, true);
            CUDA_CHECK(cudaStreamSynchronize(gpus_[1].stream));
        });
        CUDA_CHECK(cudaSetDevice(0));
        run_forward_on_gpu(0, M, compute_logits, false, true);
        CUDA_CHECK(cudaStreamSynchronize(gpus_[0].stream));
        t1.join();
    } else {
        CUDA_CHECK(cudaSetDevice(0));
        run_forward_on_gpu(0, M, compute_logits, false, true);
        CUDA_CHECK(cudaStreamSynchronize(gpus_[0].stream));
    }

    pos_ += M;
}

void GlimmerEngine::save_prompt_snapshot() {
    const size_t swa_bytes = (size_t)SWA_RING_CAP * tp_kv_heads_ * HEAD_DIM * sizeof(half);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (is_swa_layer(il)) {
                CUDA_CHECK(cudaMemcpyAsync(g.swa_k_snap[il], g.k_cache[il], swa_bytes, cudaMemcpyDeviceToDevice, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(g.swa_v_snap[il], g.v_cache[il], swa_bytes, cudaMemcpyDeviceToDevice, g.stream));
            }
        }
    }
    if (df_.enabled) {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t df_bytes = (size_t)SWA_WINDOW * DF_KV_DIM * sizeof(half);
        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            CUDA_CHECK(cudaMemcpyAsync(df_.k_snap[il], df_.k_cache[il], df_bytes, cudaMemcpyDeviceToDevice, gpus_[0].stream));
            CUDA_CHECK(cudaMemcpyAsync(df_.v_snap[il], df_.v_cache[il], df_bytes, cudaMemcpyDeviceToDevice, gpus_[0].stream));
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
}

void GlimmerEngine::restore_prompt_snapshot() {
    const size_t swa_bytes = (size_t)SWA_RING_CAP * tp_kv_heads_ * HEAD_DIM * sizeof(half);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (is_swa_layer(il)) {
                CUDA_CHECK(cudaMemcpyAsync(g.k_cache[il], g.swa_k_snap[il], swa_bytes, cudaMemcpyDeviceToDevice, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(g.v_cache[il], g.swa_v_snap[il], swa_bytes, cudaMemcpyDeviceToDevice, g.stream));
            }
        }
    }
    if (df_.enabled) {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t df_bytes = (size_t)SWA_WINDOW * DF_KV_DIM * sizeof(half);
        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            CUDA_CHECK(cudaMemcpyAsync(df_.k_cache[il], df_.k_snap[il], df_bytes, cudaMemcpyDeviceToDevice, gpus_[0].stream));
            CUDA_CHECK(cudaMemcpyAsync(df_.v_cache[il], df_.v_snap[il], df_bytes, cudaMemcpyDeviceToDevice, gpus_[0].stream));
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
}

size_t GlimmerEngine::total_cache_bytes() const {
    size_t b = 0;
    for (const auto& cp : active_checkpoints_) b += cp.mem_bytes();
    for (const auto& s : host_slots_) b += s.mem_bytes();
    return b;
}

void GlimmerEngine::enforce_cache_budget() {
    if (cache_ram_budget_bytes_ == 0) {
        active_checkpoints_.clear();
        host_slots_.clear();
        return;
    }
    while (host_slots_.size() > 4 || total_cache_bytes() > cache_ram_budget_bytes_) {
        if (!host_slots_.empty()) {
            auto it = std::min_element(host_slots_.begin(), host_slots_.end(),
                [](const HostKVSlot& a, const HostKVSlot& b) { return a.last_used_seq < b.last_used_seq; });
            host_slots_.erase(it);
        } else if (active_checkpoints_.size() > 2) {
            // Thin out densest interior checkpoint while preserving earliest (Turn 1 / SysPrompt) and latest
            size_t best_idx = 1;
            int min_span = INT_MAX;
            for (size_t i = 1; i + 1 < active_checkpoints_.size(); ++i) {
                int span = active_checkpoints_[i + 1].pos - active_checkpoints_[i - 1].pos;
                if (span < min_span) { min_span = span; best_idx = i; }
            }
            active_checkpoints_.erase(active_checkpoints_.begin() + best_idx);
        } else {
            break;
        }
    }
}

GlimmerEngine::SwaCheckpoint GlimmerEngine::capture_swa_checkpoint(int at_pos, bool full_ring) {
    SwaCheckpoint cp;
    cp.pos = at_pos;
    int max_slots = full_ring ? SWA_RING_CAP : SWA_WINDOW;
    cp.saved_slots = std::min(at_pos, max_slots);
    if (cp.saved_slots <= 0) return cp;

    int win_start  = at_pos - cp.saved_slots;
    int s0         = win_start % SWA_RING_CAP;
    int first_len  = std::min(cp.saved_slots, SWA_RING_CAP - s0);
    int second_len = cp.saved_slots - first_len;

    int n_swa = 0;
    for (int il = 0; il < NUM_LAYERS; ++il) if (is_swa_layer(il)) ++n_swa;
    const size_t head_bytes = (size_t)cp.saved_slots * HEAD_DIM * sizeof(half);
    const size_t first_bytes = (size_t)first_len * HEAD_DIM * sizeof(half);
    const size_t second_bytes = (size_t)second_len * HEAD_DIM * sizeof(half);
    const size_t gpu_bytes = (size_t)n_swa * tp_kv_heads_ * head_bytes;

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        cp.swa_k[r].resize(gpu_bytes);
        cp.swa_v[r].resize(gpu_bytes);
        uint8_t* dst_k = cp.swa_k[r].data();
        uint8_t* dst_v = cp.swa_v[r].data();
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (!is_swa_layer(il)) continue;
            // When full_ring==true (evicting after decode), read from swa_k_snap; during prefill read from k_cache
            const half* src_k_base = full_ring ? g.swa_k_snap[il] : g.k_cache[il];
            const half* src_v_base = full_ring ? g.swa_v_snap[il] : g.v_cache[il];
            for (int kh = 0; kh < tp_kv_heads_; ++kh) {
                const half* hk = src_k_base + (size_t)kh * SWA_RING_CAP * HEAD_DIM;
                const half* hv = src_v_base + (size_t)kh * SWA_RING_CAP * HEAD_DIM;
                CUDA_CHECK(cudaMemcpyAsync(dst_k, hk + (size_t)s0 * HEAD_DIM, first_bytes, cudaMemcpyDeviceToHost, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(dst_v, hv + (size_t)s0 * HEAD_DIM, first_bytes, cudaMemcpyDeviceToHost, g.stream));
                if (second_len > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_k + first_bytes, hk, second_bytes, cudaMemcpyDeviceToHost, g.stream));
                    CUDA_CHECK(cudaMemcpyAsync(dst_v + first_bytes, hv, second_bytes, cudaMemcpyDeviceToHost, g.stream));
                }
                dst_k += head_bytes;
                dst_v += head_bytes;
            }
        }
    }
    if (df_.enabled) {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t df_layer_bytes = (size_t)SWA_WINDOW * DF_KV_DIM * sizeof(half);
        cp.df_k.resize((size_t)DF_NUM_LAYERS * df_layer_bytes);
        cp.df_v.resize((size_t)DF_NUM_LAYERS * df_layer_bytes);
        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            const half* sk = full_ring ? df_.k_snap[il] : df_.k_cache[il];
            const half* sv = full_ring ? df_.v_snap[il] : df_.v_cache[il];
            CUDA_CHECK(cudaMemcpyAsync(cp.df_k.data() + (size_t)il * df_layer_bytes, sk, df_layer_bytes, cudaMemcpyDeviceToHost, gpus_[0].stream));
            CUDA_CHECK(cudaMemcpyAsync(cp.df_v.data() + (size_t)il * df_layer_bytes, sv, df_layer_bytes, cudaMemcpyDeviceToHost, gpus_[0].stream));
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
    return cp;
}

void GlimmerEngine::restore_swa_checkpoint(const SwaCheckpoint& cp) {
    if (cp.saved_slots <= 0) return;
    int win_start  = cp.pos - cp.saved_slots;
    int s0         = win_start % SWA_RING_CAP;
    int first_len  = std::min(cp.saved_slots, SWA_RING_CAP - s0);
    int second_len = cp.saved_slots - first_len;

    const size_t head_bytes   = (size_t)cp.saved_slots * HEAD_DIM * sizeof(half);
    const size_t first_bytes  = (size_t)first_len * HEAD_DIM * sizeof(half);
    const size_t second_bytes = (size_t)second_len * HEAD_DIM * sizeof(half);

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        const uint8_t* src_k = cp.swa_k[r].data();
        const uint8_t* src_v = cp.swa_v[r].data();
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (!is_swa_layer(il)) continue;
            for (int kh = 0; kh < tp_kv_heads_; ++kh) {
                half* hk = g.k_cache[il] + (size_t)kh * SWA_RING_CAP * HEAD_DIM;
                half* hv = g.v_cache[il] + (size_t)kh * SWA_RING_CAP * HEAD_DIM;
                CUDA_CHECK(cudaMemcpyAsync(hk + (size_t)s0 * HEAD_DIM, src_k, first_bytes, cudaMemcpyHostToDevice, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(hv + (size_t)s0 * HEAD_DIM, src_v, first_bytes, cudaMemcpyHostToDevice, g.stream));
                if (second_len > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(hk, src_k + first_bytes, second_bytes, cudaMemcpyHostToDevice, g.stream));
                    CUDA_CHECK(cudaMemcpyAsync(hv, src_v + first_bytes, second_bytes, cudaMemcpyHostToDevice, g.stream));
                }
                src_k += head_bytes;
                src_v += head_bytes;
            }
        }
    }
    if (df_.enabled && !cp.df_k.empty()) {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t df_layer_bytes = (size_t)SWA_WINDOW * DF_KV_DIM * sizeof(half);
        for (int il = 0; il < DF_NUM_LAYERS; ++il) {
            CUDA_CHECK(cudaMemcpyAsync(df_.k_cache[il], cp.df_k.data() + (size_t)il * df_layer_bytes, df_layer_bytes, cudaMemcpyHostToDevice, gpus_[0].stream));
            CUDA_CHECK(cudaMemcpyAsync(df_.v_cache[il], cp.df_v.data() + (size_t)il * df_layer_bytes, df_layer_bytes, cudaMemcpyHostToDevice, gpus_[0].stream));
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
}

void GlimmerEngine::evict_active_to_host() {
    int snap_n = (int)snap_tokens_.size();
    if (snap_n < 1024 || cache_ram_budget_bytes_ == 0) return;

    // Avoid storing duplicate identical token sequence
    for (auto& s : host_slots_) {
        if (s.tokens == snap_tokens_) {
            s.last_used_seq = ++cache_seq_;
            return;
        }
    }

    HostKVSlot slot;
    slot.tokens = snap_tokens_;
    slot.last_used_seq = ++cache_seq_;

    int n_glob = 0;
    for (int il = 0; il < NUM_LAYERS; ++il) if (!is_swa_layer(il)) ++n_glob;
    const size_t head_bytes = (size_t)snap_n * sizeof(KVBlockQ4);
    const size_t gpu_bytes  = (size_t)n_glob * tp_kv_heads_ * head_bytes;

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        slot.global_k[r].resize(gpu_bytes);
        slot.global_v[r].resize(gpu_bytes);
        uint8_t* dst_k = slot.global_k[r].data();
        uint8_t* dst_v = slot.global_v[r].data();
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (is_swa_layer(il)) continue;
            int cap = g.kv_cap[il];
            for (int kh = 0; kh < tp_kv_heads_; ++kh) {
                const KVBlockQ4* hk = reinterpret_cast<const KVBlockQ4*>(g.k_cache[il]) + (size_t)kh * cap;
                const KVBlockQ4* hv = reinterpret_cast<const KVBlockQ4*>(g.v_cache[il]) + (size_t)kh * cap;
                CUDA_CHECK(cudaMemcpyAsync(dst_k, hk, head_bytes, cudaMemcpyDeviceToHost, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(dst_v, hv, head_bytes, cudaMemcpyDeviceToHost, g.stream));
                dst_k += head_bytes;
                dst_v += head_bytes;
            }
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }

    for (auto& cp : active_checkpoints_) {
        if (cp.pos < snap_n) slot.checkpoints.push_back(std::move(cp));
    }
    slot.checkpoints.push_back(capture_swa_checkpoint(snap_n, /*full_ring=*/true));
    host_slots_.push_back(std::move(slot));
    enforce_cache_budget();
}

void GlimmerEngine::restore_host_slot(int slot_idx, int reuse_len, const SwaCheckpoint& cp) {
    const auto& slot = host_slots_[slot_idx];
    const size_t slot_n = slot.tokens.size();
    const size_t stride_bytes = slot_n * sizeof(KVBlockQ4);
    const size_t copy_bytes   = (size_t)reuse_len * sizeof(KVBlockQ4);

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        auto& g = gpus_[r];
        const uint8_t* src_k = slot.global_k[r].data();
        const uint8_t* src_v = slot.global_v[r].data();
        for (int il = 0; il < NUM_LAYERS; ++il) {
            if (is_swa_layer(il)) continue;
            int cap = g.kv_cap[il];
            for (int kh = 0; kh < tp_kv_heads_; ++kh) {
                KVBlockQ4* hk = reinterpret_cast<KVBlockQ4*>(g.k_cache[il]) + (size_t)kh * cap;
                KVBlockQ4* hv = reinterpret_cast<KVBlockQ4*>(g.v_cache[il]) + (size_t)kh * cap;
                CUDA_CHECK(cudaMemcpyAsync(hk, src_k, copy_bytes, cudaMemcpyHostToDevice, g.stream));
                CUDA_CHECK(cudaMemcpyAsync(hv, src_v, copy_bytes, cudaMemcpyHostToDevice, g.stream));
                src_k += stride_bytes;
                src_v += stride_bytes;
            }
        }
    }
    restore_swa_checkpoint(cp);
    set_device_pos(reuse_len);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
    }
}

int GlimmerEngine::prefill(const std::vector<int>& tokens) {
    if (tokens.empty()) return 0;
    int n = (int)tokens.size();
    int chunk = cfg_.max_prefill_chunk;
    int inject_begin = std::max(0, n - SWA_WINDOW);
    for (int i = 0; i < n; i += chunk) {
        if (is_cancelled()) {
            live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
            if (pos_ > 0) {
                save_prompt_snapshot();
                snap_tokens_.assign(tokens.begin(), tokens.begin() + pos_);
            }
            return CANCELLED_TOKEN;
        }
        int m = std::min(chunk, n - i);
        int chunk_start = pos_;
        bool is_last = (i + m == n);
        auto ct0 = std::chrono::high_resolution_clock::now();
        forward_tokens(tokens.data() + i, m, is_last, false);
        if (df_.enabled) {
            int ov_start = std::max(i, inject_begin);
            int ov_end   = i + m;
            if (ov_end > ov_start) {
                df_inject(ov_end - ov_start, chunk_start + (ov_start - i), ov_start - i);
            }
        }
        double csec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ct0).count();
        if (csec > 1e-6) live_prefill_tps_.store(float(m / csec), std::memory_order_relaxed);
    }
    live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
    save_prompt_snapshot();
    snap_tokens_ = tokens;
    if (tp_size_ == 1) return h_argmax_i_[0][0];
    return (h_argmax_v_[0][0] >= h_argmax_v_[1][0]) ? h_argmax_i_[0][0] : h_argmax_i_[1][0];
}

int GlimmerEngine::prefill_cached(const std::vector<int>& tokens, int& out_cached_tokens) {
    out_cached_tokens = 0;
    if (tokens.empty()) return 0;
    if (is_cancelled()) return CANCELLED_TOKEN;
    int n = (int)tokens.size();
    int snap_n = (int)snap_tokens_.size();

    auto compute_lcp = [&](const std::vector<int>& ref) -> int {
        int lim = std::min(n, (int)ref.size());
        int lcp = 0;
        while (lcp < lim && ref[lcp] == tokens[lcp]) ++lcp;
        return std::min(lcp, n - 1);
    };

    enum CacheSrc { SRC_NONE = 0, SRC_ACTIVE_VRAM, SRC_ACTIVE_CP, SRC_HOST_SLOT };
    CacheSrc best_src = SRC_NONE;
    int best_reuse = 0;
    int best_slot_idx = -1;
    int best_cp_idx = -1;

    // 1) Active GPU direct VRAM hit (supports up to SWA_RING_CAP - SWA_WINDOW = 2048 tokens rollback!)
    int max_act = compute_lcp(snap_tokens_);
    if (max_act > 0) {
        int slack = (snap_n <= SWA_RING_CAP) ? snap_n : (SWA_RING_CAP - SWA_WINDOW);
        int lo = std::max(1, snap_n - slack);
        if (max_act >= lo) {
            best_reuse = max_act;
            best_src = SRC_ACTIVE_VRAM;
        }
        // 2) Active GPU intermediate checkpoints (for compaction / large truncation — zero Global KV copy!)
        for (int ci = 0; ci < (int)active_checkpoints_.size(); ++ci) {
            int r = active_checkpoints_[ci].max_valid_reuse(max_act);
            if (r > best_reuse) {
                best_reuse = r;
                best_src = SRC_ACTIVE_CP;
                best_cp_idx = ci;
            }
        }
    }

    // 3) Host-RAM Session Slots (survives interleaved compaction summarizer / title / subagent calls!)
    for (int si = 0; si < (int)host_slots_.size(); ++si) {
        int max_s = compute_lcp(host_slots_[si].tokens);
        if (max_s <= 0) continue;
        for (int ci = 0; ci < (int)host_slots_[si].checkpoints.size(); ++ci) {
            int r = host_slots_[si].checkpoints[ci].max_valid_reuse(max_s);
            int threshold = (best_src == SRC_HOST_SLOT) ? best_reuse : (best_reuse + 256);
            if (r > threshold) {
                best_reuse = r;
                best_src = SRC_HOST_SLOT;
                best_slot_idx = si;
                best_cp_idx = ci;
            }
        }
    }

    int reuse = best_reuse;
    if (best_src == SRC_ACTIVE_VRAM) {
        restore_prompt_snapshot();
        set_device_pos(reuse);
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
        }
        // Keep checkpoints <= reuse
        active_checkpoints_.erase(
            std::remove_if(active_checkpoints_.begin(), active_checkpoints_.end(),
                [reuse](const SwaCheckpoint& c) { return c.pos > reuse; }),
            active_checkpoints_.end());
    } else if (best_src == SRC_ACTIVE_CP) {
        restore_swa_checkpoint(active_checkpoints_[best_cp_idx]);
        set_device_pos(reuse);
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
        }
        active_checkpoints_.erase(
            std::remove_if(active_checkpoints_.begin(), active_checkpoints_.end(),
                [reuse](const SwaCheckpoint& c) { return c.pos > reuse; }),
            active_checkpoints_.end());
    } else if (best_src == SRC_HOST_SLOT) {
        // Extract target slot before evicting current active session so LRU cannot drop it
        host_slots_[best_slot_idx].last_used_seq = ++cache_seq_;
        HostKVSlot chosen = std::move(host_slots_[best_slot_idx]);
        host_slots_.erase(host_slots_.begin() + best_slot_idx);
        evict_active_to_host();
        // Temporarily push chosen back at back() to call restore_host_slot cleanly
        host_slots_.push_back(std::move(chosen));
        int cur_idx = (int)host_slots_.size() - 1;
        restore_host_slot(cur_idx, reuse, host_slots_[cur_idx].checkpoints[best_cp_idx]);
        active_checkpoints_.clear();
        for (const auto& cp : host_slots_[cur_idx].checkpoints) {
            if (cp.pos <= reuse) active_checkpoints_.push_back(cp);
        }
        // If we reused the entire slot, remove duplicate from host_slots_; otherwise keep full slot for future turns
        if (reuse >= (int)host_slots_[cur_idx].tokens.size() - 256) {
            host_slots_.erase(host_slots_.begin() + cur_idx);
        }
        enforce_cache_budget();
    } else {
        reset_kv();
    }

    out_cached_tokens = reuse;
    int chunk = cfg_.max_prefill_chunk;
    int last_cp_pos = active_checkpoints_.empty() ? 0 : active_checkpoints_.back().pos;
    constexpr int CP_INTERVAL = 8192;

    for (int i = reuse; i < n; i += chunk) {
        if (is_cancelled()) {
            live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
            if (pos_ > 0) {
                save_prompt_snapshot();
                snap_tokens_.assign(tokens.begin(), tokens.begin() + pos_);
            }
            return CANCELLED_TOKEN;
        }
        int m = std::min(chunk, n - i);
        int chunk_start = pos_;
        bool is_last = (i + m == n);
        auto ct0 = std::chrono::high_resolution_clock::now();
        forward_tokens(tokens.data() + i, m, is_last, false);
        if (df_.enabled) {
            // Inject DFlash features whenever within SWA_WINDOW of prompt end OR upcoming checkpoint
            bool near_end = (i + m > n - SWA_WINDOW);
            bool near_cp  = (cache_ram_budget_bytes_ > 0) && ((pos_ - last_cp_pos) >= (CP_INTERVAL - SWA_WINDOW));
            if (near_end || near_cp) {
                df_inject(m, chunk_start, 0);
            }
        }
        double csec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ct0).count();
        if (csec > 1e-6) live_prefill_tps_.store(float(m / csec), std::memory_order_relaxed);

        // Save lightweight Host-RAM SWA checkpoint every 8K tokens so future compaction/truncation reuses prefix
        if (!is_last && cache_ram_budget_bytes_ > 0 && (pos_ - last_cp_pos) >= CP_INTERVAL) {
            active_checkpoints_.push_back(capture_swa_checkpoint(pos_, /*full_ring=*/false));
            last_cp_pos = pos_;
            enforce_cache_budget();
        }
    }
    live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
    save_prompt_snapshot();
    snap_tokens_ = tokens;
    if (cache_ram_budget_bytes_ > 0 && n >= 2048 && (n - last_cp_pos) >= 2048) {
        active_checkpoints_.push_back(capture_swa_checkpoint(n, /*full_ring=*/false));
        enforce_cache_budget();
    }
    if (tp_size_ == 1) return h_argmax_i_[0][0];
    return (h_argmax_v_[0][0] >= h_argmax_v_[1][0]) ? h_argmax_i_[0][0] : h_argmax_i_[1][0];
}

int GlimmerEngine::prefill_tokens_chunk(const std::vector<int>& tokens, bool is_last) {
    if (tokens.empty()) return 0;
    int n = (int)tokens.size();
    int chunk = cfg_.max_prefill_chunk;
    for (int i = 0; i < n; i += chunk) {
        if (is_cancelled()) {
            live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
            return CANCELLED_TOKEN;
        }
        int m = std::min(chunk, n - i);
        int chunk_start = pos_;
        bool last_sub = is_last && (i + m == n);
        auto ct0 = std::chrono::high_resolution_clock::now();
        forward_tokens(tokens.data() + i, m, last_sub, false);
        if (df_.enabled) {
            df_inject(m, chunk_start, 0);
        }
        double csec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ct0).count();
        if (csec > 1e-6) live_prefill_tps_.store(float(m / csec), std::memory_order_relaxed);
    }
    if (is_last) live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
    if (!is_last) return 0;
    if (tp_size_ == 1) return h_argmax_i_[0][0];
    return (h_argmax_v_[0][0] >= h_argmax_v_[1][0]) ? h_argmax_i_[0][0] : h_argmax_i_[1][0];
}

int GlimmerEngine::prefill_image(const float* rgb_hwc, int width, int height, bool is_last, int* out_n_tokens) {
    if (out_n_tokens) *out_n_tokens = 0;
    if (!vision_.enabled()) return 0;
    if (is_cancelled()) return CANCELLED_TOKEN;
    std::vector<half> embd;
    int n_out = vision_.encode_image(rgb_hwc, width, height, embd);
    if (n_out <= 0) return 0;
    if (out_n_tokens) *out_n_tokens = n_out;

    int chunk = cfg_.max_prefill_chunk;
    for (int i = 0; i < n_out; i += chunk) {
        if (is_cancelled()) {
            live_prefill_tps_.store(0.0f, std::memory_order_relaxed);
            return CANCELLED_TOKEN;
        }
        int m = std::min(chunk, n_out - i);
        int chunk_start = pos_;
        bool last_sub = is_last && (i + m == n_out);
        forward_embeddings(embd.data() + (size_t)i * HIDDEN_DIM, m, last_sub);
        if (df_.enabled) {
            df_inject(m, chunk_start, 0);
        }
    }
    if (!is_last) return 0;
    if (tp_size_ == 1) return h_argmax_i_[0][0];
    return (h_argmax_v_[0][0] >= h_argmax_v_[1][0]) ? h_argmax_i_[0][0] : h_argmax_i_[1][0];
}

int GlimmerEngine::decode_step(int token_id) {
    bool graph_ok = gpus_[0].graph_captured && (tp_size_ == 1 || gpus_[1].graph_captured);
    if (cfg_.use_cuda_graph && graph_ok) {
        h_ar_flags_[0]   = 0;
        h_ar_flags_[1]   = 0;
        h_bcast_flag_[0] = 0;
        h_tok_pin_[0]    = token_id;

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpyAsync(gpus_[0].d_token_ids, h_tok_pin_, sizeof(int),
                                   cudaMemcpyHostToDevice, gpus_[0].stream));
        CUDA_CHECK(cudaGraphLaunch(gpus_[0].decode_exec, gpus_[0].stream));

        if (tp_size_ == 2) {
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaGraphLaunch(gpus_[1].decode_exec, gpus_[1].stream));
        }

        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(gpus_[r].stream));
        }
        pos_ += 1;
    } else {
        forward_tokens(&token_id, 1, true);
    }
    if (tp_size_ == 1) return h_argmax_i_[0][0];
    return (h_argmax_v_[0][0] >= h_argmax_v_[1][0]) ? h_argmax_i_[0][0] : h_argmax_i_[1][0];
}

void GlimmerEngine::copy_last_logits_to_host(std::vector<float>& out_logits) {
    out_logits.resize(VOCAB_SIZE);
    std::vector<half> tmp(tp_vocab_size_);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMemcpy(tmp.data(), gpus_[r].d_logits, tp_vocab_size_ * sizeof(half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < tp_vocab_size_; ++i) {
            out_logits[r * tp_vocab_size_ + i] = __half2float(tmp[i]);
        }
    }
}

} // namespace glimmer

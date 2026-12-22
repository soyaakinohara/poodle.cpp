#include "kernels.hpp"
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>

namespace glimmer {

// ============================================================================
// Device Helpers: Warp Reduction & Q4_K Scale Unpacking
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* __restrict__ q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

// ============================================================================
// 1. Embedding Lookup (Q4_K) + Unweighted RMSNorm (eps = 1e-5)
// ============================================================================

__global__ void embed_rms_norm_kernel(
    const block_q4_K* __restrict__ tok_embd,
    const int* __restrict__ token_ids,
    half* __restrict__ out,
    int M
) {
    // 1 block per token, 256 threads
    int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    int tid = threadIdx.x;
    int token_id = token_ids[tok_idx];
    const int n_blocks = HIDDEN_DIM / QK_K; // 26
    const block_q4_K* row = tok_embd + (size_t)token_id * n_blocks;

    __shared__ float s_emb[HIDDEN_DIM];
    __shared__ float s_reduce[8];

    float sum_sq = 0.0f;
    // 256 threads: thread tid handles element (tid % 32) in chunk (tid / 32)...
    // Simpler: loop over 26 super-blocks, each thread handles 1 element out of 256!
    for (int b = 0; b < n_blocks; ++b) {
        const block_q4_K& blk = row[b];
        float d    = fp16_bits_to_f32(blk.d);
        float dmin = fp16_bits_to_f32(blk.dmin);

        int c = tid >> 6;         // 0..3 (chunk of 64)
        int in_c = tid & 63;      // 0..63
        int is_hi = in_c >> 5;    // 0 or 1
        int l = in_c & 31;        // 0..31
        int sub = 2 * c + is_hi;  // 0..7
        uint8_t sc, mn;
        get_scale_min_k4(sub, blk.scales, sc, mn);
        uint8_t qb = blk.qs[c * 32 + l];
        int q = is_hi ? (qb >> 4) : (qb & 0xF);
        float val = d * float(sc) * float(q) - dmin * float(mn);
        s_emb[b * QK_K + tid] = val;
        sum_sq += val * val;
    }

    // Block reduce sum_sq (256 threads = 8 warps)
    sum_sq = warp_reduce_sum(sum_sq);
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_reduce[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < 8) ? s_reduce[lane_id] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane_id == 0) s_reduce[0] = rsqrtf(v / float(HIDDEN_DIM) + RMS_EPS);
    }
    __syncthreads();
    float inv_rms = s_reduce[0];

    half* out_row = out + (size_t)tok_idx * HIDDEN_DIM;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        out_row[i] = __float2half(s_emb[i] * inv_rms);
    }
}

void launch_embed_rms_norm(
    const block_q4_K* tok_embd,
    const int* d_token_ids,
    half* d_out,
    int M,
    cudaStream_t stream
) {
    embed_rms_norm_kernel<<<M, 256, 0, stream>>>(tok_embd, d_token_ids, d_out, M);
}

// ============================================================================
// 2. Standalone RMSNorm
// ============================================================================

__global__ void rms_norm_kernel(
    const half* __restrict__ in,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const half* x = in + (size_t)row * D;
    half* y = out + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_red[8];
    int wid = tid >> 5, lid = tid & 31;
    if (lid == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < (blockDim.x >> 5)) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) s_red[0] = rsqrtf(v / float(D) + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    if (weight) {
        for (int i = tid; i < D; i += blockDim.x) {
            y[i] = __float2half(__half2float(x[i]) * inv_rms * weight[i]);
        }
    } else {
        for (int i = tid; i < D; i += blockDim.x) {
            y[i] = __float2half(__half2float(x[i]) * inv_rms);
        }
    }
}

void launch_rms_norm(
    const half* d_in,
    const float* d_weight,
    half* d_out,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    rms_norm_kernel<<<M, 256, 0, stream>>>(d_in, d_weight, d_out, M, D, eps);
}

// ============================================================================
// 3. ULTRA-FAST SoA LDG.128 Q4_K x Q8_1 (__dp4a) GEMV / GEMM (423 GB/s!)
// ============================================================================

__global__ void quantize_q8_1_kernel(const half* __restrict__ X, block_q8_1* __restrict__ Y, int M, int K) {
    int n_blocks_per_row = K / 32;
    int total_blocks = M * n_blocks_per_row;
    int blk_idx = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x & 31;

    float v = __half2float(X[(size_t)blk_idx * 32 + lane]);
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffff, amax, 0);
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    Y[blk_idx].qs[lane] = (int8_t)q;

    float sum_q = warp_reduce_sum(float(q));
    if (lane == 0) {
        __half2 ds_h2 = __floats2half2_rn(d, d * sum_q);
        Y[blk_idx].ds = *reinterpret_cast<uint32_t*>(&ds_h2);
    }
}

void launch_quantize_q8_1(
    const half* d_in,
    block_q8_1* d_out,
    int M,
    int K,
    cudaStream_t stream
) {
    int total_blocks = M * (K / 32);
    int grid = (total_blocks + 7) / 8;
    quantize_q8_1_kernel<<<grid, 256, 0, stream>>>(d_in, d_out, M, K);
}

// Helper: unpack sub-block (2*c, 2*c+1) from 12-byte scales stored in (u0, u1, u2)
__device__ __forceinline__ void get_scale_min_k4_u32(
    int c, uint32_t u0, uint32_t u1, uint32_t u2,
    uint8_t& sc0, uint8_t& mn0, uint8_t& sc1, uint8_t& mn1
) {
    if (c == 0) {
        sc0 = u0 & 63;          mn0 = u1 & 63;
        sc1 = (u0 >> 8) & 63;   mn1 = (u1 >> 8) & 63;
    } else if (c == 1) {
        sc0 = (u0 >> 16) & 63;  mn0 = (u1 >> 16) & 63;
        sc1 = (u0 >> 24) & 63;  mn1 = (u1 >> 24) & 63;
    } else if (c == 2) {
        sc0 = (u2 & 0xF)         | (((u0 >> 6)  & 3) << 4);
        mn0 = ((u2 >> 4)  & 0xF) | (((u1 >> 6)  & 3) << 4);
        sc1 = ((u2 >> 8)  & 0xF) | (((u0 >> 14) & 3) << 4);
        mn1 = ((u2 >> 12) & 0xF) | (((u1 >> 14) & 3) << 4);
    } else {
        sc0 = ((u2 >> 16) & 0xF) | (((u0 >> 22) & 3) << 4);
        mn0 = ((u2 >> 20) & 0xF) | (((u1 >> 22) & 3) << 4);
        sc1 = ((u2 >> 24) & 0xF) | (((u0 >> 30) & 3) << 4);
        mn1 = ((u2 >> 28) & 0xF) | (((u1 >> 30) & 3) << 4);
    }
}

// N8-Native Q4_K GEMV (M=1):
// Layout: qs_n8 [N/8, n_blocks, 2, 32] uint4, hdr_n8 [N/8, n_blocks, 8] uint4.
// 1 warp computes 8 output rows simultaneously (gid=0..7 is row, tid4=0..3 is 1/4 of K=32)!
// TWO 512-byte contiguous LDG.128 loads per super-block -> saturates 423 GB/s per GPU!
__global__ void q4k_soa_gemv_m1_kernel(
    const block_q8_1* __restrict__ X,
    const uint4* __restrict__ qs_n8,
    const uint4* __restrict__ hdr_n8,
    half* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;  // 0..7 (row in tile)
    const int tid4    = lane & 3;   // 0..3 (which 4-byte word in 16-byte half-chunk)
    const int n8_idx  = blockIdx.x * 8 + warp_id;
    const int row     = n8_idx * 8 + gid;
    if (n8_idx * 8 >= N) return;

    const int n_blocks = K / QK_K;
    const uint4* qs_base  = qs_n8  + (size_t)n8_idx * n_blocks * 64;
    const uint4* hdr_base = hdr_n8 + (size_t)n8_idx * n_blocks * 8;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint4 q01 = __ldg(&qs_base[b * 64 + lane]);
        const uint4 q23 = __ldg(&qs_base[b * 64 + 32 + lane]);
        const uint4 hdr = __ldg(&hdr_base[b * 8 + gid]);
        float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));

        uint32_t ql[4] = { q01.x, q01.z, q23.x, q23.z };
        uint32_t qh[4] = { q01.y, q01.w, q23.y, q23.w };

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4_u32(c, hdr.y, hdr.z, hdr.w, sc0, mn0, sc1, mn1);

            const block_q8_1& x_lo = X[b * 8 + 2 * c];
            const block_q8_1& x_hi = X[b * 8 + 2 * c + 1];
            int xl0 = __ldg(reinterpret_cast<const int*>(x_lo.qs) + tid4);
            int xl1 = __ldg(reinterpret_cast<const int*>(x_lo.qs) + 4 + tid4);
            int xh0 = __ldg(reinterpret_cast<const int*>(x_hi.qs) + tid4);
            int xh1 = __ldg(reinterpret_cast<const int*>(x_hi.qs) + 4 + tid4);

            int dot_lo = __dp4a((int)(ql[c] & 0x0F0F0F0Fu), xl0, 0);
            dot_lo     = __dp4a((int)(qh[c] & 0x0F0F0F0Fu), xl1, dot_lo);
            int dot_hi = __dp4a((int)((ql[c] >> 4) & 0x0F0F0F0Fu), xh0, 0);
            dot_hi     = __dp4a((int)((qh[c] >> 4) & 0x0F0F0F0Fu), xh1, dot_hi);

            uint32_t dsu_lo = __ldg(&x_lo.ds);
            uint32_t dsu_hi = __ldg(&x_hi.ds);
            float2 ds_lo = __half22float2(*reinterpret_cast<const __half2*>(&dsu_lo));
            float2 ds_hi = __half22float2(*reinterpret_cast<const __half2*>(&dsu_hi));

            float term = dm.x * (float(sc0) * ds_lo.x * float(dot_lo) + float(sc1) * ds_hi.x * float(dot_hi));
            if (tid4 == 0) {
                term -= dm.y * (float(mn0) * ds_lo.y + float(mn1) * ds_hi.y);
            }
            acc += term;
        }
    }

    // Reduce across 4 lanes (tid4 = 0..3) within each gid!
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (tid4 == 0 && row < N) {
        Y[row] = __float2half(acc);
    }
}

__global__ void dequant_q4k_soa_to_f16_kernel(
    const uint4* __restrict__ qs_n8,
    const uint4* __restrict__ hdr_n8,
    half* __restrict__ out,
    int N,
    int n_blocks
) {
    // 1 warp per (n8_idx, b): dequantizes 8 rows x 256 elements from N8-native layout!
    size_t tile = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    size_t total_tiles = (size_t)(N / 8) * n_blocks;
    if (tile >= total_tiles) return;

    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid4 = lane & 3;
    int n8_idx = (int)(tile / n_blocks);
    int b      = (int)(tile % n_blocks);
    int row    = n8_idx * 8 + gid;

    const uint4 q01 = __ldg(&qs_n8[tile * 64 + lane]);
    const uint4 q23 = __ldg(&qs_n8[tile * 64 + 32 + lane]);
    const uint4 hdr = __ldg(&hdr_n8[tile * 8 + gid]);
    float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));

    uint32_t ql[4] = { q01.x, q01.z, q23.x, q23.z };
    uint32_t qh[4] = { q01.y, q01.w, q23.y, q23.w };

    half* dst = out + ((size_t)row * n_blocks + b) * QK_K;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_u32(c, hdr.y, hdr.z, hdr.w, sc0, mn0, sc1, mn1);
        float d0 = dm.x * float(sc0), m0 = dm.y * float(mn0);
        float d1 = dm.x * float(sc1), m1 = dm.y * float(mn1);

        auto write4 = [&](uint32_t q4, int base_off) {
            __half2 lo0 = __floats2half2_rn(d0 * float((q4 >>  0) & 0xF) - m0, d0 * float((q4 >>  8) & 0xF) - m0);
            __half2 lo1 = __floats2half2_rn(d0 * float((q4 >> 16) & 0xF) - m0, d0 * float((q4 >> 24) & 0xF) - m0);
            __half2 hi0 = __floats2half2_rn(d1 * float((q4 >>  4) & 0xF) - m1, d1 * float((q4 >> 12) & 0xF) - m1);
            __half2 hi1 = __floats2half2_rn(d1 * float((q4 >> 20) & 0xF) - m1, d1 * float((q4 >> 28) & 0xF) - m1);
            uint2 lo_u, hi_u;
            reinterpret_cast<__half2*>(&lo_u)[0] = lo0;
            reinterpret_cast<__half2*>(&lo_u)[1] = lo1;
            reinterpret_cast<__half2*>(&hi_u)[0] = hi0;
            reinterpret_cast<__half2*>(&hi_u)[1] = hi1;
            *reinterpret_cast<uint2*>(dst + base_off)      = lo_u;
            *reinterpret_cast<uint2*>(dst + base_off + 32) = hi_u;
        };
        write4(ql[c], c * 64 + tid4 * 4);
        write4(qh[c], c * 64 + 16 + tid4 * 4);
    }
}

__global__ void dequant_q4k_soa_to_fp8_kernel(
    const uint4* __restrict__ qs_n8,
    const uint4* __restrict__ hdr_n8,
    uint8_t* __restrict__ out,
    float* __restrict__ d_w_scale_out,
    float w_scale,
    int N,
    int n_blocks
) {
    size_t tile = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    size_t total_tiles = (size_t)(N / 8) * n_blocks;
    if (tile >= total_tiles) return;

    int lane = threadIdx.x & 31;
    if (tile == 0 && lane == 0 && d_w_scale_out) {
        *d_w_scale_out = w_scale;
    }

    int gid  = lane >> 2;
    int tid4 = lane & 3;
    int n8_idx = (int)(tile / n_blocks);
    int b      = (int)(tile % n_blocks);
    int row    = n8_idx * 8 + gid;

    const uint4 q01 = __ldg(&qs_n8[tile * 64 + lane]);
    const uint4 q23 = __ldg(&qs_n8[tile * 64 + 32 + lane]);
    const uint4 hdr = __ldg(&hdr_n8[tile * 8 + gid]);
    float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    float inv_ws = (w_scale > 0.0f) ? (1.0f / w_scale) : 0.0f;

    uint32_t ql[4] = { q01.x, q01.z, q23.x, q23.z };
    uint32_t qh[4] = { q01.y, q01.w, q23.y, q23.w };

    uint8_t* dst = out + ((size_t)row * n_blocks + b) * QK_K;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_u32(c, hdr.y, hdr.z, hdr.w, sc0, mn0, sc1, mn1);
        float d0 = dm.x * float(sc0) * inv_ws, m0 = dm.y * float(mn0) * inv_ws;
        float d1 = dm.x * float(sc1) * inv_ws, m1 = dm.y * float(mn1) * inv_ws;

        auto write4 = [&](uint32_t q4, int base_off) {
            __nv_fp8_e4m3 l0(d0 * float((q4 >>  0) & 0xF) - m0);
            __nv_fp8_e4m3 l1(d0 * float((q4 >>  8) & 0xF) - m0);
            __nv_fp8_e4m3 l2(d0 * float((q4 >> 16) & 0xF) - m0);
            __nv_fp8_e4m3 l3(d0 * float((q4 >> 24) & 0xF) - m0);
            uint32_t lo_u = (uint32_t)l0.__x | ((uint32_t)l1.__x << 8)
                          | ((uint32_t)l2.__x << 16) | ((uint32_t)l3.__x << 24);

            __nv_fp8_e4m3 h0(d1 * float((q4 >>  4) & 0xF) - m1);
            __nv_fp8_e4m3 h1(d1 * float((q4 >> 12) & 0xF) - m1);
            __nv_fp8_e4m3 h2(d1 * float((q4 >> 20) & 0xF) - m1);
            __nv_fp8_e4m3 h3(d1 * float((q4 >> 28) & 0xF) - m1);
            uint32_t hi_u = (uint32_t)h0.__x | ((uint32_t)h1.__x << 8)
                          | ((uint32_t)h2.__x << 16) | ((uint32_t)h3.__x << 24);

            *reinterpret_cast<uint32_t*>(dst + base_off)      = lo_u;
            *reinterpret_cast<uint32_t*>(dst + base_off + 32) = hi_u;
        };
        write4(ql[c], c * 64 + tid4 * 4);
        write4(qh[c], c * 64 + 16 + tid4 * 4);
    }
}

__global__ void amax_scale_f16_kernel(const half* __restrict__ in, float* __restrict__ d_scale_out, size_t n_vec8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float amax = 0.0f;
    for (size_t i = idx; i < n_vec8; i += stride) {
        float4 v = in4[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(h2[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float s_m[8];
    int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
    if (lid == 0) s_m[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_m[lid] : 0.0f;
        v = warp_reduce_max(v);
        if (lid == 0 && v > 0.0f) {
            float sc = v / 448.0f;
            atomicMax(reinterpret_cast<int*>(d_scale_out), __float_as_int(sc));
        }
    }
}

__global__ void cast_f16_to_fp8_kernel(const half* __restrict__ in, uint8_t* __restrict__ out, const float* __restrict__ d_scale_in, size_t n_vec8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    float sc = *d_scale_in;
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float4 v = reinterpret_cast<const float4*>(in)[idx];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
    __nv_fp8_e4m3 p0(f0.x * inv_s), p1(f0.y * inv_s), p2(f1.x * inv_s), p3(f1.y * inv_s);
    __nv_fp8_e4m3 p4(f2.x * inv_s), p5(f2.y * inv_s), p6(f3.x * inv_s), p7(f3.y * inv_s);
    uint2 out8;
    out8.x = (uint32_t)p0.__x | ((uint32_t)p1.__x << 8) | ((uint32_t)p2.__x << 16) | ((uint32_t)p3.__x << 24);
    out8.y = (uint32_t)p4.__x | ((uint32_t)p5.__x << 8) | ((uint32_t)p6.__x << 16) | ((uint32_t)p7.__x << 24);
    reinterpret_cast<uint2*>(out)[idx] = out8;
}

static void quantize_f16_to_fp8_tensor(const half* d_in, uint8_t* d_out, float* d_x_scale, int M, int K, cudaStream_t stream) {
    size_t n_vec8 = ((size_t)M * K) / 8;
    cudaMemsetAsync(d_x_scale, 0, sizeof(float), stream);
    int red_blocks = (int)min((size_t)256, (n_vec8 + 255) / 256);
    amax_scale_f16_kernel<<<red_blocks, 256, 0, stream>>>(d_in, d_x_scale, n_vec8);
    int cast_blocks = (int)((n_vec8 + 255) / 256);
    cast_f16_to_fp8_kernel<<<cast_blocks, 256, 0, stream>>>(d_in, d_out, d_x_scale, n_vec8);
}

static void run_fp8_cublaslt_gemm(
    cublasLtHandle_t lt,
    const uint8_t* d_W_fp8,
    const uint8_t* d_X_fp8,
    half* d_Y,
    const float* d_scale_W,
    const float* d_scale_X,
    void* d_work,
    size_t work_bytes,
    int M, int N, int K,
    cudaStream_t stream
) {
    cublasLtMatmulDesc_t opDesc;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_W, sizeof(d_scale_W));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_X, sizeof(d_scale_X));

    cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16F,     N, M, N);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &work_bytes, sizeof(work_bytes));

    cublasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned);

    float alpha = 1.0f, beta = 0.0f;
    if (returned > 0) {
        cublasLtMatmul(lt, opDesc, &alpha, d_W_fp8, aDesc, d_X_fp8, bDesc, &beta,
                       d_Y, cDesc, d_Y, cDesc, &heur.algo, d_work, work_bytes, stream);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}

// 356 GB/s N8-Native 2xN8 (N=16/warp) sm_120 INT8 Tensor Core Q4_K x Q8_1 GEMM for M in [2..16]!
__global__ void q4k_soa_mma_m16_kernel(
    const block_q8_1* __restrict__ X,
    const uint4* __restrict__ qs_n8,
    const uint4* __restrict__ hdr_n8,
    half* __restrict__ Y,
    int N,
    int K,
    int M_actual
) {
    const int warp_id = threadIdx.x >> 5;   // 0..3
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;          // 0..7
    const int tid4    = lane & 3;           // 0..3
    const int n8_0    = (blockIdx.x * 4 + warp_id) * 2;
    const int n8_1    = n8_0 + 1;
    const int n_base0 = n8_0 * 8;
    const int n_base1 = n8_1 * 8;
    const bool has_t0 = (n_base0 < N);
    const bool has_t1 = (n_base1 < N);

    const int n_blocks = K / QK_K;
    const int x_stride = K / 32;

    __shared__ block_q8_1 s_X[16][8];

    float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f, a3_1 = 0.0f;
    const int col0 = tid4 * 2;
    const int col1 = tid4 * 2 + 1;

    const uint4* qs_b0  = qs_n8  + (size_t)n8_0 * n_blocks * 64;
    const uint4* hdr_b0 = hdr_n8 + (size_t)n8_0 * n_blocks * 8;
    const uint4* qs_b1  = qs_n8  + (size_t)n8_1 * n_blocks * 64;
    const uint4* hdr_b1 = hdr_n8 + (size_t)n8_1 * n_blocks * 8;

    for (int b = 0; b < n_blocks; ++b) {
        int m_ld = threadIdx.x >> 3;
        int s_ld = threadIdx.x & 7;
        if (m_ld < M_actual) {
            s_X[m_ld][s_ld] = X[m_ld * x_stride + b * 8 + s_ld];
        } else {
            s_X[m_ld][s_ld].ds = 0;
            *reinterpret_cast<int4*>(&s_X[m_ld][s_ld].qs[0])  = make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(&s_X[m_ld][s_ld].qs[16]) = make_int4(0,0,0,0);
        }

        uint4 q01_0 = make_uint4(0,0,0,0), q23_0 = make_uint4(0,0,0,0), hdr0 = make_uint4(0,0,0,0);
        if (has_t0) {
            q01_0 = __ldg(&qs_b0[b * 64 + lane]);
            q23_0 = __ldg(&qs_b0[b * 64 + 32 + lane]);
            hdr0  = __ldg(&hdr_b0[b * 8 + gid]);
        }

        uint4 q01_1 = make_uint4(0,0,0,0), q23_1 = make_uint4(0,0,0,0), hdr1 = make_uint4(0,0,0,0);
        if (has_t1) {
            q01_1 = __ldg(&qs_b1[b * 64 + lane]);
            q23_1 = __ldg(&qs_b1[b * 64 + 32 + lane]);
            hdr1  = __ldg(&hdr_b1[b * 8 + gid]);
        }
        __syncthreads();

        if (has_t0) {
            float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
            float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&hdr1.x));

            uint32_t ql0[4] = { q01_0.x, q01_0.z, q23_0.x, q23_0.z };
            uint32_t qh0[4] = { q01_0.y, q01_0.w, q23_0.y, q23_0.w };
            uint32_t ql1[4] = { q01_1.x, q01_1.z, q23_1.x, q23_1.z };
            uint32_t qh1[4] = { q01_1.y, q01_1.w, q23_1.y, q23_1.w };

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0_0, mn0_0, sc1_0, mn1_0;
                get_scale_min_k4_u32(c, hdr0.y, hdr0.z, hdr0.w, sc0_0, mn0_0, sc1_0, mn1_0);
                uint8_t sc0_1, mn0_1, sc1_1, mn1_1;
                get_scale_min_k4_u32(c, hdr1.y, hdr1.z, hdr1.w, sc0_1, mn0_1, sc1_1, mn1_1);

                {
                    int sub = 2 * c;
                    uint32_t ax0 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[tid4];
                    uint32_t ax1 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[tid4];
                    uint32_t ax2 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[4 + tid4];
                    uint32_t ax3 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[4 + tid4];
                    uint32_t dsu0 = s_X[gid][sub].ds, dsu8 = s_X[gid + 8][sub].ds;
                    float2 ds0 = __half22float2(*reinterpret_cast<const __half2*>(&dsu0));
                    float2 ds8 = __half22float2(*reinterpret_cast<const __half2*>(&dsu8));

                    {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, ql0[c] & 0x0F0F0F0Fu, qh0[c] & 0x0F0F0F0Fu);
                        float dw = dm0.x * float(sc0_0), mw = dm0.y * float(mn0_0);
                        float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                        float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                        a0_0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, a0_0));
                        a1_0 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, a1_0));
                        a2_0 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, a2_0));
                        a3_0 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, a3_0));
                    }
                    if (has_t1) {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, ql1[c] & 0x0F0F0F0Fu, qh1[c] & 0x0F0F0F0Fu);
                        float dw = dm1.x * float(sc0_1), mw = dm1.y * float(mn0_1);
                        float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                        float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                        a0_1 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, a0_1));
                        a1_1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, a1_1));
                        a2_1 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, a2_1));
                        a3_1 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, a3_1));
                    }
                }
                {
                    int sub = 2 * c + 1;
                    uint32_t ax0 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[tid4];
                    uint32_t ax1 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[tid4];
                    uint32_t ax2 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[4 + tid4];
                    uint32_t ax3 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[4 + tid4];
                    uint32_t dsu0 = s_X[gid][sub].ds, dsu8 = s_X[gid + 8][sub].ds;
                    float2 ds0 = __half22float2(*reinterpret_cast<const __half2*>(&dsu0));
                    float2 ds8 = __half22float2(*reinterpret_cast<const __half2*>(&dsu8));

                    {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, (ql0[c] >> 4) & 0x0F0F0F0Fu, (qh0[c] >> 4) & 0x0F0F0F0Fu);
                        float dw = dm0.x * float(sc1_0), mw = dm0.y * float(mn1_0);
                        float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                        float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                        a0_0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, a0_0));
                        a1_0 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, a1_0));
                        a2_0 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, a2_0));
                        a3_0 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, a3_0));
                    }
                    if (has_t1) {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, (ql1[c] >> 4) & 0x0F0F0F0Fu, (qh1[c] >> 4) & 0x0F0F0F0Fu);
                        float dw = dm1.x * float(sc1_1), mw = dm1.y * float(mn1_1);
                        float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                        float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                        a0_1 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, a0_1));
                        a1_1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, a1_1));
                        a2_1 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, a2_1));
                        a3_1 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, a3_1));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!has_t0) return;
    int r0 = gid, r8 = gid + 8;
    if (r0 < M_actual) {
        if (n_base0 + col0 < N) Y[(size_t)r0 * N + n_base0 + col0] = __float2half(a0_0);
        if (n_base0 + col1 < N) Y[(size_t)r0 * N + n_base0 + col1] = __float2half(a1_0);
        if (has_t1) {
            if (n_base1 + col0 < N) Y[(size_t)r0 * N + n_base1 + col0] = __float2half(a0_1);
            if (n_base1 + col1 < N) Y[(size_t)r0 * N + n_base1 + col1] = __float2half(a1_1);
        }
    }
    if (r8 < M_actual) {
        if (n_base0 + col0 < N) Y[(size_t)r8 * N + n_base0 + col0] = __float2half(a2_0);
        if (n_base0 + col1 < N) Y[(size_t)r8 * N + n_base0 + col1] = __float2half(a3_0);
        if (has_t1) {
            if (n_base1 + col0 < N) Y[(size_t)r8 * N + n_base1 + col0] = __float2half(a2_1);
            if (n_base1 + col1 < N) Y[(size_t)r8 * N + n_base1 + col1] = __float2half(a3_1);
        }
    }
}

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
) {
    if (M == 1) {
        launch_quantize_q8_1(d_in, d_in_q8, 1, K, stream);
        int blocks = ((N / 8) + 7) / 8;
        q4k_soa_gemv_m1_kernel<<<blocks, 256, 0, stream>>>(d_in_q8, W.qs, W.hdr, d_out, N, K);
    } else if (M <= 16) {
        launch_quantize_q8_1(d_in, d_in_q8, M, K, stream);
        int blocks = (N + 63) / 64;
        q4k_soa_mma_m16_kernel<<<blocks, 128, 0, stream>>>(d_in_q8, W.qs, W.hdr, d_out, N, K, M);
    } else if (M >= 64 && (M % 16) == 0 && (N % 16) == 0 && (K % 16) == 0 && cublas_lt && d_fp8_scales) {
        // Carve d_scratch_f16 (132.9 MB) into W_fp8 (68 MB) + X_fp8 (28 MB) + Lt workspace (32 MB)
        uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_f16);
        uint8_t* d_W_fp8 = base;
        uint8_t* d_X_fp8 = base + (68ull << 20);
        void*    d_work  = base + (96ull << 20);
        size_t   work_sz = (32ull << 20);

        int n_blocks = K / QK_K;
        size_t total_tiles = (size_t)(N / 8) * n_blocks;
        int blocks = (int)((total_tiles + 7) / 8);
        dequant_q4k_soa_to_fp8_kernel<<<blocks, 256, 0, stream>>>(
            W.qs, W.hdr, d_W_fp8, d_fp8_scales, W.fp8_scale, N, n_blocks);
        quantize_f16_to_fp8_tensor(d_in, d_X_fp8, d_fp8_scales + 1, M, K, stream);
        run_fp8_cublaslt_gemm(cublas_lt, d_W_fp8, d_X_fp8, d_out,
                              d_fp8_scales, d_fp8_scales + 1, d_work, work_sz, M, N, K, stream);
    } else {
        int n_blocks = K / QK_K;
        size_t total_tiles = (size_t)(N / 8) * n_blocks;
        int blocks = (int)((total_tiles + 7) / 8);
        dequant_q4k_soa_to_f16_kernel<<<blocks, 256, 0, stream>>>(W.qs, W.hdr, d_scratch_f16, N, n_blocks);

        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_scratch_f16, CUDA_R_16F, K,
            d_in,          CUDA_R_16F, K,
            &beta,
            d_out,         CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
}

// ============================================================================
// 4. Fused SwiGLU Q4_K N8-Native Linear (M=1 fused, M=2..16 2xN8 MMA + silu_mul)
// ============================================================================

__global__ void q4k_soa_swiglu_m1_kernel(
    const block_q8_1* __restrict__ X,
    const uint4* __restrict__ qs_gate,
    const uint4* __restrict__ hdr_gate,
    const uint4* __restrict__ qs_up,
    const uint4* __restrict__ hdr_up,
    half* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;
    const int tid4    = lane & 3;
    const int n8_idx  = blockIdx.x * 8 + warp_id;
    const int row     = n8_idx * 8 + gid;
    if (n8_idx * 8 >= N) return;

    const int n_blocks = K / QK_K;
    const uint4* qg_base = qs_gate  + (size_t)n8_idx * n_blocks * 64;
    const uint4* hg_base = hdr_gate + (size_t)n8_idx * n_blocks * 8;
    const uint4* qu_base = qs_up    + (size_t)n8_idx * n_blocks * 64;
    const uint4* hu_base = hdr_up   + (size_t)n8_idx * n_blocks * 8;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint4 qg01 = __ldg(&qg_base[b * 64 + lane]);
        const uint4 qg23 = __ldg(&qg_base[b * 64 + 32 + lane]);
        const uint4 hg   = __ldg(&hg_base[b * 8 + gid]);
        const uint4 qu01 = __ldg(&qu_base[b * 64 + lane]);
        const uint4 qu23 = __ldg(&qu_base[b * 64 + 32 + lane]);
        const uint4 hu   = __ldg(&hu_base[b * 8 + gid]);

        float2 dmg = __half22float2(*reinterpret_cast<const __half2*>(&hg.x));
        float2 dmu = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));

        uint32_t qgl[4] = { qg01.x, qg01.z, qg23.x, qg23.z };
        uint32_t qgh[4] = { qg01.y, qg01.w, qg23.y, qg23.w };
        uint32_t qul[4] = { qu01.x, qu01.z, qu23.x, qu23.z };
        uint32_t quh[4] = { qu01.y, qu01.w, qu23.y, qu23.w };

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const block_q8_1& x_lo = X[b * 8 + 2 * c];
            const block_q8_1& x_hi = X[b * 8 + 2 * c + 1];
            int xl0 = __ldg(reinterpret_cast<const int*>(x_lo.qs) + tid4);
            int xl1 = __ldg(reinterpret_cast<const int*>(x_lo.qs) + 4 + tid4);
            int xh0 = __ldg(reinterpret_cast<const int*>(x_hi.qs) + tid4);
            int xh1 = __ldg(reinterpret_cast<const int*>(x_hi.qs) + 4 + tid4);
            uint32_t dsu_lo = __ldg(&x_lo.ds);
            uint32_t dsu_hi = __ldg(&x_hi.ds);
            float2 ds_lo = __half22float2(*reinterpret_cast<const __half2*>(&dsu_lo));
            float2 ds_hi = __half22float2(*reinterpret_cast<const __half2*>(&dsu_hi));

            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4_u32(c, hg.y, hg.z, hg.w, sc0, mn0, sc1, mn1);
            int dlo = __dp4a((int)(qgl[c] & 0x0F0F0F0Fu), xl0, 0);
            dlo     = __dp4a((int)(qgh[c] & 0x0F0F0F0Fu), xl1, dlo);
            int dhi = __dp4a((int)((qgl[c] >> 4) & 0x0F0F0F0Fu), xh0, 0);
            dhi     = __dp4a((int)((qgh[c] >> 4) & 0x0F0F0F0Fu), xh1, dhi);
            float tg = dmg.x * (float(sc0) * ds_lo.x * float(dlo) + float(sc1) * ds_hi.x * float(dhi));
            if (tid4 == 0) tg -= dmg.y * (float(mn0) * ds_lo.y + float(mn1) * ds_hi.y);
            acc_g += tg;

            get_scale_min_k4_u32(c, hu.y, hu.z, hu.w, sc0, mn0, sc1, mn1);
            dlo = __dp4a((int)(qul[c] & 0x0F0F0F0Fu), xl0, 0);
            dlo = __dp4a((int)(quh[c] & 0x0F0F0F0Fu), xl1, dlo);
            dhi = __dp4a((int)((qul[c] >> 4) & 0x0F0F0F0Fu), xh0, 0);
            dhi = __dp4a((int)((quh[c] >> 4) & 0x0F0F0F0Fu), xh1, dhi);
            float tu = dmu.x * (float(sc0) * ds_lo.x * float(dlo) + float(sc1) * ds_hi.x * float(dhi));
            if (tid4 == 0) tu -= dmu.y * (float(mn0) * ds_lo.y + float(mn1) * ds_hi.y);
            acc_u += tu;
        }
    }

    acc_g += __shfl_down_sync(0xffffffff, acc_g, 2);
    acc_g += __shfl_down_sync(0xffffffff, acc_g, 1);
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 2);
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 1);
    if (tid4 == 0 && row < N) {
        float silu_g = acc_g / (1.0f + expf(-acc_g));
        Y[row] = __float2half(silu_g * acc_u);
    }
}

__global__ void silu_mul_kernel(const half* __restrict__ gate, const half* __restrict__ up, half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

// Fused M=2..16 SwiGLU 2xN8 MMA Tensor Core kernel!
// Reads s_X ONCE per (W_gate, W_up) pair, computes silu(gate) * up in registers, writes Y directly!
// Eliminates d_gate_buf & d_up_buf global memory round-trips + 52 silu_mul kernel launches!
__global__ void q4k_n8_swiglu_mma_m16_kernel(
    const block_q8_1* __restrict__ X,
    const uint4* __restrict__ qs_gate,
    const uint4* __restrict__ hdr_gate,
    const uint4* __restrict__ qs_up,
    const uint4* __restrict__ hdr_up,
    half* __restrict__ Y,
    int N,
    int K,
    int M_actual
) {
    const int warp_id = threadIdx.x >> 5;   // 0..3
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;          // 0..7
    const int tid4    = lane & 3;           // 0..3
    const int n8_idx  = blockIdx.x * 4 + warp_id;
    const int n_base  = n8_idx * 8;
    const bool has_t  = (n_base < N);

    const int n_blocks = K / QK_K;
    const int x_stride = K / 32;

    __shared__ block_q8_1 s_X[16][8];

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const int col0 = tid4 * 2;
    const int col1 = tid4 * 2 + 1;

    const uint4* qg_b = qs_gate  + (size_t)n8_idx * n_blocks * 64;
    const uint4* hg_b = hdr_gate + (size_t)n8_idx * n_blocks * 8;
    const uint4* qu_b = qs_up    + (size_t)n8_idx * n_blocks * 64;
    const uint4* hu_b = hdr_up   + (size_t)n8_idx * n_blocks * 8;

    for (int b = 0; b < n_blocks; ++b) {
        int m_ld = threadIdx.x >> 3;
        int s_ld = threadIdx.x & 7;
        if (m_ld < M_actual) {
            s_X[m_ld][s_ld] = X[m_ld * x_stride + b * 8 + s_ld];
        } else {
            s_X[m_ld][s_ld].ds = 0;
            *reinterpret_cast<int4*>(&s_X[m_ld][s_ld].qs[0])  = make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(&s_X[m_ld][s_ld].qs[16]) = make_int4(0,0,0,0);
        }

        // FOUR 512-byte LDG.128 loads in flight (Gate + Up)!
        uint4 qg01 = make_uint4(0,0,0,0), qg23 = make_uint4(0,0,0,0), hg = make_uint4(0,0,0,0);
        uint4 qu01 = make_uint4(0,0,0,0), qu23 = make_uint4(0,0,0,0), hu = make_uint4(0,0,0,0);
        if (has_t) {
            qg01 = __ldg(&qg_b[b * 64 + lane]);
            qg23 = __ldg(&qg_b[b * 64 + 32 + lane]);
            hg   = __ldg(&hg_b[b * 8 + gid]);

            qu01 = __ldg(&qu_b[b * 64 + lane]);
            qu23 = __ldg(&qu_b[b * 64 + 32 + lane]);
            hu   = __ldg(&hu_b[b * 8 + gid]);
        }
        __syncthreads();

        if (has_t) {
            float2 dmg = __half22float2(*reinterpret_cast<const __half2*>(&hg.x));
            float2 dmu = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));

            uint32_t qgl[4] = { qg01.x, qg01.z, qg23.x, qg23.z };
            uint32_t qgh[4] = { qg01.y, qg01.w, qg23.y, qg23.w };
            uint32_t qul[4] = { qu01.x, qu01.z, qu23.x, qu23.z };
            uint32_t quh[4] = { qu01.y, qu01.w, qu23.y, qu23.w };

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0_g, mn0_g, sc1_g, mn1_g;
                get_scale_min_k4_u32(c, hg.y, hg.z, hg.w, sc0_g, mn0_g, sc1_g, mn1_g);
                uint8_t sc0_u, mn0_u, sc1_u, mn1_u;
                get_scale_min_k4_u32(c, hu.y, hu.z, hu.w, sc0_u, mn0_u, sc1_u, mn1_u);

                {
                    int sub = 2 * c;
                    uint32_t ax0 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[tid4];
                    uint32_t ax1 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[tid4];
                    uint32_t ax2 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[4 + tid4];
                    uint32_t ax3 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[4 + tid4];
                    uint32_t dsu0 = s_X[gid][sub].ds, dsu8 = s_X[gid + 8][sub].ds;
                    float2 ds0 = __half22float2(*reinterpret_cast<const __half2*>(&dsu0));
                    float2 ds8 = __half22float2(*reinterpret_cast<const __half2*>(&dsu8));

                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, qgl[c] & 0x0F0F0F0Fu, qgh[c] & 0x0F0F0F0Fu);
                    float dw = dmg.x * float(sc0_g), mw = dmg.y * float(mn0_g);
                    float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                    float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                    g0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, g0));
                    g1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, g1));
                    g2 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, g2));
                    g3 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, g3));

                    mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, qul[c] & 0x0F0F0F0Fu, quh[c] & 0x0F0F0F0Fu);
                    dw = dmu.x * float(sc0_u); mw = dmu.y * float(mn0_u);
                    dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4); dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                    mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4); mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                    u0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, u0));
                    u1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, u1));
                    u2 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, u2));
                    u3 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, u3));
                }
                {
                    int sub = 2 * c + 1;
                    uint32_t ax0 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[tid4];
                    uint32_t ax1 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[tid4];
                    uint32_t ax2 = reinterpret_cast<const uint32_t*>(s_X[gid    ][sub].qs)[4 + tid4];
                    uint32_t ax3 = reinterpret_cast<const uint32_t*>(s_X[gid + 8][sub].qs)[4 + tid4];
                    uint32_t dsu0 = s_X[gid][sub].ds, dsu8 = s_X[gid + 8][sub].ds;
                    float2 ds0 = __half22float2(*reinterpret_cast<const __half2*>(&dsu0));
                    float2 ds8 = __half22float2(*reinterpret_cast<const __half2*>(&dsu8));

                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, (qgl[c] >> 4) & 0x0F0F0F0Fu, (qgh[c] >> 4) & 0x0F0F0F0Fu);
                    float dw = dmg.x * float(sc1_g), mw = dmg.y * float(mn1_g);
                    float dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4), dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                    float mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4), mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                    g0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, g0));
                    g1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, g1));
                    g2 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, g2));
                    g3 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, g3));

                    mma_m16n8k32_s8(d0, d1, d2, d3, ax0, ax1, ax2, ax3, (qul[c] >> 4) & 0x0F0F0F0Fu, (quh[c] >> 4) & 0x0F0F0F0Fu);
                    dw = dmu.x * float(sc1_u); mw = dmu.y * float(mn1_u);
                    dwc0 = __shfl_sync(0xffffffff, dw, col0 * 4); dwc1 = __shfl_sync(0xffffffff, dw, col1 * 4);
                    mwc0 = __shfl_sync(0xffffffff, mw, col0 * 4); mwc1 = __shfl_sync(0xffffffff, mw, col1 * 4);
                    u0 = fmaf(dwc0 * ds0.x, float(d0), fmaf(-mwc0, ds0.y, u0));
                    u1 = fmaf(dwc1 * ds0.x, float(d1), fmaf(-mwc1, ds0.y, u1));
                    u2 = fmaf(dwc0 * ds8.x, float(d2), fmaf(-mwc0, ds8.y, u2));
                    u3 = fmaf(dwc1 * ds8.x, float(d3), fmaf(-mwc1, ds8.y, u3));
                }
            }
        }
        __syncthreads();
    }

    if (!has_t) return;
    int r0 = gid, r8 = gid + 8;
    int c0 = n_base + col0, c1 = n_base + col1;
    if (r0 < M_actual) {
        if (c0 < N) Y[(size_t)r0 * N + c0] = __float2half((g0 / (1.0f + expf(-g0))) * u0);
        if (c1 < N) Y[(size_t)r0 * N + c1] = __float2half((g1 / (1.0f + expf(-g1))) * u1);
    }
    if (r8 < M_actual) {
        if (c0 < N) Y[(size_t)r8 * N + c0] = __float2half((g2 / (1.0f + expf(-g2))) * u2);
        if (c1 < N) Y[(size_t)r8 * N + c1] = __float2half((g3 / (1.0f + expf(-g3))) * u3);
    }
}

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
) {
    if (M == 1) {
        launch_quantize_q8_1(d_in, d_in_q8, 1, K, stream);
        int blocks = ((N / 8) + 7) / 8;
        q4k_soa_swiglu_m1_kernel<<<blocks, 256, 0, stream>>>(
            d_in_q8, W_gate.qs, W_gate.hdr, W_up.qs, W_up.hdr, d_out, N, K);
    } else if (M <= 16) {
        launch_quantize_q8_1(d_in, d_in_q8, M, K, stream);
        int blocks = (N + 31) / 32;
        q4k_n8_swiglu_mma_m16_kernel<<<blocks, 128, 0, stream>>>(
            d_in_q8, W_gate.qs, W_gate.hdr, W_up.qs, W_up.hdr, d_out, N, K, M);
    } else if (M >= 64 && (M % 16) == 0 && (N % 16) == 0 && (K % 16) == 0 && cublas_lt && d_fp8_scales) {
        // Quantize X once, reuse for both W_gate and W_up!
        uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_f16);
        uint8_t* d_W_fp8 = base;
        uint8_t* d_X_fp8 = base + (68ull << 20);
        void*    d_work  = base + (96ull << 20);
        size_t   work_sz = (32ull << 20);

        quantize_f16_to_fp8_tensor(d_in, d_X_fp8, d_fp8_scales + 1, M, K, stream);

        int n_blocks = K / QK_K;
        size_t total_tiles = (size_t)(N / 8) * n_blocks;
        int blocks = (int)((total_tiles + 7) / 8);

        dequant_q4k_soa_to_fp8_kernel<<<blocks, 256, 0, stream>>>(
            W_gate.qs, W_gate.hdr, d_W_fp8, d_fp8_scales, W_gate.fp8_scale, N, n_blocks);
        run_fp8_cublaslt_gemm(cublas_lt, d_W_fp8, d_X_fp8, d_gate_buf,
                              d_fp8_scales, d_fp8_scales + 1, d_work, work_sz, M, N, K, stream);

        dequant_q4k_soa_to_fp8_kernel<<<blocks, 256, 0, stream>>>(
            W_up.qs, W_up.hdr, d_W_fp8, d_fp8_scales, W_up.fp8_scale, N, n_blocks);
        run_fp8_cublaslt_gemm(cublas_lt, d_W_fp8, d_X_fp8, d_up_buf,
                              d_fp8_scales, d_fp8_scales + 1, d_work, work_sz, M, N, K, stream);

        size_t total = (size_t)M * N;
        int sblocks = (int)((total + 255) / 256);
        silu_mul_kernel<<<sblocks, 256, 0, stream>>>(d_gate_buf, d_up_buf, d_out, total);
    } else {
        launch_q4k_linear(d_in, d_in_q8, W_gate, d_gate_buf, d_scratch_f16, cublas, cublas_lt, d_fp8_scales, M, N, K, stream);
        launch_q4k_linear(d_in, d_in_q8, W_up,   d_up_buf,   d_scratch_f16, cublas, cublas_lt, d_fp8_scales, M, N, K, stream);
        size_t total = (size_t)M * N;
        int blocks = (int)((total + 255) / 256);
        silu_mul_kernel<<<blocks, 256, 0, stream>>>(d_gate_buf, d_up_buf, d_out, total);
    }
}

// ============================================================================
// 5. Fused QK-Norm + RoPE (LLAMA_ROPE_TYPE_NORM) + KV Cache Write
// ============================================================================

__global__ void qk_norm_rope_kv_kernel(
    half* __restrict__ qkv_gate, // [M, tp_qkv_gate_dim]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const int* __restrict__ d_pos,
    int M,
    int kv_capacity,
    bool is_swa,
    int tp_kv_heads
) {
    // Grid: (M, tp_q_heads + tp_kv_heads) = (M, 17) for TP=2, (M, 34) for TP=1
    // Block: 64 threads (handles 64 pairs = 128 dims! 2 warps!)
    int m = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    int pos = d_pos[0] + m;

    const int tp_q_heads = tp_kv_heads * 16;
    const int tp_q_dim   = tp_q_heads * HEAD_DIM;
    const int tp_kv_dim  = tp_kv_heads * HEAD_DIM;
    const int tp_qkv_gate_dim = 2 * tp_q_dim + 2 * tp_kv_dim;

    half* row = qkv_gate + (size_t)m * tp_qkv_gate_dim;
    bool is_q = (h < tp_q_heads);
    int kh = is_q ? 0 : (h - tp_q_heads);

    half* vec = is_q ? (row + h * HEAD_DIM) : (row + tp_q_dim + kh * HEAD_DIM);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float v0 = __half2float(vec[2 * tid]);
    float v1 = __half2float(vec[2 * tid + 1]);
    float sq = v0 * v0 + v1 * v1;

    // Reduce across 64 threads (2 warps)
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / float(HEAD_DIM) + RMS_EPS);

    v0 = v0 * inv_rms * nw[2 * tid];
    v1 = v1 * inv_rms * nw[2 * tid + 1];

    // Muse Glimmer 1.5: SWA layers use RoPE (LLAMA_ROPE_TYPE_NORM); Global layers are NoPE (NO RoPE)!
    float r0 = v0, r1 = v1;
    if (is_swa) {
        float freq = powf(ROPE_BASE, -float(2 * tid) / float(HEAD_DIM));
        float angle = float(pos) * freq;
        float c_val, s_val;
        sincosf(angle, &s_val, &c_val);
        r0 = v0 * c_val - v1 * s_val;
        r1 = v0 * s_val + v1 * c_val;
    }

    if (is_q) {
        vec[2 * tid]     = __float2half(r0);
        vec[2 * tid + 1] = __float2half(r1);
    } else if (is_swa) {
        int slot = pos % kv_capacity;
        half* kc = k_cache + ((size_t)kh * kv_capacity + slot) * HEAD_DIM;
        half* vc = v_cache + ((size_t)kh * kv_capacity + slot) * HEAD_DIM;
        kc[2 * tid]     = __float2half(r0);
        kc[2 * tid + 1] = __float2half(r1);

        half* v_src = row + tp_q_dim + tp_kv_dim + kh * HEAD_DIM;
        vc[2 * tid]     = v_src[2 * tid];
        vc[2 * tid + 1] = v_src[2 * tid + 1];
    } else {
        // Global layer: quantize K and V into KVBlockQ4 (4 groups of 32 dims = 16 threads/group)
        int g = tid >> 4;       // 0..3
        int sub_tid = tid & 15; // 0..15

        float km = fmaxf(fabsf(r0), fabsf(r1));
        km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, 8));
        km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, 4));
        km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, 2));
        km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, 1));
        float k_scale = km * (1.0f / 7.0f);
        float k_inv   = (km > 0.0f) ? (7.0f / km) : 0.0f;
        int kq0 = max(-7, min(7, __float2int_rn(r0 * k_inv))) + 8;
        int kq1 = max(-7, min(7, __float2int_rn(r1 * k_inv))) + 8;

        KVBlockQ4* kb = reinterpret_cast<KVBlockQ4*>(k_cache) + (size_t)kh * kv_capacity + (size_t)pos;
        if (sub_tid == 0) kb->d[g] = __half_as_ushort(__float2half(k_scale));
        kb->qs[tid] = (uint8_t)((kq0 & 0xF) | ((kq1 & 0xF) << 4));

        half* v_src = row + tp_q_dim + tp_kv_dim + kh * HEAD_DIM;
        float vv0 = __half2float(v_src[2 * tid]);
        float vv1 = __half2float(v_src[2 * tid + 1]);
        float vm = fmaxf(fabsf(vv0), fabsf(vv1));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, 8));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, 4));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, 2));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, 1));
        float v_scale = vm * (1.0f / 7.0f);
        float v_inv   = (vm > 0.0f) ? (7.0f / vm) : 0.0f;
        int vq0 = max(-7, min(7, __float2int_rn(vv0 * v_inv))) + 8;
        int vq1 = max(-7, min(7, __float2int_rn(vv1 * v_inv))) + 8;

        KVBlockQ4* vb = reinterpret_cast<KVBlockQ4*>(v_cache) + (size_t)kh * kv_capacity + (size_t)pos;
        if (sub_tid == 0) vb->d[g] = __half_as_ushort(__float2half(v_scale));
        vb->qs[tid] = (uint8_t)((vq0 & 0xF) | ((vq1 & 0xF) << 4));
    }
}

void launch_qk_norm_rope_kv(
    half* d_qkv_gate,
    const float* d_q_norm,
    const float* d_k_norm,
    half* d_k_cache,
    half* d_v_cache,
    const int* d_pos,
    int M,
    int kv_capacity,
    bool is_swa,
    cudaStream_t stream,
    int tp_kv_heads
) {
    dim3 grid(M, tp_kv_heads * 17);
    qk_norm_rope_kv_kernel<<<grid, 64, 0, stream>>>(
        d_qkv_gate, d_q_norm, d_k_norm, d_k_cache, d_v_cache, d_pos, M, kv_capacity, is_swa, tp_kv_heads);
}

// ============================================================================
// 6. Fused Causal Attention (GQA 16:1, SWA/Global) + Sigmoid Attention Gate
// ============================================================================

__global__ void gated_attention_kernel(
    const half* __restrict__ qkv_gate, // [M, TP_QKV_GATE_DIM]
    const half* __restrict__ k_cache,  // [kv_capacity, HEAD_DIM]
    const half* __restrict__ v_cache,  // [kv_capacity, HEAD_DIM]
    half* __restrict__ attn_out,       // [M, TP_Q_DIM]
    const int* __restrict__ d_pos,
    int M,
    int kv_capacity,
    bool is_swa
) {
    // Grid: (M, TP_Q_HEADS) = (M, 16)
    // Block: 128 threads (4 warps).
    // Each thread holds 1 dimension d = threadIdx.x (0..127) of Q and O!
    // Actually: 1 warp = 32 threads, 4 dims per thread is MUCH faster for dot-product reduction!
    // Let's use 128 threads = 4 warps, where each warp processes stride-4 tokens of K/V,
    // and then we combine the 4 warps' online-softmax accumulators in shared memory!
    int m = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;  // 0..31

    int cur_pos = d_pos[0] + m;
    int start_pos = is_swa ? max(0, cur_pos - SWA_WINDOW + 1) : 0;
    int end_pos = cur_pos + 1;

    const half* row = qkv_gate + (size_t)m * TP_QKV_GATE_DIM;
    const half* q_ptr = row + h * HEAD_DIM;
    const half* g_ptr = row + TP_Q_DIM + 2 * TP_KV_DIM + h * HEAD_DIM;

    const float scale = 1.0f / sqrtf(float(HEAD_DIM));

    // Each lane holds 4 elements of Q: lane*4 + 0..3
    float q0 = __half2float(q_ptr[lane * 4 + 0]) * scale;
    float q1 = __half2float(q_ptr[lane * 4 + 1]) * scale;
    float q2 = __half2float(q_ptr[lane * 4 + 2]) * scale;
    float q3 = __half2float(q_ptr[lane * 4 + 3]) * scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float max_s = -1e30f;
    float sum_e = 0.0f;

    for (int t = start_pos + wid; t < end_pos; t += 4) {
        int slot = is_swa ? (t % kv_capacity) : t;
        const half* kc = k_cache + (size_t)slot * HEAD_DIM;
        const half* vc = v_cache + (size_t)slot * HEAD_DIM;

        float dot = q0 * __half2float(__ldg(&kc[lane * 4 + 0]))
                  + q1 * __half2float(__ldg(&kc[lane * 4 + 1]))
                  + q2 * __half2float(__ldg(&kc[lane * 4 + 2]))
                  + q3 * __half2float(__ldg(&kc[lane * 4 + 3]));
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffff, dot, 0);

        float new_max = fmaxf(max_s, dot);
        float alpha = expf(max_s - new_max);
        float p = expf(dot - new_max);

        o0 = o0 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 0]));
        o1 = o1 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 1]));
        o2 = o2 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 2]));
        o3 = o3 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 3]));

        sum_e = sum_e * alpha + p;
        max_s = new_max;
    }

    // Merge 4 warps via shared memory
    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_o[4][HEAD_DIM];

    if (lane == 0) {
        s_max[wid] = max_s;
        s_sum[wid] = sum_e;
    }
    s_o[wid][lane * 4 + 0] = o0;
    s_o[wid][lane * 4 + 1] = o1;
    s_o[wid][lane * 4 + 2] = o2;
    s_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    // Thread tid (0..127) merges dimension tid across the 4 warps + applies sigmoid(gate)!
    float gmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float w0 = expf(s_max[0] - gmax);
    float w1 = expf(s_max[1] - gmax);
    float w2 = expf(s_max[2] - gmax);
    float w3 = expf(s_max[3] - gmax);
    float denom = s_sum[0] * w0 + s_sum[1] * w1 + s_sum[2] * w2 + s_sum[3] * w3;
    float merged = (s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3) / denom;

    // Fused sigmoid attention gate!
    float gv = __half2float(g_ptr[tid]);
    float sig = 1.0f / (1.0f + expf(-gv));

    attn_out[(size_t)m * TP_Q_DIM + h * HEAD_DIM + tid] = __float2half(merged * sig);
}

// GQA 16:1 Shared-KV Tiled Prefill Attention (for M > 16):
// Grid: (M) blocks, Block: 256 threads = 8 warps.
// Each warp handles 2 Q heads (8 * 2 = all 16 Q heads sharing the SAME 1 KV head!).
// Cooperatively loads tiles of 32 KV tokens into 16 KB shared memory -> 16x fewer KV VRAM reads!
__global__ void gated_attention_prefill_gqa16_kernel(
    const half* __restrict__ qkv_gate,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ attn_out,
    const int* __restrict__ d_pos,
    int M,
    int kv_capacity,
    bool is_swa
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    int cur_pos   = d_pos[0] + m;
    int start_pos = is_swa ? max(0, cur_pos - SWA_WINDOW + 1) : 0;
    int end_pos   = cur_pos + 1;

    const half* row = qkv_gate + (size_t)m * TP_QKV_GATE_DIM;
    const float scale = 1.0f / sqrtf(float(HEAD_DIM));

    int h0 = wid * 2;
    int h1 = wid * 2 + 1;
    const half* qp0 = row + h0 * HEAD_DIM;
    const half* qp1 = row + h1 * HEAD_DIM;

    float q0_0 = __half2float(qp0[lane * 4 + 0]) * scale;
    float q0_1 = __half2float(qp0[lane * 4 + 1]) * scale;
    float q0_2 = __half2float(qp0[lane * 4 + 2]) * scale;
    float q0_3 = __half2float(qp0[lane * 4 + 3]) * scale;

    float q1_0 = __half2float(qp1[lane * 4 + 0]) * scale;
    float q1_1 = __half2float(qp1[lane * 4 + 1]) * scale;
    float q1_2 = __half2float(qp1[lane * 4 + 2]) * scale;
    float q1_3 = __half2float(qp1[lane * 4 + 3]) * scale;

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float max0 = -1e30f, sum0 = 0.0f;
    float max1 = -1e30f, sum1 = 0.0f;

    __shared__ half s_K[32][HEAD_DIM]; // 8 KB
    __shared__ half s_V[32][HEAD_DIM]; // 8 KB

    for (int t_base = start_pos; t_base < end_pos; t_base += 32) {
        int tile_len = min(32, end_pos - t_base);
        // 256 threads load tile_len * 128 halfs using float4 (8 halfs/load = 16 loads per token)
        int total_f4 = tile_len * (HEAD_DIM / 8); // up to 512 float4s
        for (int idx = tid; idx < total_f4; idx += 256) {
            int ti = idx >> 4;   // 0..tile_len-1
            int ci = idx & 15;   // 0..15 (x8 halfs)
            int slot = is_swa ? ((t_base + ti) % kv_capacity) : (t_base + ti);
            reinterpret_cast<float4*>(s_K[ti])[ci] = __ldg(reinterpret_cast<const float4*>(k_cache + (size_t)slot * HEAD_DIM) + ci);
            reinterpret_cast<float4*>(s_V[ti])[ci] = __ldg(reinterpret_cast<const float4*>(v_cache + (size_t)slot * HEAD_DIM) + ci);
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            uint2 ku = *reinterpret_cast<const uint2*>(&s_K[ti][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&s_V[ti][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
            float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);

            float d0 = warp_reduce_sum(q0_0 * k0.x + q0_1 * k0.y + q0_2 * k1.x + q0_3 * k1.y);
            d0 = __shfl_sync(0xffffffff, d0, 0);
            float nm0 = fmaxf(max0, d0);
            float al0 = expf(max0 - nm0);
            float p0  = expf(d0 - nm0);
            o0_0 = o0_0 * al0 + p0 * v0.x; o0_1 = o0_1 * al0 + p0 * v0.y;
            o0_2 = o0_2 * al0 + p0 * v1.x; o0_3 = o0_3 * al0 + p0 * v1.y;
            sum0 = sum0 * al0 + p0;
            max0 = nm0;

            float d1 = warp_reduce_sum(q1_0 * k0.x + q1_1 * k0.y + q1_2 * k1.x + q1_3 * k1.y);
            d1 = __shfl_sync(0xffffffff, d1, 0);
            float nm1 = fmaxf(max1, d1);
            float al1 = expf(max1 - nm1);
            float p1  = expf(d1 - nm1);
            o1_0 = o1_0 * al1 + p1 * v0.x; o1_1 = o1_1 * al1 + p1 * v0.y;
            o1_2 = o1_2 * al1 + p1 * v1.x; o1_3 = o1_3 * al1 + p1 * v1.y;
            sum1 = sum1 * al1 + p1;
            max1 = nm1;
        }
        __syncthreads();
    }

    const half* gp0 = row + TP_Q_DIM + 2 * TP_KV_DIM + h0 * HEAD_DIM;
    const half* gp1 = row + TP_Q_DIM + 2 * TP_KV_DIM + h1 * HEAD_DIM;
    half* out0 = attn_out + (size_t)m * TP_Q_DIM + h0 * HEAD_DIM;
    half* out1 = attn_out + (size_t)m * TP_Q_DIM + h1 * HEAD_DIM;

    float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;
    auto write4 = [](half* dst, const half* gp, int base, float x0, float x1, float x2, float x3, float inv) {
        float g0 = __half2float(gp[base + 0]), g1 = __half2float(gp[base + 1]);
        float g2 = __half2float(gp[base + 2]), g3 = __half2float(gp[base + 3]);
        dst[base + 0] = __float2half(x0 * inv / (1.0f + expf(-g0)));
        dst[base + 1] = __float2half(x1 * inv / (1.0f + expf(-g1)));
        dst[base + 2] = __float2half(x2 * inv / (1.0f + expf(-g2)));
        dst[base + 3] = __float2half(x3 * inv / (1.0f + expf(-g3)));
    };
    write4(out0, gp0, lane * 4, o0_0, o0_1, o0_2, o0_3, inv0);
    write4(out1, gp1, lane * 4, o1_0, o1_1, o1_2, o1_3, inv1);
}

// ============================================================================
// 6b. Tensor-Core 2D-GEMM Prefill Attention (for M >= 64, TP_KV_HEADS == 1!)
// Since TP_KV_HEADS == 1 per GPU, all 16 Q heads attend to the SAME K/V cache!
// So Q@K^T and P@V are single large 2D FP16 Tensor Core GEMMs over [BQ*16, 128]!
// ============================================================================

__global__ void pack_q_init_attn_kernel(
    const half* __restrict__ qkv_gate,
    half* __restrict__ q_contig,
    float* __restrict__ o_acc,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    int q_off,
    int q_blk_m,
    int qkv_stride,
    int q_base_off
) {
    int r = blockIdx.x; // 0 .. q_blk_m * 16 - 1
    int tid = threadIdx.x; // 0..127
    int m = r >> 4;
    int h = r & 15;
    const half* src = qkv_gate + (size_t)(q_off + m) * qkv_stride + q_base_off + h * HEAD_DIM;
    half* dst = q_contig + (size_t)r * HEAD_DIM;
    dst[tid] = src[tid];
    o_acc[(size_t)r * HEAD_DIM + tid] = 0.0f;
    if (tid == 0) {
        row_max[r] = -1e30f;
        row_sum[r] = 0.0f;
    }
}

__global__ void gather_kv_tile_kernel(
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ k_tile,
    half* __restrict__ v_tile,
    int kv_pos,
    int kv_blk_len,
    int kv_capacity,
    bool is_swa
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (is_swa) {
        int total_f4 = kv_blk_len * (HEAD_DIM / 8); // 16 float4s per token
        if (idx >= total_f4) return;
        int ti = idx >> 4;
        int ci = idx & 15;
        int slot = (kv_pos + ti) % kv_capacity;
        reinterpret_cast<float4*>(k_tile + (size_t)ti * HEAD_DIM)[ci] =
            reinterpret_cast<const float4*>(k_cache + (size_t)slot * HEAD_DIM)[ci];
        reinterpret_cast<float4*>(v_tile + (size_t)ti * HEAD_DIM)[ci] =
            reinterpret_cast<const float4*>(v_cache + (size_t)slot * HEAD_DIM)[ci];
    } else {
        // Global layer: dequantize KVBlockQ4 -> FP16 (64 bytes = 64 half2s per token)
        int total_h2 = kv_blk_len * (HEAD_DIM / 2);
        if (idx >= total_h2) return;
        int ti = idx >> 6;  // token index in tile
        int bi = idx & 63;  // byte index 0..63 (pair of dims 2*bi, 2*bi+1)
        int g  = bi >> 4;   // group 0..3
        int slot = kv_pos + ti;
        const KVBlockQ4& kb = reinterpret_cast<const KVBlockQ4*>(k_cache)[slot];
        const KVBlockQ4& vb = reinterpret_cast<const KVBlockQ4*>(v_cache)[slot];
        float ks = fp16_bits_to_f32(kb.d[g]);
        float vs = fp16_bits_to_f32(vb.d[g]);
        uint8_t kq = kb.qs[bi];
        uint8_t vq = vb.qs[bi];
        reinterpret_cast<__half2*>(k_tile + (size_t)ti * HEAD_DIM)[bi] =
            __floats2half2_rn(float((kq & 0xF) - 8) * ks, float((kq >> 4) - 8) * ks);
        reinterpret_cast<__half2*>(v_tile + (size_t)ti * HEAD_DIM)[bi] =
            __floats2half2_rn(float((vq & 0xF) - 8) * vs, float((vq >> 4) - 8) * vs);
    }
}

__global__ void online_softmax_tile_kernel(
    half* __restrict__ s_tile, // [Q_rows, kv_blk_len]
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    float* __restrict__ tile_alpha,
    int host_pos,
    int q_off,
    int kv_pos,
    int kv_blk_len,
    bool is_swa
) {
    int r = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5, lid = tid & 31;

    int m_global = host_pos + q_off + (r >> 4);
    int k_lo = is_swa ? max(0, m_global - SWA_WINDOW + 1) : 0;
    int k_hi = m_global; // inclusive

    int valid_start = max(0, k_lo - kv_pos);
    int valid_end   = min(kv_blk_len, k_hi - kv_pos + 1); // exclusive

    half* s_row = s_tile + (size_t)r * kv_blk_len;

    if (valid_start >= valid_end) {
        for (int k = tid; k < kv_blk_len; k += 256) s_row[k] = __float2half(0.0f);
        if (tid == 0) tile_alpha[r] = 1.0f;
        return;
    }

    // 1. Find tile_max over [valid_start, valid_end)
    float local_max = -1e30f;
    for (int k = valid_start + tid; k < valid_end; k += 256) {
        local_max = fmaxf(local_max, __half2float(s_row[k]));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float s_red[8];
    if (lid == 0) s_red[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : -1e30f;
        v = warp_reduce_max(v);
        if (lid == 0) s_red[0] = v;
    }
    __syncthreads();
    float tile_max = s_red[0];

    float old_max = row_max[r];
    float new_max = fmaxf(old_max, tile_max);
    float alpha = (old_max > -1e20f) ? expf(old_max - new_max) : 0.0f;

    // 2. Mask + exp(s - new_max) -> P in-place, compute tile_sum
    float local_sum = 0.0f;
    for (int k = tid; k < kv_blk_len; k += 256) {
        if (k >= valid_start && k < valid_end) {
            float p = expf(__half2float(s_row[k]) - new_max);
            s_row[k] = __float2half(p);
            local_sum += p;
        } else {
            s_row[k] = __float2half(0.0f);
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lid == 0) s_red[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) {
            row_max[r] = new_max;
            row_sum[r] = row_sum[r] * alpha + v;
            tile_alpha[r] = alpha;
        }
    }
}

__global__ void accum_o_tile_kernel(
    float* __restrict__ o_acc,
    const half* __restrict__ o_tile,
    const float* __restrict__ tile_alpha,
    int Q_rows
) {
    int r = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (r >= Q_rows) return;
    size_t idx = (size_t)r * HEAD_DIM + d;
    o_acc[idx] = o_acc[idx] * tile_alpha[r] + __half2float(o_tile[idx]);
}

__global__ void finalize_gated_attn_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ row_sum,
    const half* __restrict__ qkv_gate,
    half* __restrict__ attn_out,
    int q_off,
    int q_blk_m,
    int qkv_stride,
    int g_base_off,
    int out_stride,
    int out_base_off
) {
    int r = blockIdx.x; // 0 .. q_blk_m * 16 - 1
    int d = threadIdx.x; // 0..127
    int m = r >> 4;
    int h = r & 15;
    float inv_sum = 1.0f / row_sum[r];
    float o = o_acc[(size_t)r * HEAD_DIM + d] * inv_sum;
    const half* g_ptr = qkv_gate + (size_t)(q_off + m) * qkv_stride + g_base_off + h * HEAD_DIM;
    float gv = __half2float(g_ptr[d]);
    float sig = 1.0f / (1.0f + expf(-gv));
    attn_out[(size_t)(q_off + m) * out_stride + out_base_off + h * HEAD_DIM + d] = __float2half(o * sig);
}

// ============================================================================
// 6c. CUDA-Graph-Friendly Split-KV GQA16 FlashDecoding (M = 1..63, 100K-ready!)
// Splits KV cache across num_splits blocks -> saturates all 36 SMs at 20K-100K!
// All 16 Q heads share 16KB s_K/s_V tiles (16x fewer KV reads) + tile-batched
// online softmax (32x fewer O rescalings)!
// ============================================================================

__global__ void gated_attention_splitkv_gqa16_kernel(
    const half* __restrict__ qkv_gate,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ o_part,   // [M, num_splits, TP_Q_HEADS, HEAD_DIM]
    float* __restrict__ m_part,   // [M, num_splits, TP_Q_HEADS]
    float* __restrict__ l_part,   // [M, num_splits, TP_Q_HEADS]
    const int* __restrict__ d_pos,
    int M,
    int kv_capacity,
    bool is_swa,
    int num_splits,
    int qkv_stride,
    int q_base_off
) {
    int m = blockIdx.x;
    int sp = blockIdx.y;
    if (m >= M) return;

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    int cur_pos   = d_pos[0] + m;
    int start_pos = is_swa ? max(0, cur_pos - SWA_WINDOW + 1) : 0;
    int end_pos   = cur_pos + 1;
    int total_kv  = end_pos - start_pos;

    int chunk = ((total_kv + num_splits - 1) / num_splits + 31) & ~31;
    int s_start = start_pos + sp * chunk;
    int s_end   = min(end_pos, s_start + chunk);

    int h0 = wid * 2;
    int h1 = wid * 2 + 1;
    size_t ml_base = ((size_t)m * num_splits + sp) * TP_Q_HEADS;
    size_t o_base  = ml_base * HEAD_DIM;

    if (s_start >= s_end) {
        if (lane == 0) {
            m_part[ml_base + h0] = -1e30f; l_part[ml_base + h0] = 0.0f;
            m_part[ml_base + h1] = -1e30f; l_part[ml_base + h1] = 0.0f;
        }
        return;
    }

    const half* row = qkv_gate + (size_t)m * qkv_stride + q_base_off;
    const float scale = 1.0f / sqrtf(float(HEAD_DIM));
    const half* qp0 = row + h0 * HEAD_DIM;
    const half* qp1 = row + h1 * HEAD_DIM;

    float q0_0 = __half2float(qp0[lane * 4 + 0]) * scale;
    float q0_1 = __half2float(qp0[lane * 4 + 1]) * scale;
    float q0_2 = __half2float(qp0[lane * 4 + 2]) * scale;
    float q0_3 = __half2float(qp0[lane * 4 + 3]) * scale;

    float q1_0 = __half2float(qp1[lane * 4 + 0]) * scale;
    float q1_1 = __half2float(qp1[lane * 4 + 1]) * scale;
    float q1_2 = __half2float(qp1[lane * 4 + 2]) * scale;
    float q1_3 = __half2float(qp1[lane * 4 + 3]) * scale;

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float max0 = -1e30f, sum0 = 0.0f;
    float max1 = -1e30f, sum1 = 0.0f;

    __shared__ half  s_K[32][HEAD_DIM];  // 8 KB
    __shared__ half  s_V[32][HEAD_DIM];  // 8 KB
    __shared__ float s_S[8][2][32];      // 2 KB (scores for 32-token tile)

    for (int t_base = s_start; t_base < s_end; t_base += 32) {
        int tile_len = min(32, s_end - t_base);
        if (is_swa) {
            int total_f4 = tile_len * (HEAD_DIM / 8);
            for (int idx = tid; idx < total_f4; idx += 256) {
                int ti = idx >> 4;
                int ci = idx & 15;
                int slot = (t_base + ti) % kv_capacity;
                reinterpret_cast<float4*>(s_K[ti])[ci] = __ldg(reinterpret_cast<const float4*>(k_cache + (size_t)slot * HEAD_DIM) + ci);
                reinterpret_cast<float4*>(s_V[ti])[ci] = __ldg(reinterpret_cast<const float4*>(v_cache + (size_t)slot * HEAD_DIM) + ci);
            }
        } else {
            int total_h2 = tile_len * (HEAD_DIM / 2);
            const KVBlockQ4* kc_q4 = reinterpret_cast<const KVBlockQ4*>(k_cache);
            const KVBlockQ4* vc_q4 = reinterpret_cast<const KVBlockQ4*>(v_cache);
            for (int idx = tid; idx < total_h2; idx += 256) {
                int ti = idx >> 6;
                int bi = idx & 63;
                int g  = bi >> 4;
                int slot = t_base + ti;
                const KVBlockQ4& kb = kc_q4[slot];
                const KVBlockQ4& vb = vc_q4[slot];
                float ks = fp16_bits_to_f32(__ldg(&kb.d[g]));
                float vs = fp16_bits_to_f32(__ldg(&vb.d[g]));
                uint8_t kq = __ldg(&kb.qs[bi]);
                uint8_t vq = __ldg(&vb.qs[bi]);
                reinterpret_cast<__half2*>(s_K[ti])[bi] =
                    __floats2half2_rn(float((kq & 0xF) - 8) * ks, float((kq >> 4) - 8) * ks);
                reinterpret_cast<__half2*>(s_V[ti])[bi] =
                    __floats2half2_rn(float((vq & 0xF) - 8) * vs, float((vq >> 4) - 8) * vs);
            }
        }
        __syncthreads();

        // Pass 1: compute 32 dot products and tile max (ZERO expf!)
        float tmax0 = -1e30f, tmax1 = -1e30f;
        for (int ti = 0; ti < tile_len; ++ti) {
            uint2 ku = *reinterpret_cast<const uint2*>(&s_K[ti][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);

            float d0 = warp_reduce_sum(q0_0 * k0.x + q0_1 * k0.y + q0_2 * k1.x + q0_3 * k1.y);
            float d1 = warp_reduce_sum(q1_0 * k0.x + q1_1 * k0.y + q1_2 * k1.x + q1_3 * k1.y);
            if (lane == 0) {
                s_S[wid][0][ti] = d0;
                s_S[wid][1][ti] = d1;
                tmax0 = fmaxf(tmax0, d0);
                tmax1 = fmaxf(tmax1, d1);
            }
        }
        tmax0 = __shfl_sync(0xffffffff, tmax0, 0);
        tmax1 = __shfl_sync(0xffffffff, tmax1, 0);

        // Rescale O ONCE per 32-token tile!
        float nm0 = fmaxf(max0, tmax0);
        float al0 = (max0 > -1e20f) ? __expf(max0 - nm0) : 0.0f;
        o0_0 *= al0; o0_1 *= al0; o0_2 *= al0; o0_3 *= al0;
        sum0 *= al0;
        max0 = nm0;

        float nm1 = fmaxf(max1, tmax1);
        float al1 = (max1 > -1e20f) ? __expf(max1 - nm1) : 0.0f;
        o1_0 *= al1; o1_1 *= al1; o1_2 *= al1; o1_3 *= al1;
        sum1 *= al1;
        max1 = nm1;

        // Pass 2: accumulate P @ V over tile
        for (int ti = 0; ti < tile_len; ++ti) {
            uint2 vu = *reinterpret_cast<const uint2*>(&s_V[ti][lane * 4]);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);

            float p0 = __expf(s_S[wid][0][ti] - max0);
            o0_0 = fmaf(p0, v0.x, o0_0); o0_1 = fmaf(p0, v0.y, o0_1);
            o0_2 = fmaf(p0, v1.x, o0_2); o0_3 = fmaf(p0, v1.y, o0_3);
            sum0 += p0;

            float p1 = __expf(s_S[wid][1][ti] - max1);
            o1_0 = fmaf(p1, v0.x, o1_0); o1_1 = fmaf(p1, v0.y, o1_1);
            o1_2 = fmaf(p1, v1.x, o1_2); o1_3 = fmaf(p1, v1.y, o1_3);
            sum1 += p1;
        }
        __syncthreads();
    }

    if (lane == 0) {
        m_part[ml_base + h0] = max0; l_part[ml_base + h0] = sum0;
        m_part[ml_base + h1] = max1; l_part[ml_base + h1] = sum1;
    }
    float* op0 = o_part + o_base + h0 * HEAD_DIM;
    float* op1 = o_part + o_base + h1 * HEAD_DIM;
    op0[lane * 4 + 0] = o0_0; op0[lane * 4 + 1] = o0_1; op0[lane * 4 + 2] = o0_2; op0[lane * 4 + 3] = o0_3;
    op1[lane * 4 + 0] = o1_0; op1[lane * 4 + 1] = o1_1; op1[lane * 4 + 2] = o1_2; op1[lane * 4 + 3] = o1_3;
}

__global__ void gated_attention_splitkv_reduce_kernel(
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const half* __restrict__ qkv_gate,
    half* __restrict__ attn_out,
    int num_splits,
    int qkv_stride,
    int g_base_off,
    int out_stride,
    int out_base_off
) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127

    float gmax = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float mp = m_part[((size_t)m * num_splits + sp) * TP_Q_HEADS + h];
        gmax = fmaxf(gmax, mp);
    }

    float o_acc = 0.0f;
    float l_acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        size_t ml_idx = ((size_t)m * num_splits + sp) * TP_Q_HEADS + h;
        float lp = l_part[ml_idx];
        if (lp > 0.0f) {
            float w = __expf(m_part[ml_idx] - gmax);
            l_acc += w * lp;
            o_acc += w * o_part[ml_idx * HEAD_DIM + d];
        }
    }

    float merged = o_acc / l_acc;
    const half* g_ptr = qkv_gate + (size_t)m * qkv_stride + g_base_off + h * HEAD_DIM;
    float gv = __half2float(g_ptr[d]);
    float sig = 1.0f / (1.0f + __expf(-gv));
    attn_out[(size_t)m * out_stride + out_base_off + h * HEAD_DIM + d] = __float2half(merged * sig);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
}

// ============================================================================
// 6d. FlashAttention-2 Tensor Core MMA + Split-KV for M = 2..16 (100K-ready!)
// Grid: (num_splits, (M+7)/8), Block: 256 threads = 8 warps.
// Each block handles 8 tokens x 16 Q heads = 128 Q-rows sharing ONE KV tile load!
// Each warp handles 1 token x 16 Q heads = exact m16 Tensor Core MMA tile!
// S -> P stays 100% in registers with ZERO shared memory & ZERO shuffles!
// ============================================================================
__global__ void gated_attention_m16_mma_splitkv_kernel(
    const half* __restrict__ qkv_gate,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ o_part,   // [M, num_splits, TP_Q_HEADS, HEAD_DIM]
    float* __restrict__ m_part,   // [M, num_splits, TP_Q_HEADS]
    float* __restrict__ l_part,   // [M, num_splits, TP_Q_HEADS]
    const int* __restrict__ d_pos,
    int M,
    int kv_capacity,
    bool is_swa,
    int num_splits,
    int qkv_stride,
    int q_base_off
) {
    int sp = blockIdx.x;
    int m_base = blockIdx.y * 8;
    int tid = threadIdx.x;  // 0..255
    int wid = tid >> 5;     // 0..7
    int lane = tid & 31;    // 0..31
    int gid = lane >> 2;    // 0..7 (rows gid and gid+8)
    int tid4 = lane & 3;    // 0..3

    int m = m_base + wid;
    int pos0 = d_pos[0];

    // Block-wide KV range covering all tokens m_base .. min(M, m_base+8)-1
    int blk_start = is_swa ? max(0, pos0 + m_base - SWA_WINDOW + 1) : 0;
    int blk_end   = pos0 + min(M, m_base + 8);
    int total_kv  = blk_end - blk_start;

    int chunk = ((total_kv + num_splits - 1) / num_splits + 31) & ~31;
    int s_start = blk_start + sp * chunk;
    int s_end   = min(blk_end, s_start + chunk);

    if (s_start >= s_end) {
        if (m < M && tid4 == 0) {
            size_t ml_base = ((size_t)m * num_splits + sp) * TP_Q_HEADS;
            m_part[ml_base + gid]     = -1e30f; l_part[ml_base + gid]     = 0.0f;
            m_part[ml_base + gid + 8] = -1e30f; l_part[ml_base + gid + 8] = 0.0f;
        }
        return;
    }

    int cur_pos  = pos0 + m;
    int my_start = is_swa ? max(0, cur_pos - SWA_WINDOW + 1) : 0;
    int my_end   = cur_pos + 1;

    // Pre-load Q[16, 128] (scaled by 1/sqrt(128)) into MMA A-fragment registers ONCE!
    uint32_t q_reg[8][4];
    const float scale = 1.0f / sqrtf(float(HEAD_DIM));
    if (m < M) {
        const half* q_row0 = qkv_gate + (size_t)m * qkv_stride + q_base_off + gid * HEAD_DIM;
        const half* q_row8 = qkv_gate + (size_t)m * qkv_stride + q_base_off + (gid + 8) * HEAD_DIM;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k0 = kt * 16 + tid4 * 2;
            int k8 = k0 + 8;
            __half2 h0 = __floats2half2_rn(__half2float(q_row0[k0]) * scale, __half2float(q_row0[k0 + 1]) * scale);
            __half2 h1 = __floats2half2_rn(__half2float(q_row8[k0]) * scale, __half2float(q_row8[k0 + 1]) * scale);
            __half2 h2 = __floats2half2_rn(__half2float(q_row0[k8]) * scale, __half2float(q_row0[k8 + 1]) * scale);
            __half2 h3 = __floats2half2_rn(__half2float(q_row8[k8]) * scale, __half2float(q_row8[k8 + 1]) * scale);
            q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }
    }

    // Output accumulator O[16, 128] in registers: 16 N-tiles of width 8
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f; }
    float max0 = -1e30f, sum0 = 0.0f;
    float max8 = -1e30f, sum8 = 0.0f;

    __shared__ half s_K[32][HEAD_DIM + 8]; // 8.7 KB (padded for bank-conflict-free access)
    __shared__ half s_V[32][HEAD_DIM + 8]; // 8.7 KB

    for (int t_base = s_start; t_base < s_end; t_base += 32) {
        int tile_len = min(32, s_end - t_base);

        // Cooperatively load/dequantize 32 KV tokens into shared memory (ALL 8 warps share!)
        if (is_swa) {
            int total_f4 = tile_len * (HEAD_DIM / 8);
            for (int idx = tid; idx < total_f4; idx += 256) {
                int ti = idx >> 4;
                int ci = idx & 15;
                int slot = (t_base + ti) % kv_capacity;
                reinterpret_cast<float4*>(s_K[ti])[ci] = __ldg(reinterpret_cast<const float4*>(k_cache + (size_t)slot * HEAD_DIM) + ci);
                reinterpret_cast<float4*>(s_V[ti])[ci] = __ldg(reinterpret_cast<const float4*>(v_cache + (size_t)slot * HEAD_DIM) + ci);
            }
        } else {
            int total_h2 = tile_len * (HEAD_DIM / 2);
            const KVBlockQ4* kc_q4 = reinterpret_cast<const KVBlockQ4*>(k_cache);
            const KVBlockQ4* vc_q4 = reinterpret_cast<const KVBlockQ4*>(v_cache);
            for (int idx = tid; idx < total_h2; idx += 256) {
                int ti = idx >> 6;
                int bi = idx & 63;
                int g  = bi >> 4;
                int slot = t_base + ti;
                const KVBlockQ4& kb = kc_q4[slot];
                const KVBlockQ4& vb = vc_q4[slot];
                float ks = fp16_bits_to_f32(__ldg(&kb.d[g]));
                float vs = fp16_bits_to_f32(__ldg(&vb.d[g]));
                uint8_t kq = __ldg(&kb.qs[bi]);
                uint8_t vq = __ldg(&vb.qs[bi]);
                reinterpret_cast<__half2*>(s_K[ti])[bi] =
                    __floats2half2_rn(float((kq & 0xF) - 8) * ks, float((kq >> 4) - 8) * ks);
                reinterpret_cast<__half2*>(s_V[ti])[bi] =
                    __floats2half2_rn(float((vq & 0xF) - 8) * vs, float((vq >> 4) - 8) * vs);
            }
        }
        // Zero-pad tail rows if tile_len < 32 so P@V never reads garbage
        if (tile_len < 32) {
            int pad_f4 = (32 - tile_len) * (HEAD_DIM / 8);
            float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int idx = tid; idx < pad_f4; idx += 256) {
                int ti = tile_len + (idx >> 4);
                int ci = idx & 15;
                reinterpret_cast<float4*>(s_K[ti])[ci] = z4;
                reinterpret_cast<float4*>(s_V[ti])[ci] = z4;
            }
        }
        __syncthreads();

        if (m < M && t_base < my_end && (t_base + tile_len) > my_start) {
            // 1. S[16, 32] = Q[16, 128] @ K_tile[32, 128]^T using Tensor Core MMA!
            float s0[4], s1[4], s2[4], s3[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                int k_row = nt * 8 + gid;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    int k_col0 = kt * 16 + tid4 * 2;
                    int k_col8 = k_col0 + 8;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][k_col0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][k_col8]);
                    mma_m16n8k16_f16(d0, d1, d2, d3, q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
                }
                int col0 = t_base + nt * 8 + tid4 * 2;
                int col1 = col0 + 1;
                bool v0 = (col0 >= my_start && col0 < my_end);
                bool v1 = (col1 >= my_start && col1 < my_end);
                s0[nt] = v0 ? d0 : -1e30f;
                s1[nt] = v1 ? d1 : -1e30f;
                s2[nt] = v0 ? d2 : -1e30f;
                s3[nt] = v1 ? d3 : -1e30f;
            }

            // 2. In-register Online Softmax across 4 lanes (tid4 = 0..3)
            float tmax0 = fmaxf(fmaxf(s0[0], s1[0]), fmaxf(s0[1], s1[1]));
            tmax0 = fmaxf(tmax0, fmaxf(fmaxf(s0[2], s1[2]), fmaxf(s0[3], s1[3])));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));

            float tmax8 = fmaxf(fmaxf(s2[0], s3[0]), fmaxf(s2[1], s3[1]));
            tmax8 = fmaxf(tmax8, fmaxf(fmaxf(s2[2], s3[2]), fmaxf(s2[3], s3[3])));
            tmax8 = fmaxf(tmax8, __shfl_xor_sync(0xffffffff, tmax8, 1));
            tmax8 = fmaxf(tmax8, __shfl_xor_sync(0xffffffff, tmax8, 2));

            float nm0 = fmaxf(max0, tmax0);
            float al0 = (max0 > -1e20f) ? __expf(max0 - nm0) : 0.0f;
            float nm8 = fmaxf(max8, tmax8);
            float al8 = (max8 > -1e20f) ? __expf(max8 - nm8) : 0.0f;

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o0[dt] *= al0; o1[dt] *= al0;
                o2[dt] *= al8; o3[dt] *= al8;
            }
            sum0 *= al0; max0 = nm0;
            sum8 *= al8; max8 = nm8;

            // Compute P = exp(S - max) and pack directly into MMA A-fragments p_reg[2][4]!
            uint32_t p_reg[2][4];
            float tsum0 = 0.0f, tsum8 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int nt0 = kt * 2;
                int nt1 = kt * 2 + 1;
                float p00 = (s0[nt0] > -1e20f) ? __expf(s0[nt0] - max0) : 0.0f;
                float p01 = (s1[nt0] > -1e20f) ? __expf(s1[nt0] - max0) : 0.0f;
                float p80 = (s2[nt0] > -1e20f) ? __expf(s2[nt0] - max8) : 0.0f;
                float p81 = (s3[nt0] > -1e20f) ? __expf(s3[nt0] - max8) : 0.0f;

                float p02 = (s0[nt1] > -1e20f) ? __expf(s0[nt1] - max0) : 0.0f;
                float p03 = (s1[nt1] > -1e20f) ? __expf(s1[nt1] - max0) : 0.0f;
                float p82 = (s2[nt1] > -1e20f) ? __expf(s2[nt1] - max8) : 0.0f;
                float p83 = (s3[nt1] > -1e20f) ? __expf(s3[nt1] - max8) : 0.0f;

                tsum0 += p00 + p01 + p02 + p03;
                tsum8 += p80 + p81 + p82 + p83;

                __half2 h0 = __floats2half2_rn(p00, p01);
                __half2 h1 = __floats2half2_rn(p80, p81);
                __half2 h2 = __floats2half2_rn(p02, p03);
                __half2 h3 = __floats2half2_rn(p82, p83);
                p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
                p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
                p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
            }
            tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 1);
            tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 2);
            tsum8 += __shfl_xor_sync(0xffffffff, tsum8, 1);
            tsum8 += __shfl_xor_sync(0xffffffff, tsum8, 2);
            sum0 += tsum0;
            sum8 += tsum8;

            // 3. O[16, 128] += P[16, 32] @ V_tile[32, 128] using Tensor Core MMA!
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int kv0 = kt * 16 + tid4 * 2;
                int kv8 = kv0 + 8;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    __half2 v0 = __halves2half2(s_V[kv0][d_col], s_V[kv0 + 1][d_col]);
                    __half2 v1 = __halves2half2(s_V[kv8][d_col], s_V[kv8 + 1][d_col]);
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&v0);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&v1);
                    mma_m16n8k16_f16(o0[dt], o1[dt], o2[dt], o3[dt],
                                     p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (m < M) {
        size_t ml_base = ((size_t)m * num_splits + sp) * TP_Q_HEADS;
        size_t o_base  = ml_base * HEAD_DIM;
        if (tid4 == 0) {
            m_part[ml_base + gid]     = max0; l_part[ml_base + gid]     = sum0;
            m_part[ml_base + gid + 8] = max8; l_part[ml_base + gid + 8] = sum8;
        }
        float* op0 = o_part + o_base + gid * HEAD_DIM;
        float* op8 = o_part + o_base + (gid + 8) * HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c0 = dt * 8 + tid4 * 2;
            op0[c0]     = o0[dt]; op0[c0 + 1] = o1[dt];
            op8[c0]     = o2[dt]; op8[c0 + 1] = o3[dt];
        }
    }
}

void launch_gated_attention(
    const half* d_qkv_gate,
    const half* d_k_cache,
    const half* d_v_cache,
    half* d_attn_out,
    const int* d_pos,
    int M,
    int kv_capacity,
    bool is_swa,
    cudaStream_t stream,
    int host_pos,
    half* d_scratch_f16,
    cublasHandle_t cublas,
    int tp_kv_heads
) {
    const int tp_q_dim        = tp_kv_heads * 16 * HEAD_DIM;
    const int tp_kv_dim       = tp_kv_heads * HEAD_DIM;
    const int tp_qkv_gate_dim = 2 * tp_q_dim + 2 * tp_kv_dim;

    for (int kh = 0; kh < tp_kv_heads; ++kh) {
        const half* k_kh = is_swa
            ? (d_k_cache + (size_t)kh * kv_capacity * HEAD_DIM)
            : reinterpret_cast<const half*>(reinterpret_cast<const KVBlockQ4*>(d_k_cache) + (size_t)kh * kv_capacity);
        const half* v_kh = is_swa
            ? (d_v_cache + (size_t)kh * kv_capacity * HEAD_DIM)
            : reinterpret_cast<const half*>(reinterpret_cast<const KVBlockQ4*>(d_v_cache) + (size_t)kh * kv_capacity);
        const int q_base_off   = kh * 16 * HEAD_DIM;
        const int g_base_off   = tp_q_dim + 2 * tp_kv_dim + kh * 16 * HEAD_DIM;
        const int out_base_off = kh * 16 * HEAD_DIM;

        if (M >= 64 && host_pos >= 0 && d_scratch_f16 && cublas) {
            constexpr int BQ  = 256;
            constexpr int BKV = 2048;
            uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_f16);
            half*  d_Q_contig   = reinterpret_cast<half*>(base);                         // 1.0 MB
            half*  d_K_tile     = reinterpret_cast<half*>(base + (2ull << 20));          // 0.5 MB
            half*  d_V_tile     = reinterpret_cast<half*>(base + (3ull << 20));          // 0.5 MB
            half*  d_O_tile     = reinterpret_cast<half*>(base + (4ull << 20));          // 1.0 MB
            float* d_O_acc      = reinterpret_cast<float*>(base + (6ull << 20));         // 2.0 MB
            float* d_row_max    = reinterpret_cast<float*>(base + (8ull << 20));         // 16 KB
            float* d_row_sum    = reinterpret_cast<float*>(base + (8ull << 20) + 65536); // 16 KB
            float* d_tile_alpha = reinterpret_cast<float*>(base + (8ull << 20) + 131072);// 16 KB
            half*  d_S_tile     = reinterpret_cast<half*>(base + (10ull << 20));         // 16.0 MB

            cublasSetStream(cublas, stream);
            const float scale_f = 1.0f / sqrtf(float(HEAD_DIM));
            const float one_f = 1.0f, zero_f = 0.0f;

            int kv_start = is_swa ? max(0, host_pos - SWA_WINDOW + 1) : 0;
            int kv_end   = host_pos + M;

            for (int q_off = 0; q_off < M; q_off += BQ) {
                int q_blk_m = min(BQ, M - q_off);
                int Q_rows  = q_blk_m * TP_Q_HEADS;
                int q_min_pos = host_pos + q_off;
                int q_max_pos = q_min_pos + q_blk_m - 1;

                pack_q_init_attn_kernel<<<Q_rows, HEAD_DIM, 0, stream>>>(
                    d_qkv_gate, d_Q_contig, d_O_acc, d_row_max, d_row_sum,
                    q_off, q_blk_m, tp_qkv_gate_dim, q_base_off);

                for (int kv_pos = kv_start; kv_pos < kv_end; kv_pos += BKV) {
                    if (kv_pos > q_max_pos) break;
                    int kv_blk_len = min(BKV, kv_end - kv_pos);
                    if (is_swa && (kv_pos + kv_blk_len) <= (q_min_pos - SWA_WINDOW + 1)) continue;

                    int total_items = is_swa ? (kv_blk_len * (HEAD_DIM / 8)) : (kv_blk_len * (HEAD_DIM / 2));
                    gather_kv_tile_kernel<<<(total_items + 255) / 256, 256, 0, stream>>>(
                        k_kh, v_kh, d_K_tile, d_V_tile, kv_pos, kv_blk_len, kv_capacity, is_swa);

                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        kv_blk_len, Q_rows, HEAD_DIM,
                        &scale_f,
                        d_K_tile,   CUDA_R_16F, HEAD_DIM,
                        d_Q_contig, CUDA_R_16F, HEAD_DIM,
                        &zero_f,
                        d_S_tile,   CUDA_R_16F, kv_blk_len,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                    online_softmax_tile_kernel<<<Q_rows, 256, 0, stream>>>(
                        d_S_tile, d_row_max, d_row_sum, d_tile_alpha,
                        host_pos, q_off, kv_pos, kv_blk_len, is_swa);

                    cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        HEAD_DIM, Q_rows, kv_blk_len,
                        &one_f,
                        d_V_tile, CUDA_R_16F, HEAD_DIM,
                        d_S_tile, CUDA_R_16F, kv_blk_len,
                        &zero_f,
                        d_O_tile, CUDA_R_16F, HEAD_DIM,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                    accum_o_tile_kernel<<<Q_rows, HEAD_DIM, 0, stream>>>(d_O_acc, d_O_tile, d_tile_alpha, Q_rows);
                }

                finalize_gated_attn_kernel<<<Q_rows, HEAD_DIM, 0, stream>>>(
                    d_O_acc, d_row_sum, d_qkv_gate, d_attn_out,
                    q_off, q_blk_m, tp_qkv_gate_dim, g_base_off, tp_q_dim, out_base_off);
            }
        } else if (d_scratch_f16 && M >= 2 && M <= 16) {
            int num_splits = is_swa ? 4 : 32;
            uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_f16);
            size_t o_bytes  = (size_t)M * num_splits * TP_Q_HEADS * HEAD_DIM * sizeof(float);
            size_t ml_bytes = (size_t)M * num_splits * TP_Q_HEADS * sizeof(float);
            o_bytes  = (o_bytes  + 255) & ~size_t(255);
            ml_bytes = (ml_bytes + 255) & ~size_t(255);
            float* d_o_part = reinterpret_cast<float*>(base);
            float* d_m_part = reinterpret_cast<float*>(base + o_bytes);
            float* d_l_part = reinterpret_cast<float*>(base + o_bytes + ml_bytes);

            dim3 grid1(num_splits, (M + 7) / 8);
            gated_attention_m16_mma_splitkv_kernel<<<grid1, 256, 0, stream>>>(
                d_qkv_gate, k_kh, v_kh, d_o_part, d_m_part, d_l_part,
                d_pos, M, kv_capacity, is_swa, num_splits, tp_qkv_gate_dim, q_base_off);

            dim3 grid2(M, TP_Q_HEADS);
            gated_attention_splitkv_reduce_kernel<<<grid2, HEAD_DIM, 0, stream>>>(
                d_o_part, d_m_part, d_l_part, d_qkv_gate, d_attn_out, num_splits,
                tp_qkv_gate_dim, g_base_off, tp_q_dim, out_base_off);
        } else if (d_scratch_f16) {
            int num_splits = is_swa ? ((M == 1) ? 8 : 4)
                                    : ((M == 1) ? 32 : ((M <= 16) ? 16 : 8));
            uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_f16);
            size_t o_bytes  = (size_t)M * num_splits * TP_Q_HEADS * HEAD_DIM * sizeof(float);
            size_t ml_bytes = (size_t)M * num_splits * TP_Q_HEADS * sizeof(float);
            o_bytes  = (o_bytes  + 255) & ~size_t(255);
            ml_bytes = (ml_bytes + 255) & ~size_t(255);
            float* d_o_part = reinterpret_cast<float*>(base);
            float* d_m_part = reinterpret_cast<float*>(base + o_bytes);
            float* d_l_part = reinterpret_cast<float*>(base + o_bytes + ml_bytes);

            dim3 grid1(M, num_splits);
            gated_attention_splitkv_gqa16_kernel<<<grid1, 256, 0, stream>>>(
                d_qkv_gate, k_kh, v_kh, d_o_part, d_m_part, d_l_part,
                d_pos, M, kv_capacity, is_swa, num_splits, tp_qkv_gate_dim, q_base_off);

            dim3 grid2(M, TP_Q_HEADS);
            gated_attention_splitkv_reduce_kernel<<<grid2, HEAD_DIM, 0, stream>>>(
                d_o_part, d_m_part, d_l_part, d_qkv_gate, d_attn_out, num_splits,
                tp_qkv_gate_dim, g_base_off, tp_q_dim, out_base_off);
        } else if (M > 16) {
            gated_attention_prefill_gqa16_kernel<<<M, 256, 0, stream>>>(
                d_qkv_gate, k_kh, v_kh, d_attn_out, d_pos, M, kv_capacity, is_swa);
        } else {
            dim3 grid(M, TP_Q_HEADS);
            gated_attention_kernel<<<grid, 128, 0, stream>>>(
                d_qkv_gate, k_kh, v_kh, d_attn_out, d_pos, M, kv_capacity, is_swa);
        }
    }
}

// ============================================================================
// 7. Crown Jewel: Fused AllReduce + Post-Norm + Residual + Alesha + Pre-Norm
// ============================================================================

// Single-block per-row (or 1 block for M=1) so __syncthreads covers the entire row!
// For M=1: 1 block of 512 threads handles all 6656 elements in ~14 us total!
// For M>1: M blocks of 512 threads — wait: each block m has its own flag?
// Even simpler & deadlock-free for any M:
//   - For M == 1: 1 single block of 512 threads does FP16 pinned AllReduce + full fused epilogue!
//   - For M > 1:  Step 7a: 1 block copies all M*6656 (in FP8+scale for M>=4, or FP16) + syncs 1 flag.
//                 Step 7b: M blocks of 512 threads read local+peer and run fused PostNorm+Res+Alesha+PreNorm!
__global__ void fused_allreduce_epilogue_m1_kernel(
    const half* __restrict__ local_partial,
    const half* __restrict__ residual_in,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w,
    const float* __restrict__ cvec_dir,
    float cvec_dose,
    half* __restrict__ residual_out,
    half* __restrict__ norm_out,
    half* __restrict__ pinned_my,
    const half* __restrict__ pinned_peer,
    volatile int* __restrict__ flags,
    int rank,
    int step_id
) {
    const int tid = threadIdx.x; // 0..511
    const int n_vec = HIDDEN_DIM / 8; // 832 float4s

    const float4* in4 = reinterpret_cast<const float4*>(local_partial);
    float4* my4 = reinterpret_cast<float4*>(pinned_my);
    for (int i = tid; i < n_vec; i += 512) {
        my4[i] = in4[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        flags[rank] = step_id;
        __threadfence_system();
        while (flags[1 - rank] < step_id) {}
        __threadfence_system();
    }
    __syncthreads();

    __shared__ float s_buf[HIDDEN_DIM];
    __shared__ float s_red[16]; // 512 / 32 = 16 warps

    // 1. Sum local + peer & compute sum_sq for post_norm (eps = 1e-8)
    float sum_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 512) {
        float v = __half2float(local_partial[i]) + __half2float(pinned_peer[i]);
        s_buf[i] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    int wid = tid >> 5, lid = tid & 31;
    if (lid == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 16) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + POST_NORM_EPS);
    }
    __syncthreads();
    float inv_post = s_red[0];

    // 2. Post-norm + Residual Add (+ optional dot product for alesha cvec)
    float dot_cv = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 512) {
        float h = s_buf[i] * inv_post * post_norm_w[i] + __half2float(residual_in[i]);
        s_buf[i] = h;
        if (cvec_dir) dot_cv += h * cvec_dir[i];
    }

    // 3. Optional Alesha Orthogonal Projection: h -= dose * (h . v) * v
    if (cvec_dir) {
        dot_cv = warp_reduce_sum(dot_cv);
        if (lid == 0) s_red[wid] = dot_cv;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 16) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = v * cvec_dose;
        }
        __syncthreads();
        float proj = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 512) {
            s_buf[i] -= proj * cvec_dir[i];
        }
    }

    // 4. Write residual_out & compute sum_sq for next_pre_norm (if requested)
    float next_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 512) {
        float h = s_buf[i];
        residual_out[i] = __float2half(h);
        if (next_norm_w) next_sq += h * h;
    }

    if (next_norm_w && norm_out) {
        next_sq = warp_reduce_sum(next_sq);
        if (lid == 0) s_red[wid] = next_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 16) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + RMS_EPS);
        }
        __syncthreads();
        float inv_next = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 512) {
            norm_out[i] = __float2half(s_buf[i] * inv_next * next_norm_w[i]);
        }
    }
}

// Multi-token (M > 1) ULTRA-FAST 16-byte uint4 FP8 AllReduce stage!
// 16 warps (512 threads): each warp handles rows m = wid, wid+16, ... in parallel with ZERO inter-warp sync!
// Packs 16 halfs -> 16 fp8 bytes -> SINGLE uint4 (16B) PCIe write!
constexpr size_t FP8_ROW_STRIDE = HIDDEN_DIM + 16; // 6672 bytes (16B aligned)

__device__ __forceinline__ uint32_t pack4_f16_to_fp8(uint2 h4, float inv_s) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&h4);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    __nv_fp8_e4m3 p0(f0.x * inv_s), p1(f0.y * inv_s), p2(f1.x * inv_s), p3(f1.y * inv_s);
    return (uint32_t)p0.__x | ((uint32_t)p1.__x << 8)
         | ((uint32_t)p2.__x << 16) | ((uint32_t)p3.__x << 24);
}

__global__ void allreduce_fp8_pack_sync_multi_kernel(
    const half* __restrict__ local_partial,
    uint8_t* __restrict__ pinned_my,
    volatile int* __restrict__ flags,
    int rank,
    int step_id,
    int M
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..15 (16 warps!)
    int lid = tid & 31;

    for (int m = wid; m < M; m += 16) {
        const half* row = local_partial + (size_t)m * HIDDEN_DIM;
        uint8_t* dst = pinned_my + (size_t)m * FP8_ROW_STRIDE;

        // 1. Warp-level amax over 6656 halfs (using float4 = 8 halfs/load)
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int n_f4 = HIDDEN_DIM / 8; // 832
        float amax = 0.0f;
        for (int i = lid; i < n_f4; i += 32) {
            float4 v = row4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        amax = warp_reduce_max(amax);
        amax = __shfl_sync(0xffffffff, amax, 0);

        float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        if (lid == 0) *reinterpret_cast<float*>(dst + HIDDEN_DIM) = scale;

        // 2. Pack 16 halfs -> 1 uint4 (16 bytes of FP8) -> 16-byte PCIe burst!
        uint4* dst16 = reinterpret_cast<uint4*>(dst);
        const uint2* src4 = reinterpret_cast<const uint2*>(row);
        int n_u16 = HIDDEN_DIM / 16; // 416
        for (int i = lid; i < n_u16; i += 32) {
            uint4 out;
            out.x = pack4_f16_to_fp8(src4[i * 4 + 0], inv_s);
            out.y = pack4_f16_to_fp8(src4[i * 4 + 1], inv_s);
            out.z = pack4_f16_to_fp8(src4[i * 4 + 2], inv_s);
            out.w = pack4_f16_to_fp8(src4[i * 4 + 3], inv_s);
            dst16[i] = out;
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        flags[rank] = step_id;
        __threadfence_system();
        while (flags[1 - rank] < step_id) {}
        __threadfence_system();
    }
}

__global__ void epilogue_fp8_multi_kernel(
    const half* __restrict__ local_partial,
    const uint8_t* __restrict__ pinned_peer,
    const half* __restrict__ residual_in,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w,
    const float* __restrict__ cvec_dir,
    float cvec_dose,
    half* __restrict__ residual_out,
    half* __restrict__ norm_out,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5, lid = tid & 31;

    const half* lp = local_partial + (size_t)m * HIDDEN_DIM;
    const uint8_t* pp_row = pinned_peer + (size_t)m * FP8_ROW_STRIDE;
    float peer_scale = *reinterpret_cast<const float*>(pp_row + HIDDEN_DIM);
    const half* ri = residual_in   + (size_t)m * HIDDEN_DIM;
    half* ro       = residual_out  + (size_t)m * HIDDEN_DIM;
    half* no       = norm_out ? (norm_out + (size_t)m * HIDDEN_DIM) : nullptr;

    __shared__ float s_buf[HIDDEN_DIM];
    __shared__ float s_red[8];

    // 16-byte uint4 PCIe reads (416 uint4s = 16x fewer PCIe transactions than 1-byte reads!)
    const uint4* pp16 = reinterpret_cast<const uint4*>(pp_row);
    const float4* lp8 = reinterpret_cast<const float4*>(lp);
    int n_u16 = HIDDEN_DIM / 16; // 416
    float sum_sq = 0.0f;
    for (int i = tid; i < n_u16; i += 256) {
        uint4 p16 = pp16[i];
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p16);
        float4 l0 = lp8[i * 2 + 0];
        float4 l1 = lp8[i * 2 + 1];
        const half* lh0 = reinterpret_cast<const half*>(&l0);
        const half* lh1 = reinterpret_cast<const half*>(&l1);
        int base = i * 16;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = pb[k];
            f1.__x = pb[k + 8];
            float v0 = __half2float(lh0[k]) + float(f0) * peer_scale;
            float v1 = __half2float(lh1[k]) + float(f1) * peer_scale;
            s_buf[base + k]     = v0;
            s_buf[base + k + 8] = v1;
            sum_sq += v0 * v0 + v1 * v1;
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lid == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + POST_NORM_EPS);
    }
    __syncthreads();
    float inv_post = s_red[0];

    float dot_cv = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i] * inv_post * post_norm_w[i] + __half2float(ri[i]);
        s_buf[i] = h;
        if (cvec_dir) dot_cv += h * cvec_dir[i];
    }

    if (cvec_dir) {
        dot_cv = warp_reduce_sum(dot_cv);
        if (lid == 0) s_red[wid] = dot_cv;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = v * cvec_dose;
        }
        __syncthreads();
        float proj = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            s_buf[i] -= proj * cvec_dir[i];
        }
    }

    float next_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i];
        ro[i] = __float2half(h);
        if (next_norm_w) next_sq += h * h;
    }

    if (next_norm_w && no) {
        next_sq = warp_reduce_sum(next_sq);
        if (lid == 0) s_red[wid] = next_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + RMS_EPS);
        }
        __syncthreads();
        float inv_next = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            no[i] = __float2half(s_buf[i] * inv_next * next_norm_w[i]);
        }
    }
}

void launch_fused_allreduce_epilogue(
    const half* d_partial,
    const half* d_residual_in,
    const float* d_post_norm_w,
    const float* d_next_norm_w,
    const float* d_cvec_dir,
    float cvec_dose,
    half* d_residual_out,
    half* d_norm_out,
    void* pinned_my,
    const void* pinned_peer,
    volatile int* pinned_flags,
    int rank,
    int step_id,
    int M,
    cudaStream_t stream
) {
    if (M == 1) {
        fused_allreduce_epilogue_m1_kernel<<<1, 512, 0, stream>>>(
            d_partial, d_residual_in, d_post_norm_w, d_next_norm_w,
            d_cvec_dir, cvec_dose, d_residual_out, d_norm_out,
            reinterpret_cast<half*>(pinned_my),
            reinterpret_cast<const half*>(pinned_peer),
            pinned_flags, rank, step_id);
    } else {
        allreduce_fp8_pack_sync_multi_kernel<<<1, 512, 0, stream>>>(
            d_partial, reinterpret_cast<uint8_t*>(pinned_my), pinned_flags, rank, step_id, M);
        epilogue_fp8_multi_kernel<<<M, 256, 0, stream>>>(
            d_partial, reinterpret_cast<const uint8_t*>(pinned_peer),
            d_residual_in, d_post_norm_w, d_next_norm_w,
            d_cvec_dir, cvec_dose, d_residual_out, d_norm_out, M);
    }
}

__global__ void pack_ar_q5_kernel(
    const half* __restrict__ local_partial,
    uint8_t* __restrict__ q5_out,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int wid = threadIdx.x >> 5;  // 0..7
    int lid = threadIdx.x & 31;  // 0..31

    const half* row = local_partial + (size_t)m * HIDDEN_DIM;
    uint8_t* dst = q5_out + (size_t)m * Q5_AR_ROW_BYTES;
    half* dst_scales   = reinterpret_cast<half*>(dst);
    uint8_t* dst_q4    = dst + Q5_AR_SCALES_BYTES;
    uint32_t* dst_q1   = reinterpret_cast<uint32_t*>(dst + Q5_AR_SCALES_BYTES + Q5_AR_Q4_BYTES);

    for (int g = wid; g < Q5_AR_GROUPS; g += 8) {
        float v = __half2float(row[g * 32 + lid]);
        float amax = warp_reduce_max(fabsf(v));
        amax = __shfl_sync(0xffffffff, amax, 0);
        float scale = amax * (1.0f / 15.0f);
        float inv_s = (amax > 0.0f) ? (15.0f / amax) : 0.0f;
        if (lid == 0) dst_scales[g] = __float2half(scale);

        int q = __float2int_rn(v * inv_s);
        q = max(-15, min(15, q)) + 16; // 1..31 (5-bit unsigned)
        uint32_t hi_mask = __ballot_sync(0xffffffff, (q >> 4) & 1);
        if (lid == 0) dst_q1[g] = hi_mask;

        int lo = q & 0xF;
        int lo_hi = __shfl_down_sync(0xffffffff, lo, 1);
        if ((lid & 1) == 0) {
            dst_q4[g * 16 + (lid >> 1)] = (uint8_t)(lo | (lo_hi << 4));
        }
    }
}

__global__ void epilogue_q5_vram_kernel(
    const half* __restrict__ local_partial,
    const uint8_t* __restrict__ peer_q5,
    const half* __restrict__ residual_in,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w,
    const float* __restrict__ cvec_dir,
    float cvec_dose,
    half* __restrict__ residual_out,
    half* __restrict__ norm_out,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5, lid = tid & 31;

    const half* lp = local_partial + (size_t)m * HIDDEN_DIM;
    const uint8_t* pq = peer_q5 + (size_t)m * Q5_AR_ROW_BYTES;
    const half* p_scales   = reinterpret_cast<const half*>(pq);
    const uint8_t* p_q4    = pq + Q5_AR_SCALES_BYTES;
    const uint32_t* p_q1   = reinterpret_cast<const uint32_t*>(pq + Q5_AR_SCALES_BYTES + Q5_AR_Q4_BYTES);
    const half* ri = residual_in   + (size_t)m * HIDDEN_DIM;
    half* ro       = residual_out  + (size_t)m * HIDDEN_DIM;
    half* no       = norm_out ? (norm_out + (size_t)m * HIDDEN_DIM) : nullptr;

    __shared__ float s_buf[HIDDEN_DIM];
    __shared__ float s_red[8];

    float sum_sq = 0.0f;
    for (int g = wid; g < Q5_AR_GROUPS; g += 8) {
        float sc = __half2float(p_scales[g]);
        uint32_t hi_mask = p_q1[g];
        uint8_t qb = p_q4[g * 16 + (lid >> 1)];
        int lo = (lid & 1) ? (qb >> 4) : (qb & 0xF);
        int hi = (hi_mask >> lid) & 1;
        int idx = g * 32 + lid;
        float v = __half2float(lp[idx]) + float((lo | (hi << 4)) - 16) * sc;
        s_buf[idx] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lid == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + POST_NORM_EPS);
    }
    __syncthreads();
    float inv_post = s_red[0];

    float dot_cv = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i] * inv_post * post_norm_w[i] + __half2float(ri[i]);
        s_buf[i] = h;
        if (cvec_dir) dot_cv += h * cvec_dir[i];
    }

    if (cvec_dir) {
        dot_cv = warp_reduce_sum(dot_cv);
        if (lid == 0) s_red[wid] = dot_cv;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = v * cvec_dose;
        }
        __syncthreads();
        float proj = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            s_buf[i] -= proj * cvec_dir[i];
        }
    }

    float next_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i];
        ro[i] = __float2half(h);
        if (next_norm_w) next_sq += h * h;
    }

    if (next_norm_w && no) {
        next_sq = warp_reduce_sum(next_sq);
        if (lid == 0) s_red[wid] = next_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + RMS_EPS);
        }
        __syncthreads();
        float inv_next = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            no[i] = __float2half(s_buf[i] * inv_next * next_norm_w[i]);
        }
    }
}

void launch_pack_ar_q5(const half* d_partial, uint8_t* d_q5_out, int M, cudaStream_t stream) {
    pack_ar_q5_kernel<<<M, 256, 0, stream>>>(d_partial, d_q5_out, M);
}

void launch_epilogue_q5_vram(
    const half* d_partial,
    const uint8_t* d_peer_q5,
    const half* d_residual_in,
    const float* d_post_norm_w,
    const float* d_next_norm_w,
    const float* d_cvec_dir,
    float cvec_dose,
    half* d_residual_out,
    half* d_norm_out,
    int M,
    cudaStream_t stream
) {
    epilogue_q5_vram_kernel<<<M, 256, 0, stream>>>(
        d_partial, d_peer_q5, d_residual_in, d_post_norm_w, d_next_norm_w,
        d_cvec_dir, cvec_dose, d_residual_out, d_norm_out, M);
}

// ============================================================================
// 8. Broadcast GPU0 -> GPU1 via Pinned Memory
// ============================================================================

__global__ void broadcast_gpu0_to_gpu1_kernel(
    half* __restrict__ d_buf,
    half* __restrict__ pinned_buf,
    volatile int* __restrict__ flags,
    int rank,
    int step_id,
    int n_half
) {
    int n_vec = n_half / 8;
    float4* d4 = reinterpret_cast<float4*>(d_buf);
    float4* p4 = reinterpret_cast<float4*>(pinned_buf);
    if (rank == 0) {
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) p4[i] = d4[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            flags[0] = step_id;
            __threadfence_system();
        }
    } else {
        if (threadIdx.x == 0) {
            while (flags[0] < step_id) {}
            __threadfence_system();
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) d4[i] = p4[i];
    }
}

void launch_broadcast_gpu0_to_gpu1(
    half* d_buf,
    half* pinned_buf,
    volatile int* pinned_flags,
    int rank,
    int step_id,
    int M,
    cudaStream_t stream
) {
    broadcast_gpu0_to_gpu1_kernel<<<1, 512, 0, stream>>>(
        d_buf, pinned_buf, pinned_flags, rank, step_id, M * HIDDEN_DIM);
}

// ============================================================================
// 9. Logit Post-Processing (scale + tanh softcap) & Local Argmax
// ============================================================================

__global__ void local_epilogue_kernel(
    const half* __restrict__ local_partial,
    const half* __restrict__ residual_in,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w,
    const float* __restrict__ cvec_dir,
    float cvec_dose,
    half* __restrict__ residual_out,
    half* __restrict__ norm_out,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5, lid = tid & 31;

    const half* lp = local_partial + (size_t)m * HIDDEN_DIM;
    const half* ri = residual_in   + (size_t)m * HIDDEN_DIM;
    half* ro       = residual_out  + (size_t)m * HIDDEN_DIM;
    half* no       = norm_out ? (norm_out + (size_t)m * HIDDEN_DIM) : nullptr;

    __shared__ float s_buf[HIDDEN_DIM];
    __shared__ float s_red[8];

    float sum_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float v = __half2float(lp[i]);
        s_buf[i] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lid == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < 8) ? s_red[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + POST_NORM_EPS);
    }
    __syncthreads();
    float inv_post = s_red[0];

    float dot_cv = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i] * inv_post * post_norm_w[i] + __half2float(ri[i]);
        s_buf[i] = h;
        if (cvec_dir) dot_cv += h * cvec_dir[i];
    }

    if (cvec_dir) {
        dot_cv = warp_reduce_sum(dot_cv);
        if (lid == 0) s_red[wid] = dot_cv;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = v * cvec_dose;
        }
        __syncthreads();
        float proj = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            s_buf[i] -= proj * cvec_dir[i];
        }
    }

    float next_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += 256) {
        float h = s_buf[i];
        ro[i] = __float2half(h);
        if (next_norm_w) next_sq += h * h;
    }

    if (next_norm_w && no) {
        next_sq = warp_reduce_sum(next_sq);
        if (lid == 0) s_red[wid] = next_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lid < 8) ? s_red[lid] : 0.0f;
            v = warp_reduce_sum(v);
            if (lid == 0) s_red[0] = rsqrtf(v / float(HIDDEN_DIM) + RMS_EPS);
        }
        __syncthreads();
        float inv_next = s_red[0];
        for (int i = tid; i < HIDDEN_DIM; i += 256) {
            no[i] = __float2half(s_buf[i] * inv_next * next_norm_w[i]);
        }
    }
}

void launch_local_epilogue(
    const half* d_partial,
    const half* d_residual_in,
    const float* d_post_norm_w,
    const float* d_next_norm_w,
    const float* d_cvec_dir,
    float cvec_dose,
    half* d_residual_out,
    half* d_norm_out,
    int M,
    cudaStream_t stream
) {
    local_epilogue_kernel<<<M, 256, 0, stream>>>(
        d_partial, d_residual_in, d_post_norm_w, d_next_norm_w,
        d_cvec_dir, cvec_dose, d_residual_out, d_norm_out, M);
}

__global__ void logit_post_and_argmax_kernel(
    half* __restrict__ logits,
    int* __restrict__ argmax_idx,
    float* __restrict__ argmax_val,
    int M,
    int vocab_offset,
    int local_vocab
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..511
    half* row = logits + (size_t)m * local_vocab;

    float best_v = -1e30f;
    int   best_i = 0;
    const float inv_cap = LOGIT_SCALE / LOGIT_SOFTCAP;

    for (int i = tid; i < local_vocab; i += 512) {
        float v = __half2float(row[i]);
        v = LOGIT_SOFTCAP * tanhf(v * inv_cap);
        row[i] = __float2half(v);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce argmax
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, offset);
        int   oi = __shfl_down_sync(0xffffffff, best_i, offset);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    int wid = tid >> 5, lid = tid & 31;
    if (lid == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float v = (lid < 16) ? s_val[lid] : -1e30f;
        int   i = (lid < 16) ? s_idx[lid] : 0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int   oi = __shfl_down_sync(0xffffffff, i, offset);
            if (ov > v) { v = ov; i = oi; }
        }
        if (lid == 0) {
            argmax_val[m] = v;
            argmax_idx[m] = i + vocab_offset;
        }
    }
}

void launch_logit_post_and_argmax(
    half* d_logits,
    int* d_argmax_idx,
    float* d_argmax_val,
    int M,
    int vocab_offset,
    cudaStream_t stream,
    int local_vocab
) {
    logit_post_and_argmax_kernel<<<M, 512, 0, stream>>>(
        d_logits, d_argmax_idx, d_argmax_val, M, vocab_offset, local_vocab);
}

// ============================================================================
// 10. DFlash-2 Helper Kernels (Raw Embed, BF16 Linear, Conv, Attn, TopK-16)
// ============================================================================

__global__ void embed_raw_q4k_kernel(
    const block_q4_K* __restrict__ tok_embd,
    const int* __restrict__ token_ids,
    half* __restrict__ out,
    int M
) {
    int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    int tid = threadIdx.x;
    int token_id = token_ids[tok_idx];
    const int n_blocks = HIDDEN_DIM / QK_K;
    const block_q4_K* row = tok_embd + (size_t)token_id * n_blocks;
    half* dst = out + (size_t)tok_idx * HIDDEN_DIM;

    for (int b = 0; b < n_blocks; ++b) {
        const block_q4_K& blk = row[b];
        float d    = fp16_bits_to_f32(blk.d);
        float dmin = fp16_bits_to_f32(blk.dmin);
        int c = tid >> 6;
        int in_c = tid & 63;
        int is_hi = in_c >> 5;
        int l = in_c & 31;
        int sub = 2 * c + is_hi;
        uint8_t sc, mn;
        get_scale_min_k4(sub, blk.scales, sc, mn);
        uint8_t qb = blk.qs[c * 32 + l];
        int q = is_hi ? (qb >> 4) : (qb & 0xF);
        dst[b * QK_K + tid] = __float2half(d * float(sc) * float(q) - dmin * float(mn));
    }
}

void launch_embed_raw_q4k(
    const block_q4_K* tok_embd,
    const int* d_token_ids,
    half* d_out,
    int M,
    cudaStream_t stream
) {
    embed_raw_q4k_kernel<<<M, 256, 0, stream>>>(tok_embd, d_token_ids, d_out, M);
}

void launch_f16_linear(
    const half* d_in,
    const half* d_W_f16,
    half* d_out,
    cublasHandle_t cublas,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(cublas, stream);
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_W_f16, CUDA_R_16F, K,
        d_in,    CUDA_R_16F, K,
        &beta,
        d_out,   CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

// DFlash-2 2-tap causal group convolution (exact match to dflash2.cpp:build_dflash2_conv)
// dynamic layout: [B, 2 (side), 2 (tap), 416 (groups)] -> index = ((b * 2 + side) * 2 + tap) * 416 + g
// base layout:    [2 (side), 2 (tap), 6656 (hidden)]   -> index = (side * 2 + tap) * 6656 + d
__global__ void dflash2_conv_kernel(
    const half* __restrict__ hidden,
    const half* __restrict__ dynamic,
    const float* __restrict__ base,
    half* __restrict__ out,
    int B,
    int side
) {
    int b = blockIdx.x;
    if (b >= B) return;
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        int g = d / DF_CONV_GROUP; // 0..415
        float acc = 0.0f;
        // tap = 0: current token b
        {
            float dyn = __half2float(dynamic[((b * 2 + side) * DF_CONV_KERNEL + 0) * DF_CONV_GROUPS + g]);
            float bw  = base[(side * DF_CONV_KERNEL + 0) * HIDDEN_DIM + d];
            float hv  = __half2float(hidden[(size_t)b * HIDDEN_DIM + d]);
            acc += (dyn + bw) * hv;
        }
        // tap = 1: previous token b-1 (zero-padded if b == 0)
        if (b > 0) {
            float dyn = __half2float(dynamic[((b * 2 + side) * DF_CONV_KERNEL + 1) * DF_CONV_GROUPS + g]);
            float bw  = base[(side * DF_CONV_KERNEL + 1) * HIDDEN_DIM + d];
            float hv  = __half2float(hidden[(size_t)(b - 1) * HIDDEN_DIM + d]);
            acc += (dyn + bw) * hv;
        }
        out[(size_t)b * HIDDEN_DIM + d] = __float2half(acc);
    }
}

void launch_dflash2_conv(
    const half* d_hidden,
    const half* d_dynamic,
    const float* d_base,
    half* d_out,
    int B,
    int side,
    cudaStream_t stream
) {
    dflash2_conv_kernel<<<B, 256, 0, stream>>>(d_hidden, d_dynamic, d_base, d_out, B, side);
}

__global__ void df_qk_norm_rope_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ d_pos,
    int M
) {
    // Grid: (M, DF_NUM_Q_HEADS + DF_NUM_KV_HEADS) = (M, 40)
    int m = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    int pos = d_pos[0] + m;
    bool is_q = (h < DF_NUM_Q_HEADS);

    half* vec = is_q
        ? (q + (size_t)m * DF_Q_DIM + h * DF_HEAD_DIM)
        : (k + (size_t)m * DF_KV_DIM + (h - DF_NUM_Q_HEADS) * DF_HEAD_DIM);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    // DFlash-2 uses LLAMA_ROPE_TYPE_NEOX: split halves (tid, tid + DF_HEAD_DIM/2)!
    const int half_d = DF_HEAD_DIM / 2; // 64
    float v0 = __half2float(vec[tid]);
    float v1 = __half2float(vec[tid + half_d]);
    float sq = v0 * v0 + v1 * v1;
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / float(DF_HEAD_DIM) + RMS_EPS);

    v0 = v0 * inv_rms * nw[tid];
    v1 = v1 * inv_rms * nw[tid + half_d];

    float freq = powf(ROPE_BASE, -float(2 * tid) / float(DF_HEAD_DIM));
    float angle = float(pos) * freq;
    float c_val, s_val;
    sincosf(angle, &s_val, &c_val);

    vec[tid]          = __float2half(v0 * c_val - v1 * s_val);
    vec[tid + half_d] = __float2half(v0 * s_val + v1 * c_val);
}

void launch_df_qk_norm_rope(
    half* d_q,
    half* d_k,
    const float* d_q_norm,
    const float* d_k_norm,
    const int* d_pos,
    int M,
    cudaStream_t stream
) {
    dim3 grid(M, DF_NUM_Q_HEADS + DF_NUM_KV_HEADS);
    df_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(d_q, d_k, d_q_norm, d_k_norm, d_pos, M);
}

__global__ void df_k_norm_rope_store_kernel(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int start_pos,
    int M
) {
    // Grid: (M, DF_NUM_KV_HEADS) = (M, 8), Block: 64
    int m = blockIdx.x;
    int kh = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + m;
    int slot = pos % SWA_WINDOW;

    const half* ks = k_in + (size_t)m * DF_KV_DIM + kh * DF_HEAD_DIM;
    const half* vs = v_in + (size_t)m * DF_KV_DIM + kh * DF_HEAD_DIM;
    half* kd = k_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;
    half* vd = v_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;

    // DFlash-2 uses LLAMA_ROPE_TYPE_NEOX: split halves (tid, tid + DF_HEAD_DIM/2)!
    const int half_d = DF_HEAD_DIM / 2; // 64
    float v0 = __half2float(ks[tid]);
    float v1 = __half2float(ks[tid + half_d]);
    float sq = v0 * v0 + v1 * v1;
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / float(DF_HEAD_DIM) + RMS_EPS);

    v0 = v0 * inv_rms * k_norm_w[tid];
    v1 = v1 * inv_rms * k_norm_w[tid + half_d];

    float freq = powf(ROPE_BASE, -float(2 * tid) / float(DF_HEAD_DIM));
    float angle = float(pos) * freq;
    float c_val, s_val;
    sincosf(angle, &s_val, &c_val);

    kd[tid]          = __float2half(v0 * c_val - v1 * s_val);
    kd[tid + half_d] = __float2half(v0 * s_val + v1 * c_val);
    vd[tid]          = vs[tid];
    vd[tid + half_d] = vs[tid + half_d];
}

void launch_df_k_norm_rope_store(
    const half* d_k,
    const half* d_v,
    const float* d_k_norm,
    half* d_k_cache,
    half* d_v_cache,
    int start_pos,
    int M,
    cudaStream_t stream
) {
    dim3 grid(M, DF_NUM_KV_HEADS);
    df_k_norm_rope_store_kernel<<<grid, 64, 0, stream>>>(
        d_k, d_v, d_k_norm, d_k_cache, d_v_cache, start_pos, M);
}

__global__ void df_noncausal_attention_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_block,
    const half* __restrict__ v_block,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int* __restrict__ d_pos,
    int B
) {
    // Grid: (B, DF_NUM_Q_HEADS=32), Block: 128 (4 warps)
    int m = blockIdx.x;
    int qh = blockIdx.y;
    int kh = qh / (DF_NUM_Q_HEADS / DF_NUM_KV_HEADS); // GQA 4:1
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int cur_pos = d_pos[0];

    const half* q_ptr = q + (size_t)m * DF_Q_DIM + qh * DF_HEAD_DIM;
    const float scale = 1.0f / sqrtf(float(DF_HEAD_DIM));
    float q0 = __half2float(q_ptr[lane * 4 + 0]) * scale;
    float q1 = __half2float(q_ptr[lane * 4 + 1]) * scale;
    float q2 = __half2float(q_ptr[lane * 4 + 2]) * scale;
    float q3 = __half2float(q_ptr[lane * 4 + 3]) * scale;

    int ctx_start = max(0, cur_pos - SWA_WINDOW + B);
    int ctx_len = max(0, cur_pos - ctx_start);
    int total_kv = ctx_len + B;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float max_s = -1e30f;
    float sum_e = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        const half* kc;
        const half* vc;
        if (idx < ctx_len) {
            int slot = (ctx_start + idx) % SWA_WINDOW;
            kc = k_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;
            vc = v_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;
        } else {
            int bi = idx - ctx_len;
            kc = k_block + (size_t)bi * DF_KV_DIM + kh * DF_HEAD_DIM;
            vc = v_block + (size_t)bi * DF_KV_DIM + kh * DF_HEAD_DIM;
        }

        float dot = q0 * __half2float(__ldg(&kc[lane * 4 + 0]))
                  + q1 * __half2float(__ldg(&kc[lane * 4 + 1]))
                  + q2 * __half2float(__ldg(&kc[lane * 4 + 2]))
                  + q3 * __half2float(__ldg(&kc[lane * 4 + 3]));
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffff, dot, 0);

        float new_max = fmaxf(max_s, dot);
        float alpha = expf(max_s - new_max);
        float p = expf(dot - new_max);

        o0 = o0 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 0]));
        o1 = o1 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 1]));
        o2 = o2 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 2]));
        o3 = o3 * alpha + p * __half2float(__ldg(&vc[lane * 4 + 3]));
        sum_e = sum_e * alpha + p;
        max_s = new_max;
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_o[4][DF_HEAD_DIM];
    if (lane == 0) { s_max[wid] = max_s; s_sum[wid] = sum_e; }
    s_o[wid][lane * 4 + 0] = o0;
    s_o[wid][lane * 4 + 1] = o1;
    s_o[wid][lane * 4 + 2] = o2;
    s_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    float gmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float w0 = expf(s_max[0] - gmax), w1 = expf(s_max[1] - gmax);
    float w2 = expf(s_max[2] - gmax), w3 = expf(s_max[3] - gmax);
    float denom = s_sum[0] * w0 + s_sum[1] * w1 + s_sum[2] * w2 + s_sum[3] * w3;
    float merged = (s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3) / denom;
    out[(size_t)m * DF_Q_DIM + qh * DF_HEAD_DIM + tid] = __float2half(merged);
}

// FlashAttention-2 Tensor Core MMA + Split-KV for DFlash-2 Non-Causal GQA 4:1 Attention (B=16)!
// Grid: (DF_NUM_KV_HEADS=8, num_splits=8) = 64 blocks, Block: 128 threads = 4 warps.
// Each block handles ALL 4 Q-heads x 16 tokens = 64 Q-rows sharing ONE KV tile load (64x fewer VRAM reads!)!
__global__ void df_noncausal_attention_mma_splitkv_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_block,
    const half* __restrict__ v_block,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ o_part,   // [DF_NUM_Q_HEADS, num_splits, 16, DF_HEAD_DIM]
    float* __restrict__ m_part,   // [DF_NUM_Q_HEADS, num_splits, 16]
    float* __restrict__ l_part,   // [DF_NUM_Q_HEADS, num_splits, 16]
    const int* __restrict__ d_pos,
    int B,
    int num_splits
) {
    int kh = blockIdx.x;   // 0..7
    int sp = blockIdx.y;   // 0..num_splits-1
    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3 (which of the 4 Q-heads for this KV head)
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7 (tokens gid and gid+8)
    int tid4 = lane & 3;   // 0..3

    int qh = kh * 4 + wid; // 0..31
    int cur_pos = d_pos[0];
    int ctx_start = max(0, cur_pos - SWA_WINDOW + B);
    int ctx_len = max(0, cur_pos - ctx_start);
    int total_kv = ctx_len + B;

    int chunk = ((total_kv + num_splits - 1) / num_splits + 31) & ~31;
    int s_start = sp * chunk;
    int s_end   = min(total_kv, s_start + chunk);

    size_t ml_base = ((size_t)qh * num_splits + sp) * 16;
    size_t o_base  = ml_base * DF_HEAD_DIM;

    if (s_start >= s_end) {
        if (tid4 == 0) {
            m_part[ml_base + gid]     = -1e30f; l_part[ml_base + gid]     = 0.0f;
            m_part[ml_base + gid + 8] = -1e30f; l_part[ml_base + gid + 8] = 0.0f;
        }
        return;
    }

    // Pre-load Q[16, 128] for head qh into MMA A-fragment registers ONCE!
    uint32_t q_reg[8][4];
    const float scale = 1.0f / sqrtf(float(DF_HEAD_DIM));
    const half* q_row0 = q + (size_t)gid * DF_Q_DIM + qh * DF_HEAD_DIM;
    const half* q_row8 = q + (size_t)(gid + 8) * DF_Q_DIM + qh * DF_HEAD_DIM;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int k0 = kt * 16 + tid4 * 2;
        int k8 = k0 + 8;
        __half2 h0 = __floats2half2_rn(__half2float(q_row0[k0]) * scale, __half2float(q_row0[k0 + 1]) * scale);
        __half2 h1 = __floats2half2_rn(__half2float(q_row8[k0]) * scale, __half2float(q_row8[k0 + 1]) * scale);
        __half2 h2 = __floats2half2_rn(__half2float(q_row0[k8]) * scale, __half2float(q_row0[k8 + 1]) * scale);
        __half2 h3 = __floats2half2_rn(__half2float(q_row8[k8]) * scale, __half2float(q_row8[k8 + 1]) * scale);
        q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
        q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
        q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
        q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
    }

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f; }
    float max0 = -1e30f, sum0 = 0.0f;
    float max8 = -1e30f, sum8 = 0.0f;

    __shared__ half s_K[32][DF_HEAD_DIM + 8];
    __shared__ half s_V[32][DF_HEAD_DIM + 8];

    for (int t_base = s_start; t_base < s_end; t_base += 32) {
        int tile_len = min(32, s_end - t_base);
        int total_f4 = tile_len * (DF_HEAD_DIM / 8); // up to 512 float4s across 128 threads = 4 iters
        for (int idx = tid; idx < total_f4; idx += 128) {
            int ti = idx >> 4;
            int ci = idx & 15;
            int kv_idx = t_base + ti;
            const half* kc;
            const half* vc;
            if (kv_idx < ctx_len) {
                int slot = (ctx_start + kv_idx) % SWA_WINDOW;
                kc = k_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;
                vc = v_cache + (size_t)slot * DF_KV_DIM + kh * DF_HEAD_DIM;
            } else {
                int bi = kv_idx - ctx_len;
                kc = k_block + (size_t)bi * DF_KV_DIM + kh * DF_HEAD_DIM;
                vc = v_block + (size_t)bi * DF_KV_DIM + kh * DF_HEAD_DIM;
            }
            reinterpret_cast<float4*>(s_K[ti])[ci] = __ldg(reinterpret_cast<const float4*>(kc) + ci);
            reinterpret_cast<float4*>(s_V[ti])[ci] = __ldg(reinterpret_cast<const float4*>(vc) + ci);
        }
        if (tile_len < 32) {
            int pad_f4 = (32 - tile_len) * (DF_HEAD_DIM / 8);
            float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int idx = tid; idx < pad_f4; idx += 128) {
                int ti = tile_len + (idx >> 4);
                int ci = idx & 15;
                reinterpret_cast<float4*>(s_K[ti])[ci] = z4;
                reinterpret_cast<float4*>(s_V[ti])[ci] = z4;
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K_tile[32, 128]^T
        float s0[4], s1[4], s2[4], s3[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int k_col0 = kt * 16 + tid4 * 2;
                int k_col8 = k_col0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][k_col0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][k_col8]);
                mma_m16n8k16_f16(d0, d1, d2, d3, q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
            int c0 = nt * 8 + tid4 * 2;
            int c1 = c0 + 1;
            s0[nt] = (c0 < tile_len) ? d0 : -1e30f;
            s1[nt] = (c1 < tile_len) ? d1 : -1e30f;
            s2[nt] = (c0 < tile_len) ? d2 : -1e30f;
            s3[nt] = (c1 < tile_len) ? d3 : -1e30f;
        }

        // 2. In-register Online Softmax
        float tmax0 = fmaxf(fmaxf(s0[0], s1[0]), fmaxf(s0[1], s1[1]));
        tmax0 = fmaxf(tmax0, fmaxf(fmaxf(s0[2], s1[2]), fmaxf(s0[3], s1[3])));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));

        float tmax8 = fmaxf(fmaxf(s2[0], s3[0]), fmaxf(s2[1], s3[1]));
        tmax8 = fmaxf(tmax8, fmaxf(fmaxf(s2[2], s3[2]), fmaxf(s2[3], s3[3])));
        tmax8 = fmaxf(tmax8, __shfl_xor_sync(0xffffffff, tmax8, 1));
        tmax8 = fmaxf(tmax8, __shfl_xor_sync(0xffffffff, tmax8, 2));

        float nm0 = fmaxf(max0, tmax0);
        float al0 = (max0 > -1e20f) ? __expf(max0 - nm0) : 0.0f;
        float nm8 = fmaxf(max8, tmax8);
        float al8 = (max8 > -1e20f) ? __expf(max8 - nm8) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o0[dt] *= al0; o1[dt] *= al0;
            o2[dt] *= al8; o3[dt] *= al8;
        }
        sum0 *= al0; max0 = nm0;
        sum8 *= al8; max8 = nm8;

        uint32_t p_reg[2][4];
        float tsum0 = 0.0f, tsum8 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int nt0 = kt * 2, nt1 = kt * 2 + 1;
            float p00 = (s0[nt0] > -1e20f) ? __expf(s0[nt0] - max0) : 0.0f;
            float p01 = (s1[nt0] > -1e20f) ? __expf(s1[nt0] - max0) : 0.0f;
            float p80 = (s2[nt0] > -1e20f) ? __expf(s2[nt0] - max8) : 0.0f;
            float p81 = (s3[nt0] > -1e20f) ? __expf(s3[nt0] - max8) : 0.0f;
            float p02 = (s0[nt1] > -1e20f) ? __expf(s0[nt1] - max0) : 0.0f;
            float p03 = (s1[nt1] > -1e20f) ? __expf(s1[nt1] - max0) : 0.0f;
            float p82 = (s2[nt1] > -1e20f) ? __expf(s2[nt1] - max8) : 0.0f;
            float p83 = (s3[nt1] > -1e20f) ? __expf(s3[nt1] - max8) : 0.0f;
            tsum0 += p00 + p01 + p02 + p03;
            tsum8 += p80 + p81 + p82 + p83;
            __half2 h0 = __floats2half2_rn(p00, p01);
            __half2 h1 = __floats2half2_rn(p80, p81);
            __half2 h2 = __floats2half2_rn(p02, p03);
            __half2 h3 = __floats2half2_rn(p82, p83);
            p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }
        tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xffffffff, tsum0, 2);
        tsum8 += __shfl_xor_sync(0xffffffff, tsum8, 1);
        tsum8 += __shfl_xor_sync(0xffffffff, tsum8, 2);
        sum0 += tsum0; sum8 += tsum8;

        // 3. O[16, 128] += P[16, 32] @ V_tile[32, 128]
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kv0 = kt * 16 + tid4 * 2;
            int kv8 = kv0 + 8;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d_col = dt * 8 + gid;
                __half2 v0 = __halves2half2(s_V[kv0][d_col], s_V[kv0 + 1][d_col]);
                __half2 v1 = __halves2half2(s_V[kv8][d_col], s_V[kv8 + 1][d_col]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&v0);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&v1);
                mma_m16n8k16_f16(o0[dt], o1[dt], o2[dt], o3[dt],
                                 p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
            }
        }
        __syncthreads();
    }

    if (tid4 == 0) {
        m_part[ml_base + gid]     = max0; l_part[ml_base + gid]     = sum0;
        m_part[ml_base + gid + 8] = max8; l_part[ml_base + gid + 8] = sum8;
    }
    float* op0 = o_part + o_base + gid * DF_HEAD_DIM;
    float* op8 = o_part + o_base + (gid + 8) * DF_HEAD_DIM;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int c0 = dt * 8 + tid4 * 2;
        op0[c0]     = o0[dt]; op0[c0 + 1] = o1[dt];
        op8[c0]     = o2[dt]; op8[c0 + 1] = o3[dt];
    }
}

__global__ void df_attention_splitkv_reduce_kernel(
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    half* __restrict__ out,
    int num_splits
) {
    int m = blockIdx.x;   // 0..15
    int qh = blockIdx.y;  // 0..31
    int d = threadIdx.x;  // 0..127

    float gmax = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        gmax = fmaxf(gmax, m_part[((size_t)qh * num_splits + sp) * 16 + m]);
    }
    float o_acc = 0.0f, l_acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        size_t ml_idx = ((size_t)qh * num_splits + sp) * 16 + m;
        float lp = l_part[ml_idx];
        if (lp > 0.0f) {
            float w = __expf(m_part[ml_idx] - gmax);
            l_acc += w * lp;
            o_acc += w * o_part[ml_idx * DF_HEAD_DIM + d];
        }
    }
    out[(size_t)m * DF_Q_DIM + qh * DF_HEAD_DIM + d] = __float2half(o_acc / l_acc);
}

void launch_df_attention(
    const half* d_q,
    const half* d_k_block,
    const half* d_v_block,
    const half* d_k_cache,
    const half* d_v_cache,
    half* d_out,
    const int* d_pos,
    int B,
    cudaStream_t stream,
    half* d_scratch
) {
    if (d_scratch && B == 16) {
        constexpr int num_splits = 8;
        uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch);
        size_t o_bytes  = (size_t)DF_NUM_Q_HEADS * num_splits * 16 * DF_HEAD_DIM * sizeof(float);
        size_t ml_bytes = (size_t)DF_NUM_Q_HEADS * num_splits * 16 * sizeof(float);
        o_bytes  = (o_bytes  + 255) & ~size_t(255);
        ml_bytes = (ml_bytes + 255) & ~size_t(255);
        float* d_o_part = reinterpret_cast<float*>(base);
        float* d_m_part = reinterpret_cast<float*>(base + o_bytes);
        float* d_l_part = reinterpret_cast<float*>(base + o_bytes + ml_bytes);

        dim3 grid1(DF_NUM_KV_HEADS, num_splits);
        df_noncausal_attention_mma_splitkv_kernel<<<grid1, 128, 0, stream>>>(
            d_q, d_k_block, d_v_block, d_k_cache, d_v_cache,
            d_o_part, d_m_part, d_l_part, d_pos, B, num_splits);

        dim3 grid2(B, DF_NUM_Q_HEADS);
        df_attention_splitkv_reduce_kernel<<<grid2, DF_HEAD_DIM, 0, stream>>>(
            d_o_part, d_m_part, d_l_part, d_out, num_splits);
    } else {
        dim3 grid(B, DF_NUM_Q_HEADS);
        df_noncausal_attention_kernel<<<grid, 128, 0, stream>>>(
            d_q, d_k_block, d_v_block, d_k_cache, d_v_cache, d_out, d_pos, B);
    }
}

__global__ void add_f16_kernel(const half* __restrict__ a, const half* __restrict__ b, half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __hadd(a[i], b[i]);
}

void launch_add_f16(const half* d_a, const half* d_b, half* d_out, size_t n, cudaStream_t stream) {
    int blks = (int)((n + 255) / 256);
    add_f16_kernel<<<blks, 256, 0, stream>>>(d_a, d_b, d_out, n);
}

// Top-16 logits per row (1 block of 256 threads per row: each warp keeps local top-16? Simpler:
// 16 rounds of block-argmax in shared memory with masking, OR warp-local top-1! Wait: 256 threads,
// each thread maintains its own top-1 -> 256 candidates -> 16 selection rounds on 256! Wait: what if
// 2 of the top-16 land in the same thread? Keep top-2 per thread (512 candidates) or 16 passes over
// TP_VOCAB_SIZE? Actually 1 pass maintaining top-4 per thread (1024 candidates) + 16 rounds of block max!
// Probability of >=5 of top-16 landing in 1 of 256 strided threads is < 10^-9!)
__global__ void topk16_logits_kernel(
    const half* __restrict__ logits,
    int* __restrict__ topk_idx,
    float* __restrict__ topk_val,
    int M,
    int vocab_offset,
    float logit_scale,
    int local_vocab
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    const half* row = logits + (size_t)m * local_vocab;

    // Each thread keeps its own top-4!
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   ti[4] = {0, 0, 0, 0};

    for (int i = tid; i < local_vocab; i += 256) {
        float v = __half2float(row[i]) * logit_scale;
        if (v > tv[3]) {
            tv[3] = v; ti[3] = i;
            if (tv[3] > tv[2]) { float fv = tv[2]; tv[2] = tv[3]; tv[3] = fv; int fi = ti[2]; ti[2] = ti[3]; ti[3] = fi; }
            if (tv[2] > tv[1]) { float fv = tv[1]; tv[1] = tv[2]; tv[2] = fv; int fi = ti[1]; ti[1] = ti[2]; ti[2] = fi; }
            if (tv[1] > tv[0]) { float fv = tv[0]; tv[0] = tv[1]; tv[1] = fv; int fi = ti[0]; ti[0] = ti[1]; ti[1] = fi; }
        }
    }

    __shared__ float s_v[1024];
    __shared__ int   s_i[1024];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s_v[tid * 4 + k] = tv[k];
        s_i[tid * 4 + k] = ti[k];
    }
    __syncthreads();

    // Thread 0..255 collaboratively pick top-16 via 16 parallel block reductions
    __shared__ float r_v[256];
    __shared__ int   r_i[256];
    for (int sel = 0; sel < 16; ++sel) {
        // Each thread scans 4 entries in s_v
        float bv = -1e30f;
        int   bp = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int pos = tid * 4 + k;
            if (s_v[pos] > bv) { bv = s_v[pos]; bp = pos; }
        }
        r_v[tid] = bv;
        r_i[tid] = bp;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (r_v[tid + stride] > r_v[tid]) {
                    r_v[tid] = r_v[tid + stride];
                    r_i[tid] = r_i[tid + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win_pos = r_i[0];
            topk_val[m * 16 + sel] = r_v[0];
            topk_idx[m * 16 + sel] = s_i[win_pos] + vocab_offset;
            s_v[win_pos] = -1e30f;
        }
        __syncthreads();
    }
}

void launch_topk16_logits(
    const half* d_logits,
    int* d_topk_idx,
    float* d_topk_val,
    int M,
    int vocab_offset,
    float logit_scale,
    cudaStream_t stream,
    int local_vocab
) {
    topk16_logits_kernel<<<M, 256, 0, stream>>>(d_logits, d_topk_idx, d_topk_val, M, vocab_offset, logit_scale, local_vocab);
}

__global__ void add_pos_kernel(int* d_pos, int delta) {
    if (threadIdx.x == 0) d_pos[0] += delta;
}

void launch_add_pos(int* d_pos, int delta, cudaStream_t stream) {
    add_pos_kernel<<<1, 1, 0, stream>>>(d_pos, delta);
}

} // namespace glimmer

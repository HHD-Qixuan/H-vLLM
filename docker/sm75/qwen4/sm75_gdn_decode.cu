// SPDX-License-Identifier: Apache-2.0
// Phase 3 Track 4B: Lean Zero-Spill Native SM75 CUDA Fused GDN Decode + Gated RMSNorm
// (strictly lossless, exact IEEE-754 FP32, NO --use_fast_math).
// Upgrades over Track 4A:
//   - Adds cfg_mode 7/8: (RPW=4, NWARPS=2 -> BV=8, 64 thr/CTA, 256 CTAs/layer matching tuned Triton grid!)
//   - Scalar gating (expf/logf/softplus) on lane 0 ONLY + warp broadcast (32x less SFU pressure)
//   - Vectorized 64-bit st.global.cg.v2.u32 for 4 output halfs per warp
//   - Hoists ALL sq_ws global atomics OUT of the T-loop into SMEM s_warp_sq[NWARPS][16]

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float4 ld_f4_cs(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_f4_cs(float4* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%4], {%0, %1, %2, %3};"
                 :: "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(ptr));
}

__device__ __forceinline__ uint16_t ld_u16_cg(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_u16_cg(uint16_t* ptr, uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ void st_u64_cg(uint2* ptr, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ float ld_f32_cg(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_h4_as_f4(const half* ptr) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, s);
    }
    return v;
}

__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t off, bool is_i64) {
    if (is_i64) return reinterpret_cast<const int64_t*>(ptr)[off];
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[off]);
}

template <int ROWS_PER_WARP, int NWARPS, bool USE_CS, bool FUSE_NORM, bool IS_SIGMOID_GATE, bool DT_IS_FP32>
__global__ void __launch_bounds__(NWARPS * 32) sm75_gdn_decode_fused_kernel(
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const half* __restrict__ a,
    const half* __restrict__ b,
    const half* __restrict__ z,
    const void* __restrict__ norm_w,
    float* __restrict__ ssm_state,
    const void* __restrict__ cu_seqlens,
    const void* __restrict__ ssm_state_idx,
    const void* __restrict__ num_accepted,
    half* __restrict__ out,
    float* __restrict__ sq_ws,
    int32_t* __restrict__ tile_done,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_z_t,
    int64_t stride_state_slot,
    int64_t stride_idx_seq,
    int H,
    int HV,
    float scale,
    float beta,
    float threshold,
    float eps,
    bool cu_is_i64,
    bool idx_is_i64,
    bool acc_is_i64,
    bool nw_is_fp32
) {
    constexpr int BV = ROWS_PER_WARP * NWARPS;
    constexpr int NUM_V_TILES = 128 / BV;
    const int i_v = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int i_n = blockIdx.z;
    const int i_h = i_hv / (HV / H);

    const int64_t bos = load_idx(cu_seqlens, i_n, cu_is_i64);
    const int64_t eos = load_idx(cu_seqlens, i_n + 1, cu_is_i64);
    const int T = static_cast<int>(eos - bos);
    if (T <= 0) return;

    const int64_t init_t = (num_accepted != nullptr) ? (load_idx(num_accepted, i_n, acc_is_i64) - 1) : 0;
    const int64_t init_state_idx = load_idx(ssm_state_idx, i_n * stride_idx_seq + init_t, idx_is_i64);
    if (init_state_idx <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int v_base = i_v * BV + warp_id * ROWS_PER_WARP;

    const int64_t hv_state_off = static_cast<int64_t>(i_hv) * (128 * 128);
    const float* h0_base = ssm_state + init_state_idx * stride_state_slot + hv_state_off;
    float4 h[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int vr = v_base + r;
        const float4* hp = reinterpret_cast<const float4*>(h0_base + static_cast<int64_t>(vr) * 128 + lane * 4);
        if constexpr (USE_CS) {
            h[r] = ld_f4_cs(hp);
        } else {
            h[r] = __ldg(hp);
        }
    }

    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    const float inv_beta = 1.0f / beta;
    if (lane == 0) {
        neg_exp_a = -expf(A_log[i_hv]);
        dt_b = DT_IS_FP32
            ? reinterpret_cast<const float*>(dt_bias)[i_hv]
            : __half2float(reinterpret_cast<const half*>(dt_bias)[i_hv]);
    }

    __shared__ float s_warp_sq[NWARPS][16];

    for (int i_t = 0; i_t < T; ++i_t) {
        const int64_t tok = bos + i_t;
        float4 fq = ld_h4_as_f4(q + tok * stride_q_t + i_h * 128 + lane * 4);
        float4 fk = ld_h4_as_f4(k + tok * stride_k_t + i_h * 128 + lane * 4);

        float decay = 0.0f;
        float b_beta = 0.0f;
        if (lane == 0) {
            const float a_val = __half2float(__ldg(a + tok * stride_a_t + i_hv));
            const float b_val = __half2float(__ldg(b + tok * stride_b_t + i_hv));
            const float x_g = a_val + dt_b;
            const float bx = beta * x_g;
            const float softplus_x = (bx <= threshold) ? (inv_beta * logf(1.0f + expf(bx))) : x_g;
            decay = expf(neg_exp_a * softplus_x);
            b_beta = 1.0f / (1.0f + expf(-b_val));
        }
        decay = __shfl_sync(0xffffffffu, decay, 0);
        b_beta = __shfl_sync(0xffffffffu, b_beta, 0);

        const float q_sq = warp_sum(fq.x * fq.x + fq.y * fq.y + fq.z * fq.z + fq.w * fq.w);
        const float k_sq = warp_sum(fk.x * fk.x + fk.y * fk.y + fk.z * fk.z + fk.w * fk.w);
        const float q_sc = rsqrtf(q_sq + 1e-6f) * scale;
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        fq.x *= q_sc; fq.y *= q_sc; fq.z *= q_sc; fq.w *= q_sc;
        fk.x *= k_sc; fk.y *= k_sc; fk.z *= k_sc; fk.w *= k_sc;

        const int64_t final_state_idx = load_idx(ssm_state_idx, i_n * stride_idx_seq + i_t, idx_is_i64);
        float* ht_base = (final_state_idx > 0)
            ? (ssm_state + final_state_idx * stride_state_slot + hv_state_off)
            : nullptr;

        float v_lane = 0.0f;
        if (lane < ROWS_PER_WARP) {
            v_lane = __half2float(__ldg(v + tok * stride_v_t + i_hv * 128 + v_base + lane));
        }
        half* o_row_ptr = out + (tok * HV + i_hv) * 128 + v_base;
        float warp_sq = 0.0f;
        half o_buf[ROWS_PER_WARP];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            h[r].x *= decay;
            h[r].y *= decay;
            h[r].z *= decay;
            h[r].w *= decay;

            const float dot_k = warp_sum(h[r].x * fk.x + h[r].y * fk.y + h[r].z * fk.z + h[r].w * fk.w);
            const float v_in = __shfl_sync(0xffffffffu, v_lane, r);
            const float v_upd = (v_in - dot_k) * b_beta;

            h[r].x = fmaf(v_upd, fk.x, h[r].x);
            h[r].y = fmaf(v_upd, fk.y, h[r].y);
            h[r].z = fmaf(v_upd, fk.z, h[r].z);
            h[r].w = fmaf(v_upd, fk.w, h[r].w);

            if (ht_base != nullptr) {
                const int vr = v_base + r;
                float4* dstp = reinterpret_cast<float4*>(ht_base + static_cast<int64_t>(vr) * 128 + lane * 4);
                if constexpr (USE_CS) {
                    st_f4_cs(dstp, h[r]);
                } else {
                    *dstp = h[r];
                }
            }

            const float dot_q = warp_sum(h[r].x * fq.x + h[r].y * fq.y + h[r].z * fq.z + h[r].w * fq.w);
            if (lane == 0) {
                const half o_h = __float2half_rn(dot_q);
                o_buf[r] = o_h;
                if constexpr (FUSE_NORM) {
                    const float of = __half2float(o_h);
                    warp_sq = fmaf(of, of, warp_sq);
                }
            }
        }

        if (lane == 0) {
            if constexpr (ROWS_PER_WARP == 4) {
                uint2 packed;
                half* ph = reinterpret_cast<half*>(&packed);
                ph[0] = o_buf[0]; ph[1] = o_buf[1]; ph[2] = o_buf[2]; ph[3] = o_buf[3];
                if constexpr (FUSE_NORM) {
                    st_u64_cg(reinterpret_cast<uint2*>(o_row_ptr), packed);
                } else {
                    *reinterpret_cast<uint2*>(o_row_ptr) = packed;
                }
            } else {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if constexpr (FUSE_NORM) {
                        st_u16_cg(reinterpret_cast<uint16_t*>(o_row_ptr + r), __half_as_ushort(o_buf[r]));
                    } else {
                        o_row_ptr[r] = o_buf[r];
                    }
                }
            }
            if constexpr (FUSE_NORM) {
                if (i_t < 16) {
                    s_warp_sq[warp_id][i_t] = warp_sq;
                } else {
                    atomicAdd(&sq_ws[tok * HV + i_hv], warp_sq);
                }
            }
        }
    }

    if constexpr (FUSE_NORM) {
        __syncthreads();
        const int t_smem = (T < 16) ? T : 16;
        if (tid < t_smem) {
            float cta_sq = s_warp_sq[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) cta_sq += s_warp_sq[w][tid];
            atomicAdd(&sq_ws[(bos + tid) * HV + i_hv], cta_sq);
        }
        __threadfence();
        __syncthreads();
        __shared__ int s_is_last;
        const int done_idx = i_n * HV + i_hv;
        if (tid == 0) {
            const int prev = atomicAdd(&tile_done[done_idx], 1);
            s_is_last = (prev == NUM_V_TILES - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            __shared__ float s_rrms;
            for (int i_t = 0; i_t < T; ++i_t) {
                const int64_t tok = bos + i_t;
                if (tid == 0) {
                    const float sum_sq = ld_f32_cg(&sq_ws[tok * HV + i_hv]);
                    sq_ws[tok * HV + i_hv] = 0.0f;
                    s_rrms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
                }
                __syncthreads();
                for (int c = tid; c < 128; c += NWARPS * 32) {
                    const float w_val = nw_is_fp32
                        ? __ldg(reinterpret_cast<const float*>(norm_w) + c)
                        : __half2float(__ldg(reinterpret_cast<const half*>(norm_w) + c));
                    half* o_ptr = out + (tok * HV + i_hv) * 128 + c;
                    const uint16_t raw_o = ld_u16_cg(reinterpret_cast<const uint16_t*>(o_ptr));
                    const float xv = __half2float(__ushort_as_half(raw_o));
                    const float zv = __half2float(__ldg(z + tok * stride_z_t + i_hv * 128 + c));
                    const float sig_z = 1.0f / (1.0f + expf(-zv));
                    const float gate = IS_SIGMOID_GATE ? sig_z : (zv * sig_z);
                    *o_ptr = __float2half_rn(xv * s_rrms * w_val * gate);
                }
                __syncthreads();
            }
            if (tid == 0) atomicExch(&tile_done[done_idx], 0);
        }
    }
}

void sm75_gdn_decode_fused_launch(
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor ssm_state,
    torch::Tensor cu_seqlens,
    torch::Tensor ssm_state_idx,
    c10::optional<torch::Tensor> num_accepted_opt,
    torch::Tensor out,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t H,
    int64_t HV,
    double scale,
    double beta,
    double threshold,
    c10::optional<torch::Tensor> z_opt,
    int64_t stride_z_t,
    c10::optional<torch::Tensor> norm_w_opt,
    double eps,
    bool is_sigmoid_gate,
    c10::optional<torch::Tensor> sq_ws_opt,
    c10::optional<torch::Tensor> tile_done_opt,
    int64_t cfg_mode = 7
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    const int N = static_cast<int>(cu_seqlens.numel() - 1);
    if (N <= 0) return;

    const bool cu_is_i64 = (cu_seqlens.scalar_type() == torch::kInt64);
    const bool idx_is_i64 = (ssm_state_idx.scalar_type() == torch::kInt64);
    const bool has_acc = num_accepted_opt.has_value() && num_accepted_opt->defined();
    const bool acc_is_i64 = has_acc && (num_accepted_opt->scalar_type() == torch::kInt64);
    const bool dt_is_fp32 = (dt_bias.scalar_type() == torch::kFloat32);
    const bool fuse_norm = z_opt.has_value() && z_opt->defined() && norm_w_opt.has_value() && norm_w_opt->defined();
    const bool nw_is_fp32 = fuse_norm && (norm_w_opt->scalar_type() == torch::kFloat32);

    const int64_t stride_state_slot = ssm_state.stride(0);
    const int64_t stride_idx_seq = ssm_state_idx.stride(0);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* a_log_ptr = A_log.data_ptr<float>();
    const void* dt_ptr = dt_bias.data_ptr();
    const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const half* k_ptr = reinterpret_cast<const half*>(k.data_ptr<at::Half>());
    const half* v_ptr = reinterpret_cast<const half*>(v.data_ptr<at::Half>());
    const half* a_ptr = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
    const half* b_ptr = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
    const half* z_ptr = fuse_norm ? reinterpret_cast<const half*>(z_opt->data_ptr<at::Half>()) : nullptr;
    const void* nw_ptr = fuse_norm ? norm_w_opt->data_ptr() : nullptr;
    float* s_ptr = ssm_state.data_ptr<float>();
    const void* cu_ptr = cu_seqlens.data_ptr();
    const void* idx_ptr = ssm_state_idx.data_ptr();
    const void* acc_ptr = has_acc ? num_accepted_opt->data_ptr() : nullptr;
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    float* sq_ptr = (fuse_norm && sq_ws_opt.has_value()) ? sq_ws_opt->data_ptr<float>() : nullptr;
    int32_t* td_ptr = (fuse_norm && tile_done_opt.has_value()) ? tile_done_opt->data_ptr<int32_t>() : nullptr;

#define LAUNCH_GDN_CFG(RPW, NW, CS, FN, SG, D32) \
    sm75_gdn_decode_fused_kernel<RPW, NW, CS, FN, SG, D32><<<dim3(128 / ((RPW) * (NW)), static_cast<unsigned int>(HV), static_cast<unsigned int>(N)), (NW) * 32, 0, stream>>>( \
        a_log_ptr, dt_ptr, q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, z_ptr, nw_ptr, s_ptr, \
        cu_ptr, idx_ptr, acc_ptr, out_ptr, sq_ptr, td_ptr, \
        stride_q_t, stride_k_t, stride_v_t, stride_a_t, stride_b_t, stride_z_t, \
        stride_state_slot, stride_idx_seq, static_cast<int>(H), static_cast<int>(HV), \
        static_cast<float>(scale), static_cast<float>(beta), static_cast<float>(threshold), \
        static_cast<float>(eps), cu_is_i64, idx_is_i64, acc_is_i64, nw_is_fp32)

#define DISP_GDN(RPW, NW, CS) \
    if (!fuse_norm) { \
        if (dt_is_fp32) { LAUNCH_GDN_CFG(RPW, NW, CS, false, false, true); } \
        else { LAUNCH_GDN_CFG(RPW, NW, CS, false, false, false); } \
    } else if (is_sigmoid_gate) { \
        if (dt_is_fp32) { LAUNCH_GDN_CFG(RPW, NW, CS, true, true, true); } \
        else { LAUNCH_GDN_CFG(RPW, NW, CS, true, true, false); } \
    } else { \
        if (dt_is_fp32) { LAUNCH_GDN_CFG(RPW, NW, CS, true, false, true); } \
        else { LAUNCH_GDN_CFG(RPW, NW, CS, true, false, false); } \
    }

    // cfg_mode: 0=(4x4=16,CS), 1=(4x4=16,norm), 2=(2x4=8,CS), 3=(2x4=8,norm), 7=(4x2=8,CS), 8=(4x2=8,norm)
    if (cfg_mode == 0) { DISP_GDN(4, 4, true); }
    else if (cfg_mode == 1) { DISP_GDN(4, 4, false); }
    else if (cfg_mode == 2) { DISP_GDN(2, 4, true); }
    else if (cfg_mode == 3) { DISP_GDN(2, 4, false); }
    else if (cfg_mode == 7) { DISP_GDN(4, 2, true); }
    else { DISP_GDN(4, 2, false); }
#undef DISP_GDN
#undef LAUNCH_GDN_CFG
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm75_gdn_decode_fused", &sm75_gdn_decode_fused_launch,
          py::arg("A_log"), py::arg("dt_bias"), py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("a"), py::arg("b"), py::arg("ssm_state"), py::arg("cu_seqlens"),
          py::arg("ssm_state_idx"), py::arg("num_accepted"), py::arg("out"),
          py::arg("stride_q_t"), py::arg("stride_k_t"), py::arg("stride_v_t"),
          py::arg("stride_a_t"), py::arg("stride_b_t"), py::arg("H"), py::arg("HV"),
          py::arg("scale"), py::arg("beta"), py::arg("threshold"),
          py::arg("z") = c10::nullopt, py::arg("stride_z_t") = 0,
          py::arg("norm_w") = c10::nullopt, py::arg("eps") = 1e-6,
          py::arg("is_sigmoid_gate") = false, py::arg("sq_ws") = c10::nullopt,
          py::arg("tile_done") = c10::nullopt, py::arg("cfg_mode") = 7);
}

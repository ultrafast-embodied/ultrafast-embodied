// In-tree Hopper (SM90a) CUDA kernels for Qwen3.8-27B on vLLM 0.28.0:
//   1. Generalized fused_gdn_decode_post_conv_mtp_h100 supporting HV/H = 3 (Qwen3.8-27B: HV=48, H=16)
//      as well as HV/H = 8 and any HV % H == 0, unlocking cp.async double-buffered C++ GDN MTP decode
//      + gating + L2 norm + RMSNormGated across all 48 GDN layers.
//   2. Hopper SM90 NVSwitch One-Shot Fused AllReduce + Residual Add + GemmaRMSNorm (1.0f + gamma)
//      supporting TP in {2, 4, 8} on a FlashInfer MNNVL Lamport multicast workspace.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace h100_gdn {

template <typename StateT>
__device__ __forceinline__ void cp_async_16b(StateT* smem_ptr, const StateT* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <typename StateT, int ChunkV, int DimK, int Stages>
__device__ __forceinline__ void copy_state_chunk(StateT* shared_state, const StateT* state, int chunk,
                                                 int thread, int threads) {
  constexpr int kElementsPerCopy = 16 / sizeof(StateT);
  constexpr int kCopiesPerChunk = ChunkV * DimK / kElementsPerCopy;
  const int stage = chunk % Stages;
  for (int copy = thread; copy < kCopiesPerChunk; copy += threads) {
    const int element = copy * kElementsPerCopy;
    cp_async_16b(shared_state + stage * ChunkV * DimK + element, state + chunk * ChunkV * DimK + element);
  }
  cp_async_commit();
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* state);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* state) {
  return *reinterpret_cast<const float4*>(state);
}

template <>
__device__ __forceinline__ float4 load_state4<__nv_bfloat16>(const __nv_bfloat16* state) {
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(state);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(state + 2);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y), __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* state, float4 value);

template <>
__device__ __forceinline__ void store_state4<float>(float* state, float4 value) {
  *reinterpret_cast<float4*>(state) = value;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(__nv_bfloat16* state, float4 value) {
  *reinterpret_cast<__nv_bfloat162*>(state) = __floats2bfloat162_rn(value.x, value.y);
  *reinterpret_cast<__nv_bfloat162*>(state + 2) = __floats2bfloat162_rn(value.z, value.w);
}

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kMaxMtpTokens = 8;
constexpr int kSplitV = 8;
constexpr int kSplitRows = kDimV / kSplitV;  // 16 rows per CTA -> 2 rows per warp
constexpr int kSplitRowsPerWarp = kSplitRows / kWarps;  // 2
constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct GdnDecodeStrides {
  int64_t mixed_row;
  int64_t a_row;
  int64_t b_row;
  int64_t gate_row;
  int64_t state_slot;
};

__device__ __forceinline__ float sigmoid_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_fast(float x) { return x * sigmoid_fast(x); }
__device__ __forceinline__ float softplus_fast(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head, int dt_bias_type) {
  if (dt_bias_type == kDtBiasBFloat16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[head]);
  }
  if (dt_bias_type == kDtBiasFloat16) {
    return __half2float(static_cast<const __half*>(dt_bias)[head]);
  }
  return static_cast<const float*>(dt_bias)[head];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

template <typename StateT, int VPerK>
__global__ __launch_bounds__(kThreads, 2) void gdn_decode_post_conv_mtp_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state,
    const __nv_bfloat16* __restrict__ output_gate,
    const void* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int H,
    int HV,
    int v_per_k_runtime,
    int state_indices_width,
    int dt_bias_type,
    bool norm_weight_is_bf16,
    float scale,
    float norm_eps,
    GdnDecodeStrides strides) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0) {
    return;
  }

  const int accepted = num_accepted_tokens[request];
  const int source_slot =
      accepted > 0 && accepted <= state_indices_width
          ? state_indices[request * state_indices_width + accepted - 1]
          : 0;
  if (source_slot <= 0 || num_tokens > kMaxMtpTokens) {
    for (int linear = tid; linear < num_tokens * kDimV; linear += kThreads) {
      const int token = bos + linear / kDimV;
      const int value = linear % kDimV;
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(0.0f);
    }
    return;
  }

  const int key_head = (VPerK > 0) ? (value_head / VPerK) : (value_head / v_per_k_runtime);
  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxMtpTokens][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxMtpTokens][kDimV];
  __shared__ __nv_bfloat16 shared_out[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxMtpTokens];
  __shared__ float shared_beta[kMaxMtpTokens];

  StateT* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot + value_head * kDimV * kDimK;
  copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, 0, tid, kThreads);

  if (warp < num_tokens) {
    const int t = warp;
    const int token = bos + t;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] = __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] = __bfloat162float(mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      shared_v[t][dim] = mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + dim];
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_q[t][dim] = q_values[i] * q_scale;
      shared_k[t][dim] = k_values[i] * k_scale;
    }
    if (lane == 0) {
      const float a_value = __bfloat162float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value = __bfloat162float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g = -__expf(a_log[value_head]) *
                      softplus_fast(a_value + load_dt_bias(dt_bias, value_head, dt_bias_type));
      shared_decay[t] = __expf(g);
      shared_beta[t] = sigmoid_fast(b_value);
    }
  }
  __syncthreads();

  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }

#pragma unroll
  for (int chunk = 0; chunk < kNumChunks; ++chunk) {
    cp_async_wait_all();
    __syncthreads();
    if (chunk + 1 < kNumChunks) {
      copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, chunk + 1, tid, kThreads);
    }

    float h[kRowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float4 state_value = load_state4(&shared_state[chunk & 1][rows[row]][k_base]);
      h[row][0] = state_value.x;
      h[row][1] = state_value.y;
      h[row][2] = state_value.z;
      h[row][3] = state_value.w;
    }

    for (int t = 0; t < num_tokens; ++t) {
      const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
      const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
      const float q_values[4] = {q4.x, q4.y, q4.z, q4.w};
      const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};

      float dot_hk[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] *= shared_decay[t];
          dot_hk[row] += h[row][i] * k_values[i];
        }
      }
      const Sum2 dot_hk_01 = warp_reduce_sum_pair(dot_hk[0], dot_hk[1]);
      const Sum2 dot_hk_23 = warp_reduce_sum_pair(dot_hk[2], dot_hk[3]);
      const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y, dot_hk_23.x, dot_hk_23.y};

      float dot_hq[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
        const int value = chunk * kChunkV + rows[row];
        const float delta = (__bfloat162float(shared_v[t][value]) - reduced_hk[row]) * shared_beta[t];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] += k_values[i] * delta;
          dot_hq[row] += h[row][i] * q_values[i];
        }
      }
      const Sum2 dot_hq_01 = warp_reduce_sum_pair(dot_hq[0], dot_hq[1]);
      const Sum2 dot_hq_23 = warp_reduce_sum_pair(dot_hq[2], dot_hq[3]);
      if (lane == 0) {
        shared_out[t][chunk * kChunkV + rows[0]] = __float2bfloat16(dot_hq_01.x);
        shared_out[t][chunk * kChunkV + rows[1]] = __float2bfloat16(dot_hq_01.y);
        shared_out[t][chunk * kChunkV + rows[2]] = __float2bfloat16(dot_hq_23.x);
        shared_out[t][chunk * kChunkV + rows[3]] = __float2bfloat16(dot_hq_23.y);
      }

      const int destination_slot = state_indices[request * state_indices_width + t];
      if (destination_slot > 0) {
        StateT* destination_state =
            state + static_cast<int64_t>(destination_slot) * strides.state_slot + value_head * kDimV * kDimK;
#pragma unroll
        for (int row = 0; row < kRowsPerWarp; ++row) {
          const int value = chunk * kChunkV + rows[row];
          store_state4(destination_state + value * kDimK + k_base,
                       make_float4(h[row][0], h[row][1], h[row][2], h[row][3]));
        }
      }
    }
  }
  __syncthreads();

  if (warp < num_tokens) {
    const int t = warp;
    float output_values[4];
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int value = lane + i * 32;
      output_values[i] = __bfloat162float(shared_out[t][value]);
      sum_square += output_values[i] * output_values[i];
    }
    sum_square = warp_reduce_sum(sum_square);
    const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
    const int token = bos + t;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int value = lane + i * 32;
      const float gate = silu_fast(__bfloat162float(
          output_gate[static_cast<int64_t>(token) * strides.gate_row + value_head * kDimV + value]));
      const float weight = norm_weight_is_bf16
                               ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_weight)[value])
                               : static_cast<const float*>(norm_weight)[value];
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(output_values[i] * rstd * weight * gate);
    }
  }
}

// High-occupancy Split-V=8 GDN MTP decode kernel for low/mid batch sizes (e.g. B=1..12 on TP=8).
// Splits V=128 across 8 CTAs (16 rows each, 2 rows/warp = 8 floats/thread held completely in registers),
// multiplying SM parallelism 8x on H100 (48 CTAs vs 6 CTAs at B=1) with zero chunk-loop syncs.
template <typename StateT, int VPerK>
__global__ __launch_bounds__(kThreads, 4) void gdn_decode_post_conv_mtp_splitv_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state,
    __nv_bfloat16* __restrict__ unnormed_out,
    int H,
    int HV,
    int v_per_k_runtime,
    int state_indices_width,
    int dt_bias_type,
    float scale,
    GdnDecodeStrides strides) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int v_split = blockIdx.z;
  const int v_start = v_split * kSplitRows;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0) {
    return;
  }

  const int accepted = num_accepted_tokens[request];
  const int source_slot =
      accepted > 0 && accepted <= state_indices_width
          ? state_indices[request * state_indices_width + accepted - 1]
          : 0;
  if (source_slot <= 0 || num_tokens > kMaxMtpTokens) {
    for (int linear = tid; linear < num_tokens * kSplitRows; linear += kThreads) {
      const int token = bos + linear / kSplitRows;
      const int value = v_start + (linear % kSplitRows);
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      unnormed_out[out_offset] = __float2bfloat16(0.0f);
    }
    return;
  }

  const int key_head = (VPerK > 0) ? (value_head / VPerK) : (value_head / v_per_k_runtime);
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxMtpTokens][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxMtpTokens][kSplitRows];
  __shared__ float shared_decay[kMaxMtpTokens];
  __shared__ float shared_beta[kMaxMtpTokens];

  if (warp < num_tokens) {
    const int t = warp;
    const int token = bos + t;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] = __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] = __bfloat162float(mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    if (lane < kSplitRows) {
      shared_v[t][lane] = mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + v_start + lane];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_q[t][dim] = q_values[i] * q_scale;
      shared_k[t][dim] = k_values[i] * k_scale;
    }
    if (lane == 0) {
      const float a_value = __bfloat162float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value = __bfloat162float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g = -__expf(a_log[value_head]) *
                      softplus_fast(a_value + load_dt_bias(dt_bias, value_head, dt_bias_type));
      shared_decay[t] = __expf(g);
      shared_beta[t] = sigmoid_fast(b_value);
    }
  }
  __syncthreads();

  const int k_base = lane * 4;
  const int row0 = warp;
  const int row1 = warp + kWarps;
  const int v0 = v_start + row0;
  const int v1 = v_start + row1;

  StateT* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot + value_head * kDimV * kDimK;
  const float4 s0 = load_state4(source_state + v0 * kDimK + k_base);
  const float4 s1 = load_state4(source_state + v1 * kDimK + k_base);
  float h0[4] = {s0.x, s0.y, s0.z, s0.w};
  float h1[4] = {s1.x, s1.y, s1.z, s1.w};

  for (int t = 0; t < num_tokens; ++t) {
    const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
    const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
    const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
    const float dec = shared_decay[t];
    const float bet = shared_beta[t];

    float dhk0 = 0.0f;
    float dhk1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h0[i] *= dec;
      h1[i] *= dec;
      dhk0 += h0[i] * kv[i];
      dhk1 += h1[i] * kv[i];
    }
    const Sum2 dhk = warp_reduce_sum_pair(dhk0, dhk1);
    const float delta0 = (__bfloat162float(shared_v[t][row0]) - dhk.x) * bet;
    const float delta1 = (__bfloat162float(shared_v[t][row1]) - dhk.y) * bet;

    float dhq0 = 0.0f;
    float dhq1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h0[i] += kv[i] * delta0;
      h1[i] += kv[i] * delta1;
      dhq0 += h0[i] * qv[i];
      dhq1 += h1[i] * qv[i];
    }
    const Sum2 dhq = warp_reduce_sum_pair(dhq0, dhq1);
    if (lane == 0) {
      const int64_t tok_head_base = (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV;
      unnormed_out[tok_head_base + v0] = __float2bfloat16(dhq.x);
      unnormed_out[tok_head_base + v1] = __float2bfloat16(dhq.y);
    }

    const int destination_slot = state_indices[request * state_indices_width + t];
    if (destination_slot > 0) {
      StateT* dst_state =
          state + static_cast<int64_t>(destination_slot) * strides.state_slot + value_head * kDimV * kDimK;
      store_state4(dst_state + v0 * kDimK + k_base, make_float4(h0[0], h0[1], h0[2], h0[3]));
      store_state4(dst_state + v1 * kDimK + k_base, make_float4(h1[0], h1[1], h1[2], h1[3]));
    }
  }
}

__global__ __launch_bounds__(kThreads) void gdn_rmsnorm_gated_epilogue_kernel(
    const __nv_bfloat16* __restrict__ unnormed_out,
    const __nv_bfloat16* __restrict__ output_gate,
    const void* __restrict__ norm_weight,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ state_indices,
    const int* __restrict__ num_accepted_tokens,
    __nv_bfloat16* __restrict__ out,
    int HV,
    int state_indices_width,
    bool norm_weight_is_bf16,
    float norm_eps,
    int64_t gate_row_stride) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0 || warp >= num_tokens) {
    return;
  }

  const int accepted = num_accepted_tokens[request];
  const int source_slot =
      accepted > 0 && accepted <= state_indices_width
          ? state_indices[request * state_indices_width + accepted - 1]
          : 0;
  const int token = bos + warp;
  if (source_slot <= 0 || num_tokens > kMaxMtpTokens) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int value = lane + i * 32;
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(0.0f);
    }
    return;
  }

  float output_values[4];
  float sum_square = 0.0f;
  const int64_t tok_head_base = (static_cast<int64_t>(token) * HV + value_head) * kDimV;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int value = lane + i * 32;
    output_values[i] = __bfloat162float(unnormed_out[tok_head_base + value]);
    sum_square += output_values[i] * output_values[i];
  }
  sum_square = warp_reduce_sum(sum_square);
  const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int value = lane + i * 32;
    const float gate = silu_fast(__bfloat162float(
        output_gate[static_cast<int64_t>(token) * gate_row_stride + value_head * kDimV + value]));
    const float weight = norm_weight_is_bf16
                             ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_weight)[value])
                             : static_cast<const float*>(norm_weight)[value];
    out[tok_head_base + value] = __float2bfloat16(output_values[i] * rstd * weight * gate);
  }
}

template <typename StateT>
static void dispatch_vperk(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& state_indices,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor& state,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    const __nv_bfloat16* a_ptr,
    const __nv_bfloat16* b_ptr,
    const __nv_bfloat16* output_gate_ptr,
    int H,
    int HV,
    double scale,
    double norm_eps,
    const GdnDecodeStrides& strides,
    int splitv_max_blocks) {
  const int num_requests = static_cast<int>(state_indices.size(0));
  const int state_indices_width = static_cast<int>(state_indices.size(1));
  const int v_per_k = HV / H;
  int dt_bias_type = kDtBiasFloat32;
  if (dt_bias.scalar_type() == at::kBFloat16) dt_bias_type = kDtBiasBFloat16;
  else if (dt_bias.scalar_type() == at::kHalf) dt_bias_type = kDtBiasFloat16;
  const bool norm_weight_is_bf16 = (norm_weight.scalar_type() == at::kBFloat16);
  const dim3 block(kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (splitv_max_blocks > 0 && num_requests * HV < splitv_max_blocks) {
    const dim3 split_grid(num_requests, HV, kSplitV);
    const dim3 epi_grid(num_requests, HV);
    // Reuse `out` directly as L2-resident scratch for unnormed_out (zero extra allocation;
    // epilogue reads `out` in-place per (token, head) and overwrites with RMSNormGated output).
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#define LAUNCH_SPLITV(K)                                                                                  \
  gdn_decode_post_conv_mtp_splitv_kernel<StateT, K><<<split_grid, block, 0, stream>>>(                    \
      reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()), a_ptr, b_ptr,                         \
      a_log.data_ptr<float>(), dt_bias.data_ptr(), state_indices.data_ptr<int>(),                         \
      cu_seqlens.data_ptr<int>(), num_accepted_tokens.data_ptr<int>(),                                    \
      reinterpret_cast<StateT*>(state.data_ptr()), out_ptr, H, HV, v_per_k, state_indices_width,          \
      dt_bias_type, static_cast<float>(scale), strides)

    if (v_per_k == 3) {
      LAUNCH_SPLITV(3);
    } else if (v_per_k == 8) {
      LAUNCH_SPLITV(8);
    } else if (v_per_k == 2) {
      LAUNCH_SPLITV(2);
    } else {
      LAUNCH_SPLITV(0);
    }
#undef LAUNCH_SPLITV
    gdn_rmsnorm_gated_epilogue_kernel<<<epi_grid, block, 0, stream>>>(
        out_ptr, output_gate_ptr, norm_weight.data_ptr(), cu_seqlens.data_ptr<int>(),
        state_indices.data_ptr<int>(), num_accepted_tokens.data_ptr<int>(), out_ptr, HV,
        state_indices_width, norm_weight_is_bf16, static_cast<float>(norm_eps), strides.gate_row);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const dim3 grid(num_requests, HV);

#define LAUNCH_VPERK(K)                                                                                  \
  gdn_decode_post_conv_mtp_kernel<StateT, K><<<grid, block, 0, stream>>>(                                \
      reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()), a_ptr, b_ptr,                        \
      a_log.data_ptr<float>(), dt_bias.data_ptr(), state_indices.data_ptr<int>(),                        \
      cu_seqlens.data_ptr<int>(), num_accepted_tokens.data_ptr<int>(),                                   \
      reinterpret_cast<StateT*>(state.data_ptr()), output_gate_ptr, norm_weight.data_ptr(),              \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, HV, v_per_k, state_indices_width,             \
      dt_bias_type, norm_weight_is_bf16, static_cast<float>(scale), static_cast<float>(norm_eps),        \
      strides)

  if (v_per_k == 3) {
    LAUNCH_VPERK(3);
  } else if (v_per_k == 8) {
    LAUNCH_VPERK(8);
  } else if (v_per_k == 2) {
    LAUNCH_VPERK(2);
  } else {
    LAUNCH_VPERK(0);
  }
#undef LAUNCH_VPERK
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_gdn_decode_post_conv_mtp_h100_impl(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& state_indices,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor& state,
    const torch::Tensor& output_gate,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    double scale,
    double norm_eps,
    int64_t splitv_max_blocks) {
  const c10::cuda::CUDAGuard device_guard(mixed_qkv.device());
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16, "mixed_qkv must be bf16");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "a/b must be bf16");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat, "A_log must be fp32");
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kDimV && state.size(3) == kDimK, "state shape");
  const int HV = static_cast<int>(state.size(1));
  const int64_t key_width = mixed_qkv.size(1) - static_cast<int64_t>(HV) * kDimV;
  TORCH_CHECK(key_width > 0 && key_width % (2 * kDimK) == 0, "mixed_qkv width");
  const int H = static_cast<int>(key_width / (2 * kDimK));
  TORCH_CHECK(H > 0 && HV % H == 0, "GDN MTP fusion requires HV % H == 0");
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.size(1) >= 1 && state_indices.size(1) <= kMaxMtpTokens,
              "state_indices width must be 1..8");

  const GdnDecodeStrides strides{mixed_qkv.stride(0), a.stride(0), b.stride(0),
                                 output_gate.stride(0), state.stride(0)};
  const auto* a_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* b_ptr = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  const auto* gate_ptr = reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr());

  if (state.scalar_type() == at::kFloat) {
    dispatch_vperk<float>(mixed_qkv, a_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens,
                          state, norm_weight, out, a_ptr, b_ptr, gate_ptr, H, HV, scale, norm_eps, strides,
                          static_cast<int>(splitv_max_blocks));
  } else {
    TORCH_CHECK(state.scalar_type() == at::kBFloat16, "state must be fp32 or bf16");
    dispatch_vperk<__nv_bfloat16>(mixed_qkv, a_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens,
                                  state, norm_weight, out, a_ptr, b_ptr, gate_ptr, H, HV, scale, norm_eps,
                                  strides, static_cast<int>(splitv_max_blocks));
  }
}

void fused_gdn_decode_post_conv_mtp_h100(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& state_indices,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor& state,
    const torch::Tensor& output_gate,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    double scale,
    double norm_eps) {
  fused_gdn_decode_post_conv_mtp_h100_impl(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                                           num_accepted_tokens, state, output_gate, norm_weight, out, scale,
                                           norm_eps, 0);
}

}  // namespace h100_gdn

namespace h100_ar_norm {

constexpr int ELTS = 8;
constexpr int MAX_THREADS = 1024;
constexpr uint32_t NEGZERO32 = 0x80000000u;

__device__ __forceinline__ uint4 ld_volatile(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ bool is_dirty(const uint4& v) {
  return (v.x == NEGZERO32) | (v.y == NEGZERO32) | (v.z == NEGZERO32) | (v.w == NEGZERO32);
}

__device__ __forceinline__ uint4 sanitize(uint4 v) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((w[i] & 0xffffu) == 0x8000u) w[i] &= 0xffff0000u;
    if ((w[i] >> 16) == 0x8000u) w[i] &= 0x0000ffffu;
  }
  return v;
}

__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

struct Flags {
  uint32_t cur, dirty, bytes_per_buffer, dirty_stages;
  uint32_t to_clear[4];
  __device__ explicit Flags(uint32_t* f) {
    const uint4 a = reinterpret_cast<const uint4*>(f)[0];
    const uint4 b = reinterpret_cast<const uint4*>(f)[1];
    cur = a.x;
    dirty = a.y;
    bytes_per_buffer = a.z;
    dirty_stages = a.w;
    to_clear[0] = b.x;
    to_clear[1] = b.y;
    to_clear[2] = b.z;
    to_clear[3] = b.w;
  }
  __device__ char* buf(void* base, uint32_t idx) const {
    return reinterpret_cast<char*>(base) + static_cast<size_t>(idx) * bytes_per_buffer;
  }
  __device__ void clear_dirty(void* uc_local) const {
    if (dirty_stages == 0) return;
    const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = gridDim.x * blockDim.x;
    const uint32_t packets = (to_clear[0] + 15) / 16;
    uint4* p = reinterpret_cast<uint4*>(buf(uc_local, dirty));
    const uint4 init = make_uint4(NEGZERO32, NEGZERO32, NEGZERO32, NEGZERO32);
    for (uint32_t i = gtid; i < packets; i += nthreads) p[i] = init;
  }
};

struct OneShotParams {
  const __nv_bfloat16* input;
  __nv_bfloat16* residual;
  const __nv_bfloat16* gamma;
  __nv_bfloat16* norm_out;
  void* uc_local;
  void* mc;
  uint32_t* flags;
  int rank, T, D;
  float eps, weight_bias;
};

// Single-kernel Hopper NVSwitch One-Shot Multicast AllReduce + BF16 Residual Add + FP32 GemmaRMSNorm (weight_bias + gamma)
template <int WS>
__global__ __launch_bounds__(MAX_THREADS) void ar_oneshot_gemma_rmsnorm_kernel(const OneShotParams p) {
  __shared__ float warp_sums[32];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int off = tid * ELTS;

#if defined(HOPPER_SM90_ENABLED)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const Flags flag(p.flags);
  __nv_bfloat16* mc_cur = reinterpret_cast<__nv_bfloat16*>(flag.buf(p.mc, flag.cur));
  __nv_bfloat16* uc_cur = reinterpret_cast<__nv_bfloat16*>(flag.buf(p.uc_local, flag.cur));
  uint32_t* count = p.flags + 8;

  // 1. Multicast this rank's sanitized partial packet to all WS GPUs simultaneously
  const uint4 in_v = sanitize(*reinterpret_cast<const uint4*>(p.input + static_cast<int64_t>(t) * p.D + off));
  *reinterpret_cast<uint4*>(mc_cur + (static_cast<int64_t>(p.rank) * p.T + t) * p.D + off) = in_v;

  // 2. Overlap local residual & gamma loads + clear previous dirty buffer while NVSwitch transfers in flight
  const uint4 res_v = *reinterpret_cast<const uint4*>(p.residual + static_cast<int64_t>(t) * p.D + off);
  const uint4 gam_v = *reinterpret_cast<const uint4*>(p.gamma + off);
  flag.clear_dirty(p.uc_local);

  // 3. Gather all WS ranks from local unicast buffer (Lamport poll) and sum in FP32
  float acc[ELTS];
#pragma unroll
  for (int i = 0; i < ELTS; ++i) acc[i] = 0.0f;

#pragma unroll
  for (int r = 0; r < WS; ++r) {
    const void* src = uc_cur + (static_cast<int64_t>(r) * p.T + t) * p.D + off;
    uint4 v = ld_volatile(src);
    while (is_dirty(v)) v = ld_volatile(src);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] += bf_lo(w[i]);
      acc[2 * i + 1] += bf_hi(w[i]);
    }
  }

  // 4. Residual add (matching vLLM BF16 residual stream) + FP32 sum of squares
  const uint32_t rw[4] = {res_v.x, res_v.y, res_v.z, res_v.w};
  uint32_t new_rw[4];
  float x[ELTS];
  float thread_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float r0 = bf_lo(rw[i]) + acc[2 * i];
    const float r1 = bf_hi(rw[i]) + acc[2 * i + 1];
    const __nv_bfloat162 h = __floats2bfloat162_rn(r0, r1);
    new_rw[i] = *reinterpret_cast<const uint32_t*>(&h);
    // Use exact bf16-rounded residual value for RMSNorm (parity with vLLM fused_add_rms_norm)
    x[2 * i] = __bfloat162float(h.x);
    x[2 * i + 1] = __bfloat162float(h.y);
    thread_sum += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
  }
  *reinterpret_cast<uint4*>(p.residual + static_cast<int64_t>(t) * p.D + off) =
      make_uint4(new_rw[0], new_rw[1], new_rw[2], new_rw[3]);

  // 5. Block reduction across warps
  const float ws = warp_sum(thread_sum);
  if (lane == 0) warp_sums[warp] = ws;
  __syncthreads();

  if (tid == 0) {
    asm volatile("red.release.global.gpu.add.u32 [%0], %1;" : : "l"(count), "r"(1) : "memory");
  }

  const int num_warps = blockDim.x >> 5;
  float full = 0.0f;
  for (int w = 0; w < num_warps; ++w) full += warp_sums[w];
  const float rcp = rsqrtf(full / static_cast<float>(p.D) + p.eps);

  // 6. Scale by FP32 (weight_bias + gamma) and write bf16 norm_out
  const uint32_t gw[4] = {gam_v.x, gam_v.y, gam_v.z, gam_v.w};
  uint32_t ow[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float n0 = (p.weight_bias + bf_lo(gw[i])) * (x[2 * i] * rcp);
    const float n1 = (p.weight_bias + bf_hi(gw[i])) * (x[2 * i + 1] * rcp);
    const __nv_bfloat162 h = __floats2bfloat162_rn(n0, n1);
    ow[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  *reinterpret_cast<uint4*>(p.norm_out + static_cast<int64_t>(t) * p.D + off) =
      make_uint4(ow[0], ow[1], ow[2], ow[3]);

#if defined(HOPPER_SM90_ENABLED)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  // 7. CTA 0 rotates Lamport ring once every CTA finished reading & clearing
  if (t == 0 && tid == 0) {
    while (*reinterpret_cast<volatile uint32_t*>(count) < gridDim.x) {
    }
    uint4* fp = reinterpret_cast<uint4*>(p.flags);
    fp[0] = make_uint4((flag.cur + 1) % 3, flag.cur, flag.bytes_per_buffer, 1);
    fp[1] = make_uint4(static_cast<uint32_t>(static_cast<size_t>(WS) * p.T * p.D * 2), 0, 0, 0);
    *count = 0;
  }
}

void ar_oneshot_gemma_rmsnorm(
    const torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& gamma,
    torch::Tensor& norm_out,
    int64_t uc_local,
    int64_t mc,
    torch::Tensor& flags,
    int64_t rank,
    int64_t world_size,
    double eps,
    double weight_bias) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  const int T = static_cast<int>(input.size(0));
  const int D = static_cast<int>(input.size(1));
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16 &&
                  gamma.scalar_type() == at::kBFloat16 && norm_out.scalar_type() == at::kBFloat16,
              "ar_oneshot_gemma_rmsnorm: requires bf16 tensors");
  TORCH_CHECK(D % (ELTS * 32) == 0 && D / ELTS <= MAX_THREADS && T >= 1,
              "ar_oneshot_gemma_rmsnorm: invalid shape");
  TORCH_CHECK(flags.scalar_type() == at::kInt && flags.numel() >= 9, "flags must be int32[>=9]");

  OneShotParams p;
  p.input = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr());
  p.residual = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
  p.gamma = reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr());
  p.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out.data_ptr());
  p.uc_local = reinterpret_cast<void*>(uc_local);
  p.mc = reinterpret_cast<void*>(mc);
  p.flags = reinterpret_cast<uint32_t*>(flags.data_ptr());
  p.rank = static_cast<int>(rank);
  p.T = T;
  p.D = D;
  p.eps = static_cast<float>(eps);
  p.weight_bias = static_cast<float>(weight_bias);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T);
  cfg.blockDim = dim3(D / ELTS);
  cfg.stream = at::cuda::getCurrentCUDAStream();
#if defined(HOPPER_SM90_ENABLED)
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
#endif

  if (world_size == 8) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ar_oneshot_gemma_rmsnorm_kernel<8>, p));
  } else if (world_size == 4) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ar_oneshot_gemma_rmsnorm_kernel<4>, p));
  } else if (world_size == 2) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ar_oneshot_gemma_rmsnorm_kernel<2>, p));
  } else {
    TORCH_CHECK(false, "ar_oneshot_gemma_rmsnorm: unsupported world_size=", world_size);
  }
}

}  // namespace h100_ar_norm

namespace h100_r3_ops {

__device__ __forceinline__ float warp_sum_r3(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

template <typename PosT, typename CacheT>
__global__ __launch_bounds__(256) void fused_qk_rmsnorm_mrope_gate_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ q_weight_plus1,
    const float* __restrict__ k_weight_plus1,
    const CacheT* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ gate_sig_out,
    int64_t qkv_stride_t,
    int64_t cache_stride_p,
    int64_t pos_stride_0,
    int64_t pos_stride_1,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    bool pos_is_2d,
    bool mrope_interleaved) {
  constexpr int kHeadDim = 256;
  constexpr int kRotaryDim = 64;
  constexpr int kHalfRot = 32;

  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;  // 0..255
  const int warp = d >> 5;
  const int lane = d & 31;
  const bool is_k = (head >= num_q_heads);
  const int local_head = is_k ? (head - num_q_heads) : head;

  const __nv_bfloat16* in_row = qkv + static_cast<int64_t>(token) * qkv_stride_t;
  const __nv_bfloat16* x_ptr = is_k ? (in_row + static_cast<int64_t>(num_q_heads) * 512 + local_head * kHeadDim)
                                    : (in_row + static_cast<int64_t>(local_head) * 512);
  const float x_val = __bfloat162float(x_ptr[d]);

  __shared__ float warp_sq[8];
  __shared__ float smem_rot[kRotaryDim];

  const float wsq = warp_sum_r3(x_val * x_val);
  if (lane == 0) warp_sq[warp] = wsq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total_sq += warp_sq[w];
  const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHeadDim)) + eps);
  const float w_val = is_k ? k_weight_plus1[d] : q_weight_plus1[d];
  const __nv_bfloat16 x_norm_bf16 = __float2bfloat16_rn(x_val * inv_rms * w_val);

  __nv_bfloat16* out_ptr =
      is_k ? (k_out + (static_cast<int64_t>(token) * num_kv_heads + local_head) * kHeadDim)
           : (q_out + (static_cast<int64_t>(token) * num_q_heads + local_head) * kHeadDim);

  if (d < kRotaryDim) {
    smem_rot[d] = __bfloat162float(x_norm_bf16);
  } else {
    out_ptr[d] = x_norm_bf16;
  }
  __syncthreads();

  if (d < kRotaryDim) {
    const int r = d & (kHalfRot - 1);
    int64_t pos;
    if (pos_is_2d) {
      int row = 0;
      if (mrope_interleaved) {
        const int mod3 = r % 3;
        if (mod3 == 1 && r <= 3 * mrope_s1) {
          row = 1;
        } else if (mod3 == 2 && r <= 3 * mrope_s2) {
          row = 2;
        }
      } else {
        if (r >= mrope_s0 && r < mrope_s0 + mrope_s1) {
          row = 1;
        } else if (r >= mrope_s0 + mrope_s1) {
          row = 2;
        }
      }
      pos = static_cast<int64_t>(positions[row * pos_stride_0 + static_cast<int64_t>(token) * pos_stride_1]);
    } else {
      pos = static_cast<int64_t>(positions[static_cast<int64_t>(token) * pos_stride_0]);
    }
    const CacheT* c_row = cos_sin_cache + pos * cache_stride_p;
    float cos_v, sin_v;
    if constexpr (std::is_same_v<CacheT, __nv_bfloat16>) {
      cos_v = __bfloat162float(c_row[r]);
      sin_v = __bfloat162float(c_row[kHalfRot + r]);
    } else {
      // Match MRotaryEmbedding._match_cos_sin_cache_dtype(query) -> bf16
      cos_v = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c_row[r])));
      sin_v = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c_row[kHalfRot + r])));
    }
    const float x1 = smem_rot[r];
    const float x2 = smem_rot[kHalfRot + r];
    const float rot_out = (d < kHalfRot) ? (x1 * cos_v - x2 * sin_v) : (x2 * cos_v + x1 * sin_v);
    out_ptr[d] = __float2bfloat16_rn(rot_out);
  }

  if (!is_k) {
    const float g_val = __bfloat162float(x_ptr[kHeadDim + d]);
    const float g_sig = 1.0f / (1.0f + __expf(-g_val));
    gate_sig_out[(static_cast<int64_t>(token) * num_q_heads + local_head) * kHeadDim + d] =
        __float2bfloat16_rn(g_sig);
  }
}

void fused_qk_rmsnorm_mrope_gate_h100(
    const torch::Tensor& qkv,
    const torch::Tensor& q_weight_plus1,
    const torch::Tensor& k_weight_plus1,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& gate_sig_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double eps,
    int64_t mrope_s0,
    int64_t mrope_s1,
    int64_t mrope_s2,
    bool mrope_interleaved) {
  const c10::cuda::CUDAGuard device_guard(qkv.device());
  const int64_t num_tokens = qkv.size(0);
  if (num_tokens == 0) return;
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16, "qkv must be bf16");
  TORCH_CHECK(q_weight_plus1.scalar_type() == at::kFloat && k_weight_plus1.scalar_type() == at::kFloat,
              "weights must be fp32");
  const bool pos_is_2d = (positions.dim() == 2);
  const int64_t pos_s0 = positions.stride(0);
  const int64_t pos_s1 = pos_is_2d ? positions.stride(1) : 0;
  const dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>(num_q_heads + num_kv_heads));
  const dim3 block(256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_QK_MROPE(POST, CACHET)                                                                      \
  fused_qk_rmsnorm_mrope_gate_kernel<POST, CACHET><<<grid, block, 0, stream>>>(                            \
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), q_weight_plus1.data_ptr<float>(),            \
      k_weight_plus1.data_ptr<float>(), reinterpret_cast<const CACHET*>(cos_sin_cache.data_ptr()),         \
      positions.data_ptr<POST>(), reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),                      \
      reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),                                                  \
      reinterpret_cast<__nv_bfloat16*>(gate_sig_out.data_ptr()), qkv.stride(0), cos_sin_cache.stride(0),   \
      pos_s0, pos_s1, static_cast<int>(num_q_heads), static_cast<int>(num_kv_heads),                       \
      static_cast<float>(eps), static_cast<int>(mrope_s0), static_cast<int>(mrope_s1),                     \
      static_cast<int>(mrope_s2), pos_is_2d, mrope_interleaved)

  const bool pos_i64 = (positions.scalar_type() == at::kLong);
  const bool cache_bf16 = (cos_sin_cache.scalar_type() == at::kBFloat16);
  if (pos_i64 && cache_bf16) {
    LAUNCH_QK_MROPE(int64_t, __nv_bfloat16);
  } else if (pos_i64 && !cache_bf16) {
    LAUNCH_QK_MROPE(int64_t, float);
  } else if (!pos_i64 && cache_bf16) {
    LAUNCH_QK_MROPE(int32_t, __nv_bfloat16);
  } else {
    LAUNCH_QK_MROPE(int32_t, float);
  }
#undef LAUNCH_QK_MROPE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(512) void fused_dual_gemma_rmsnorm_cat_kernel(
    const __nv_bfloat16* __restrict__ inputs_embeds,
    const __nv_bfloat16* __restrict__ hidden_states,
    const float* __restrict__ w_emb_plus1,
    const float* __restrict__ w_hid_plus1,
    __nv_bfloat16* __restrict__ out,
    int64_t emb_stride_t,
    int64_t hid_stride_t,
    int D,
    float eps) {
  const int token = blockIdx.x;
  const int is_hid = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* in_row =
      is_hid ? (hidden_states + static_cast<int64_t>(token) * hid_stride_t)
             : (inputs_embeds + static_cast<int64_t>(token) * emb_stride_t);
  const float* w_ptr = is_hid ? w_hid_plus1 : w_emb_plus1;
  __nv_bfloat16* out_row = out + static_cast<int64_t>(token) * (2 * D) + static_cast<int64_t>(is_hid) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 512) {
    const float v = __bfloat162float(in_row[d]);
    sq += v * v;
  }
  __shared__ float warp_sums[16];
  const float wsq = warp_sum_r3(sq);
  if (lane == 0) warp_sums[warp] = wsq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 16; ++w) total_sq += warp_sums[w];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);

  for (int d = tid; d < D; d += 512) {
    const float v = __bfloat162float(in_row[d]);
    out_row[d] = __float2bfloat16_rn(v * inv_rms * w_ptr[d]);
  }
}

void fused_dual_gemma_rmsnorm_cat_h100(
    const torch::Tensor& inputs_embeds,
    const torch::Tensor& hidden_states,
    const torch::Tensor& w_emb_plus1,
    const torch::Tensor& w_hid_plus1,
    torch::Tensor& out,
    double eps) {
  const c10::cuda::CUDAGuard device_guard(inputs_embeds.device());
  const int64_t T = inputs_embeds.size(0);
  const int D = static_cast<int>(inputs_embeds.size(1));
  if (T == 0) return;
  TORCH_CHECK(inputs_embeds.scalar_type() == at::kBFloat16 && hidden_states.scalar_type() == at::kBFloat16,
              "inputs must be bf16");
  TORCH_CHECK(w_emb_plus1.scalar_type() == at::kFloat && w_hid_plus1.scalar_type() == at::kFloat,
              "weights must be fp32");
  const dim3 grid(static_cast<unsigned int>(T), 2);
  const dim3 block(512);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fused_dual_gemma_rmsnorm_cat_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inputs_embeds.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
      w_emb_plus1.data_ptr<float>(),
      w_hid_plus1.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      inputs_embeds.stride(0),
      hidden_states.stride(0),
      D,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(256) void fused_dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base_side,
    __nv_bfloat16* __restrict__ out,
    int64_t hidden_stride_t,
    int64_t delta_stride_t,
    int64_t delta_stride_tap,
    int64_t base_stride_tap,
    int D,
    int block_size,
    int group_size,
    int taps) {
  const int t = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;
  if (d >= D) return;
  const int g = d / group_size;
  const int pos = t % block_size;
  const __nv_bfloat16* d_t = delta + static_cast<int64_t>(t) * delta_stride_t;

  // Match PyTorch BF16 _grouped_conv arithmetic step-by-step
  const __nv_bfloat16 c0 = __hadd(base_side[d], d_t[g]);
  __nv_bfloat16 acc = __hmul(c0, hidden_states[static_cast<int64_t>(t) * hidden_stride_t + d]);
  for (int tap = 1; tap < taps; ++tap) {
    if (pos >= tap) {
      const __nv_bfloat16 ct =
          __hadd(base_side[static_cast<int64_t>(tap) * base_stride_tap + d],
                 d_t[static_cast<int64_t>(tap) * delta_stride_tap + g]);
      const __nv_bfloat16 h_prev = hidden_states[static_cast<int64_t>(t - tap) * hidden_stride_t + d];
      acc = __hadd(acc, __hmul(ct, h_prev));
    }
  }
  out[static_cast<int64_t>(t) * D + d] = acc;
}

void fused_dflash2_grouped_conv_h100(
    const torch::Tensor& hidden_states,
    const torch::Tensor& delta,
    const torch::Tensor& base_side,
    torch::Tensor& out,
    int64_t block_size,
    int64_t group_size) {
  const c10::cuda::CUDAGuard device_guard(hidden_states.device());
  const int64_t T = hidden_states.size(0);
  const int D = static_cast<int>(hidden_states.size(1));
  const int taps = static_cast<int>(base_side.size(0));
  if (T == 0) return;
  TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16 && delta.scalar_type() == at::kBFloat16 &&
                  base_side.scalar_type() == at::kBFloat16,
              "fused_dflash2_grouped_conv_h100 requires bf16");
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((D + 255) / 256));
  const dim3 block(256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fused_dflash2_grouped_conv_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(base_side.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      hidden_states.stride(0),
      delta.stride(0),
      delta.stride(1),
      base_side.stride(0),
      D,
      static_cast<int>(block_size),
      static_cast<int>(group_size),
      taps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace h100_r3_ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_gdn_decode_post_conv_mtp_h100", &h100_gdn::fused_gdn_decode_post_conv_mtp_h100,
        "Generalized C++ CUDA fused GDN MTP decode supporting HV/H=3 (Qwen3.8-27B) and HV/H=8");
  m.def("fused_gdn_decode_post_conv_mtp_splitv_h100", &h100_gdn::fused_gdn_decode_post_conv_mtp_h100_impl,
        "Hopper SM90 Split-V=8 high-occupancy fused GDN MTP decode with adaptive batch threshold");
  m.def("ar_oneshot_gemma_rmsnorm", &h100_ar_norm::ar_oneshot_gemma_rmsnorm,
        "Hopper SM90 NVSwitch One-Shot Fused AllReduce + BF16 Residual Add + FP32 GemmaRMSNorm");
  m.def("fused_qk_rmsnorm_mrope_gate_h100", &h100_r3_ops::fused_qk_rmsnorm_mrope_gate_h100,
        "Fused QK-GemmaRMSNorm + interleaved M-RoPE + BF16 sigmoid gate for Qwen3.8-27B Full-Attn");
  m.def("fused_dual_gemma_rmsnorm_cat_h100", &h100_r3_ops::fused_dual_gemma_rmsnorm_cat_h100,
        "Fused dual GemmaRMSNorm + concat for Qwen3.8-27B MTP pre-FC projection");
  m.def("fused_dflash2_grouped_conv_h100", &h100_r3_ops::fused_dflash2_grouped_conv_h100,
        "Fused DFlash2 grouped causal convolution kernel");
}

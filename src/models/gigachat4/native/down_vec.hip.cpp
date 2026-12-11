#include "down_vec.hpp"

#include <gufo/ext/families/qwen/quantized_dot.hpp>

namespace {
using namespace qwen4exp_mmq;
template<int Type, int Rows>
__global__ void Down(const void* weights, const block_q8_1* input,
                     const int* ids, float* output, int rows, int slots,
                     int input_stride) {
  constexpr int qi = ggml_hip_type_traits<ggml_type(Type)>::qi;
  constexpr int vdr = Type == 12 ? VDR_Q4_K_Q8_1_MMVQ : VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int slot = blockIdx.y * blockDim.y + threadIdx.y;
  if (slot >= slots)
    return;
  const int expert = ids[slot], lane = threadIdx.x;
  const int first = blockIdx.x * Rows;
  float sum[Rows] = {};
  const block_q8_1* x = input + slot * input_stride;
  for (int kb = lane / (qi / vdr); expert >= 0 && kb < 3;
       kb += blocks_per_iter) {
    const int qs = vdr * (lane % (qi / vdr));
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const int offset = (expert * rows + min(first + r, rows - 1)) * 3 + kb;
      if constexpr (Type == 12)
        sum[r] += vec_dot_q4_K_q8_1(weights, x + kb * 8, offset, qs);
      else
        sum[r] += vec_dot_q6_K_q8_1(weights, x + kb * 8, offset, qs);
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    sum[r] = warp_reduce_sum<32>(sum[r]);
  if (lane < Rows && first + lane < rows) {
    const float value = sum[lane];
    output[slot * rows + first + lane] = isfinite(value) ? value : 0.0f;
  }
}
// Adjacent workgroups visit different routes at the same four output rows.
// Repeated experts across verification tokens can reuse that slice in cache.
__global__ void VerifyPair(const void* gate, const void* up,
                           const block_q8_1* input, const int* ids, float* g,
                           float* u, int tokens, int stride) {
  const int slot = blockIdx.x * 4 + threadIdx.y;
  if (slot >= tokens * 8)
    return;
  constexpr int qi = ggml_hip_type_traits<GGML_TYPE_Q4_K>::qi;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  const int lane = threadIdx.x, row = blockIdx.y * 4, expert = ids[slot];
  const auto* x = input + (slot / 8) * stride;
  const void* weights = blockIdx.z ? up : gate;
  float sum[4] = {};
  for (int kb = lane / (qi / vdr); expert >= 0 && kb < 10;
       kb += vdr * 32 / qi) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sum[i] += vec_dot_q4_K_q8_1(weights, x + kb * 8,
                                  (expert * 768 + row + i) * 10 + kb,
                                  vdr * (lane % (qi / vdr)));
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    sum[i] = warp_reduce_sum<32>(sum[i]);
  if (lane < 4)
    (blockIdx.z ? u : g)[slot * 768 + row + lane] =
        isfinite(sum[lane]) ? sum[lane] : 0.0f;
}
}  // namespace

void GigaVerifyPair(const void* gate, const void* up, const void* input,
                    const int* ids, float* g, float* u, int tokens, int stride,
                    hipStream_t stream) {
  VerifyPair<<<dim3(tokens * 2, 192, 2), dim3(32, 4), 0, stream>>>(
      gate, up, static_cast<const qwen4exp_mmq::block_q8_1*>(input), ids, g, u,
      tokens, stride);
}

int GigaDownVec(const void* weights, int type, const void* input,
                const int* ids, float* output, int rows, int slots,
                int input_stride, hipStream_t stream) {
  if ((type != 12 && type != 14) || rows < 1 || slots < 1 || slots > 64 ||
      input_stride < 24)
    return -1;
  constexpr int tile = 4;
  const int waves = std::min(slots, type == 12 ? 4 : 8);
  const dim3 grid((rows + tile - 1) / tile, (slots + waves - 1) / waves);
  const auto* x = static_cast<const qwen4exp_mmq::block_q8_1*>(input);
  if (type == 12)
    Down<12, tile><<<grid, dim3(32, waves), 0, stream>>>(
        weights, x, ids, output, rows, slots, input_stride);
  else
    Down<14, tile><<<grid, dim3(32, waves), 0, stream>>>(
        weights, x, ids, output, rows, slots, input_stride);
  return hipGetLastError() == hipSuccess ? 0 : -2;
}

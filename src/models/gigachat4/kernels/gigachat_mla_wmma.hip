#include <cmath>

#include "gigachat_mla.hpp"

namespace gufo::models::gigachat4 {
namespace {
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Half16 LoadFragment(const __half* source) {
  union {
    Half16 values;
    uint4 packed[2];
  } result;
  result.packed[0] = *reinterpret_cast<const uint4*>(source);
  result.packed[1] = *reinterpret_cast<const uint4*>(source + 8);
  return result.values;
}

// One query's 32 heads share the compressed KV. Eight wave32s split the
// two 16-head score tiles into four 144-channel partials. Values accumulate
// in F32 registers. No full score matrix or decompressed value cache exists.
template<bool Sparse>
__global__ __launch_bounds__(256) void MlaWmmaKernel(
    const float* query, const __half* cache, float* output, int cached,
    int first, float scale, const std::uint8_t* selected, const int* list) {
  __shared__ __half kv[Sparse ? 16 * 584 : 512 * 24];
  __shared__ float score[4][2][16][17];
  __shared__ __half probability[32][24];
  __shared__ float rescale[32], denominator[32];
  const int token = blockIdx.x;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int sub = lane % 16, parity = lane / 16;
  const int score_tile = wave % 2, depth_part = wave / 2;
  const int visible =
      Sparse ? list[token * 2049 + 2048] : min(cached, first + token + 1);
  if (Sparse && (visible < 1 || visible > 2048)) {
    for (int i = tid; i < 32 * 512; i += 256)
      output[token * 32 * 512 + i] = NAN;
    return;
  }
  Half16 q[9];
#pragma unroll
  for (int s = 0; s < 9; ++s) {
    const auto* source = reinterpret_cast<const float4*>(
        query + (token * 32 + score_tile * 16 + sub) * 576 + depth_part * 144 +
        s * 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 value = source[j];
      q[s][j * 4] = static_cast<_Float16>(value.x * scale);
      q[s][j * 4 + 1] = static_cast<_Float16>(value.y * scale);
      q[s][j * 4 + 2] = static_cast<_Float16>(value.z * scale);
      q[s][j * 4 + 3] = static_cast<_Float16>(value.w * scale);
    }
  }
  Float8 accumulator[2][4] = {};
  float running_max = -INFINITY, running_sum = 0;
  for (int begin = 0; begin < visible; begin += 16) {
    __syncthreads();
    // Keep the original 16-position probability rounding groups and their
    // order; only a completely masked tile is an arithmetic no-op.
    if (!Sparse && cached > 4096 && selected &&
        !__syncthreads_or(tid < 16 && begin + tid < visible &&
                          selected[token * cached + begin + tid]))
      continue;
    for (int i = tid; i < 16 * 72; i += 256) {
      const int key = i / 72, channel = (i % 72) * 8;
      const uint4 value =
          begin + key < visible
              ? *reinterpret_cast<const uint4*>(
                    cache +
                    (Sparse ? list[token * 2049 + begin + key] : begin + key) *
                        576 +
                    channel)
              : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(kv + key * 584 + channel) = value;
    }
    __syncthreads();
    Float8 dot = {};
#pragma unroll
    for (int s = 0; s < 9; ++s) {
      const Half16 k = LoadFragment(kv + sub * 584 + depth_part * 144 + s * 16);
      dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q[s], k, dot);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      score[depth_part][score_tile][2 * i + parity][sub] = dot[i];
    __syncthreads();

    // Eight lanes own one head; every head has the same causal/DSA mask.
    const int head = tid / 8, segment = tid % 8;
    float values[2], maximum = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = segment * 2 + j, position = begin + col;
      float value = -INFINITY;
      if (position < visible &&
          (Sparse || !selected || selected[token * cached + position])) {
        value = (score[0][head / 16][head % 16][col] +
                 score[1][head / 16][head % 16][col]) +
                (score[2][head / 16][head % 16][col] +
                 score[3][head / 16][head % 16][col]);
      }
      values[j] = value;
      maximum = fmaxf(maximum, value);
    }
    for (int d = 1; d < 8; d *= 2)
      maximum = fmaxf(maximum, __shfl_xor(maximum, d, 8));
    const float next_max = fmaxf(running_max, maximum);
    const float factor =
        isfinite(running_max) ? expf(running_max - next_max) : 0;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float p = isfinite(values[j]) ? expf(values[j] - next_max) : 0;
      probability[head][segment * 2 + j] = __float2half(p);
      sum += p;
    }
    for (int d = 1; d < 8; d *= 2)
      sum += __shfl_xor(sum, d, 8);
    running_sum = running_sum * factor + sum;
    running_max = next_max;
    if (segment == 0) {
      rescale[head] = factor;
      denominator[head] = running_sum;
    }

    if constexpr (!Sparse) {
      // Reuse K staging for transposed V. All reads finish before overwriting.
      __half values_for_transpose[32];
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int index = tid + j * 256;
        values_for_transpose[j] = kv[(index % 16) * 584 + index / 16];
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int index = tid + j * 256;
        kv[(index / 16) * 24 + index % 16] = values_for_transpose[j];
      }
    }
    const bool adjust = __syncthreads_or(factor != 1.0f);
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
      const int channel = (wave + tile * 8) * 16 + sub;
      Half16 v;
      if constexpr (Sparse) {
        // Gather the fragment from the original K tile directly. Adjacent
        // lanes own adjacent channels of the same key.
#pragma unroll
        for (int j = 0; j < 16; ++j)
          v[j] =
              static_cast<_Float16>(static_cast<float>(kv[j * 584 + channel]));
      } else {
        v = LoadFragment(kv + channel * 24);
      }
#pragma unroll
      for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (adjust) accumulator[rb][tile][i] *= rescale[rb * 16 + 2 * i + parity];
        const Half16 p = LoadFragment(&probability[rb * 16 + sub][0]);
        accumulator[rb][tile] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            p, v, accumulator[rb][tile]);
      }
    }
  }
#pragma unroll
  for (int rb = 0; rb < 2; ++rb)
#pragma unroll
    for (int tile = 0; tile < 4; ++tile)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int head = rb * 16 + 2 * i + parity;
        output[(token * 32 + head) * 512 + (wave + tile * 8) * 16 + sub] =
            accumulator[rb][tile][i] / denominator[head];
      }
}
}  // namespace

bool MlaPrefillWmma(const float* query, const __half* cache, float* output,
                    int tokens, int cached, int first, float scale,
                    const std::uint8_t* selected, hipStream_t stream,
                    const std::int32_t* list) {
  if (tokens < 1 || tokens > 2048 || cached < 1 || cached > kMaxContext ||
      first < 0 || first + tokens > cached || !(scale > 0))
    return false;
  if (list)
    MlaWmmaKernel<true><<<tokens, 256, 0, stream>>>(
        query, cache, output, cached, first, scale, selected, list);
  else
    MlaWmmaKernel<false><<<tokens, 256, 0, stream>>>(
        query, cache, output, cached, first, scale, selected, nullptr);
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::models::gigachat4

#include <cmath>
#include <type_traits>

#include "gigachat_dsa.hpp"

namespace gufo::models::gigachat4 {
namespace {
__global__ void DsaCausalMaskKernel(std::uint8_t* selected, int cached,
                                    int first) {
  const int t = blockIdx.x;
  for (int pos = threadIdx.x; pos < cached; pos += 256)
    selected[t * cached + pos] = pos <= first + t;
}
using DsaHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using DsaFloat8 = float __attribute__((ext_vector_type(8)));
__device__ DsaHalf16 DsaLoad(const __half* ptr) {
  union {
    DsaHalf16 half;
    uint4 bytes[2];
  } result;
  result.bytes[0] = *reinterpret_cast<const uint4*>(ptr);
  result.bytes[1] = *reinterpret_cast<const uint4*>(ptr + 8);
  return result.half;
}
template<typename Query>
__global__ void DsaScoresKernel(const Query* q, const __half* k, const float* w,
                                float* scores, int cached, int first) {
  const int begin = blockIdx.x * 64, t = blockIdx.y, tid = threadIdx.x;
  const int wave = tid / 32, lane = tid % 32, sub = lane % 16,
            parity = lane / 16;
  if (begin > first + t) {
    if (tid < 64 && begin + tid < cached)
      scores[t * cached + begin + tid] = -INFINITY;
    return;
  }
  __shared__ __half keys[64][136];
  __shared__ float dot[16][72];
  for (int index = tid; index < 64 * 16; index += 128) {
    const int pos = index / 16, d = (index % 16) * 8;
    const uint4 value =
        begin + pos < cached
            ? *reinterpret_cast<const uint4*>(k + (begin + pos) * 128 + d)
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&keys[pos][d]) = value;
  }
  __syncthreads();
  float total = 0;
  for (int group = 0; group < 4; ++group) {
    DsaFloat8 acc = {};
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      DsaHalf16 query;
      if constexpr (std::is_same_v<Query, __half>) {
        query = DsaLoad(q + (t * 64 + group * 16 + sub) * 128 + step * 16);
      } else {
        const auto* source = reinterpret_cast<const float4*>(
            q + (t * 64 + group * 16 + sub) * 128 + step * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 value = source[j];
          query[j * 4] = static_cast<_Float16>(value.x);
          query[j * 4 + 1] = static_cast<_Float16>(value.y);
          query[j * 4 + 2] = static_cast<_Float16>(value.z);
          query[j * 4 + 3] = static_cast<_Float16>(value.w);
        }
      }
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          query, DsaLoad(&keys[wave * 16 + sub][step * 16]), acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dot[2 * i + parity][wave * 16 + sub] = acc[i];
    __syncthreads();
    if (tid < 64) {
      float partial = 0;
#pragma unroll
      for (int h = 0; h < 16; ++h)
        partial += fmaxf(dot[h][tid], 0.0f) * w[t * 64 + group * 16 + h];
      total += partial;
    }
    __syncthreads();
  }
  if (tid < 64 && begin + tid < cached)
    scores[t * cached + begin + tid] =
        begin + tid <= first + t ? total : -INFINITY;
}
// Neighboring queries reuse a tile of sixteen indexer keys. Each wave
// handles sixteen of the 64 heads. Keep the original per-head additions
// and the final four-part sum in order so the top-2048 mask stays exact.
template<int Rows>
__global__ void DsaGroupedScores(const __half* query, const __half* keys,
                                 const float* weights, float* scores,
                                 int tokens, int cached, int first) {
  const int base = blockIdx.x * 16, start = blockIdx.y * Rows;
  const int tid = threadIdx.x, group = tid / 32;
  const int sub = tid % 16, parity = (tid % 32) / 16;
  if (base > first + start + Rows - 1) {
    for (int index = tid; index < Rows * 16; index += 128) {
      const int t = start + index / 16, pos = base + sub;
      if (t < tokens && pos < cached)
        scores[t * cached + pos] = -INFINITY;
    }
    return;
  }
  __shared__ __half staged[16][136];
  __shared__ float partial[Rows][4][16];
  for (int index = tid; index < 256; index += 128) {
    const int key = index / 16, col = (index % 16) * 8;
    const uint4 data =
        base + key < cached
            ? *reinterpret_cast<const uint4*>(keys + (base + key) * 128 + col)
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(staged[key] + col) = data;
  }
  __syncthreads();
  DsaHalf16 k[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    k[i] = DsaLoad(staged[sub] + i * 16);
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    const int t = start + row;
    if (t >= tokens)
      break;
    DsaFloat8 dot{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const DsaHalf16 q =
          DsaLoad(query + (t * 64 + group * 16 + sub) * 128 + i * 16);
      dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q, k[i], dot);
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float term = fmaxf(dot[i], 0.0f) *
                         weights[t * 64 + group * 16 + 2 * i + parity];
      const float paired = __shfl_xor(term, 16, 32);
      sum += term;
      sum += paired;
    }
    if (parity == 0)
      partial[row][group][sub] = sum;
  }
  __syncthreads();
  for (int index = tid; index < Rows * 16; index += 128) {
    const int row = index / 16, t = start + row, p = base + sub;
    if (t < tokens && p < cached) {
      float total = 0;
#pragma unroll
      for (int g = 0; g < 4; ++g)
        total += partial[row][g][sub];
      scores[t * cached + p] = p <= first + t ? total : -INFINITY;
    }
  }
}

__device__ bool Better(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}
__device__ bool Worse(float a, int ia, float b, int ib) {
  return a < b || (a == b && ia > ib);
}
// Near the 2048-key boundary, reject the few worst keys instead of sorting
// every key. Only mask consumers take this route; ordered IDs keep full sort.
__global__ void DsaShortTailMaskKernel(const float* scores,
                                       std::uint8_t* selected, int cached,
                                       int first) {
  __shared__ float worst_value[8];
  __shared__ int worst_id[8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int visible = min(cached, first + t + 1);
  for (int pos = tid; pos < cached; pos += 256)
    selected[t * cached + pos] = pos < visible;
  __syncthreads();
  for (int reject = 0; reject < visible - 2048; ++reject) {
    float value = INFINITY;
    int id = -1;
    for (int pos = tid; pos < visible; pos += 256) {
      const float candidate = scores[t * cached + pos];
      if (selected[t * cached + pos] && Worse(candidate, pos, value, id)) {
        value = candidate;
        id = pos;
      }
    }
    for (int delta = 16; delta > 0; delta /= 2) {
      const float other = __shfl_xor(value, delta, 32);
      const int other_id = __shfl_xor(id, delta, 32);
      if (Worse(other, other_id, value, id)) {
        value = other;
        id = other_id;
      }
    }
    if (lane == 0) {
      worst_value[wave] = value;
      worst_id[wave] = id;
    }
    __syncthreads();
    if (wave == 0) {
      value = lane < 8 ? worst_value[lane] : INFINITY;
      id = lane < 8 ? worst_id[lane] : -1;
      for (int delta = 16; delta > 0; delta /= 2) {
        const float other = __shfl_xor(value, delta, 32);
        const int other_id = __shfl_xor(id, delta, 32);
        if (Worse(other, other_id, value, id)) {
          value = other;
          id = other_id;
        }
      }
      if (lane == 0)
        selected[t * cached + id] = 0;
    }
    __syncthreads();
  }
}
__global__ void DsaSelectKernel(const float* scores, std::uint8_t* selected,
                                std::int32_t* ids, int cached, int first,
                                int extent) {
  extern __shared__ float scratch[];
  float* values = scratch;
  int* order = reinterpret_cast<int*>(values + extent);
  const int t = blockIdx.x, tid = threadIdx.x,
            visible = min(cached, first + t + 1);
  for (int i = tid; i < extent; i += 256) {
    values[i] = i < visible ? scores[t * cached + i] : -INFINITY;
    order[i] = i;
    if (i < cached)
      selected[t * cached + i] = 0;
  }
  if (ids)
    for (int i = tid; i < 2048; i += 256)
      ids[t * 2048 + i] = -1;
  __syncthreads();
  for (int width = 2; width <= extent; width *= 2)
    for (int distance = width / 2; distance > 0; distance /= 2) {
      for (int i = tid; i < extent; i += 256) {
        const int other = i ^ distance;
        if (other > i) {
          const bool descending = (i & width) == 0;
          const bool swap =
              descending
                  ? Better(values[other], order[other], values[i], order[i])
                  : Better(values[i], order[i], values[other], order[other]);
          if (swap) {
            const float v = values[i];
            values[i] = values[other];
            values[other] = v;
            const int id = order[i];
            order[i] = order[other];
            order[other] = id;
          }
        }
      }
      __syncthreads();
    }
  for (int i = tid; i < min(2048, visible); i += 256) {
    selected[t * cached + order[i]] = 1;
    if (ids)
      ids[t * 2048 + i] = order[i];
  }
}
bool Valid(int tokens, int cached, int first) {
  return tokens > 0 && tokens <= 2048 && cached > 0 && cached <= kMaxContext &&
         first >= 0 && first + tokens <= cached;
}
}  // namespace
bool DsaScores(const float* query, const __half* keys, const float* weights,
               float* scores, int tokens, int cached, int first_position,
               hipStream_t stream) {
  if (!Valid(tokens, cached, first_position))
    return false;
  DsaScoresKernel<<<dim3((cached + 63) / 64, tokens), 128, 0, stream>>>(
      query, keys, weights, scores, cached, first_position);
  return true;
}
bool DsaScoresF16(const __half* query, const __half* keys, const float* weights,
                  float* scores, int tokens, int cached, int first_position,
                  hipStream_t stream) {
  if (!Valid(tokens, cached, first_position))
    return false;
  if (tokens >= 16 && cached >= 32768)
    DsaGroupedScores<16><<<dim3((cached + 15) / 16, (tokens + 15) / 16), 128,
                          0, stream>>>(query, keys, weights, scores, tokens,
                                      cached, first_position);
  else if (tokens >= 8)
    DsaGroupedScores<4><<<dim3((cached + 15) / 16, (tokens + 3) / 4), 128, 0,
                         stream>>>(query, keys, weights, scores, tokens, cached,
                                   first_position);
  else
    DsaScoresKernel<<<dim3((cached + 63) / 64, tokens), 128, 0, stream>>>(
        query, keys, weights, scores, cached, first_position);
  return hipGetLastError() == hipSuccess;
}
bool DsaSelect(const float* scores, std::uint8_t* selected, std::int32_t* ids,
               int tokens, int cached, int first_position, hipStream_t stream) {
  if (!Valid(tokens, cached, first_position))
    return false;
  if (cached > 4096)
    return DsaSelectLong(scores, selected, ids, tokens, cached, first_position,
                         stream);
  if (!ids && cached <= 2080) {
    DsaShortTailMaskKernel<<<tokens, 256, 0, stream>>>(scores, selected, cached,
                                                       first_position);
    return true;
  }
  int extent = 1;
  while (extent < cached)
    extent *= 2;
  DsaSelectKernel<<<tokens, 256, extent * (sizeof(float) + sizeof(int)),
                    stream>>>(scores, selected, ids, cached, first_position,
                              extent);
  return true;
}
bool DsaMask(const float* query, const __half* keys, const float* weights,
             float* scratch, std::uint8_t* selected, int tokens, int cached,
             int first, hipStream_t stream) {
  if (!Valid(tokens, cached, first) || !selected)
    return false;
  if (cached <= 2048) {
    DsaCausalMaskKernel<<<tokens, 256, 0, stream>>>(selected, cached, first);
    return true;
  }
  if (!query || !keys || !weights || !scratch)
    return false;
  return DsaScores(query, keys, weights, scratch, tokens, cached, first,
                   stream) &&
         DsaSelect(scratch, selected, nullptr, tokens, cached, first, stream);
}
}  // namespace gufo::models::gigachat4

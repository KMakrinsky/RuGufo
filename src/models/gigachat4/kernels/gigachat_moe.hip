#include <cmath>

#include "gigachat_moe.hpp"

namespace gufo::models::gigachat4 {
namespace {

__global__ void RouterLogitsKernel(const float* x, const float* w,
                                   float* logits) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= kExperts)
    return;
  x += blockIdx.y * kHidden;
  w += row * kHidden;
  float sum = 0.0f;
#pragma unroll 8
  for (int i = lane; i < kHidden; i += 32)
    sum = fmaf(x[i], w[i], sum);
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_down(sum, offset, 32);
  if (lane == 0)
    logits[blockIdx.y * kExperts + row] = sum;
}

// F32 prompt router: sixteen expert waves reuse an eight-token input tile in
// LDS. Keep exactly the scalar path's 80 FMAs per lane and descending warp sum.
__global__ void RouterPrefillKernel(const float* x, const float* w,
                                    float* logits, int rows) {
  constexpr int T = 8, K = 256;
  __shared__ float tile[T][K];
  const int tid = threadIdx.x, lane = tid % 32;
  const int expert = blockIdx.x * 16 + tid / 32, first = blockIdx.y * T;
  float sum[T] = {};
  for (int base = 0; base < kHidden; base += K) {
    for (int i = tid; i < T * K; i += 512) {
      const int t = i / K, col = i % K;
      tile[t][col] =
          first + t < rows ? x[(first + t) * kHidden + base + col] : 0;
    }
    float weights[K / 32];
#pragma unroll
    for (int j = 0; j < K / 32; ++j)
      weights[j] = w[expert * kHidden + base + j * 32 + lane];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < K / 32; ++j)
#pragma unroll
      for (int t = 0; t < T; ++t)
        sum[t] = fmaf(tile[t][j * 32 + lane], weights[j], sum[t]);
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    for (int offset = 16; offset > 0; offset /= 2)
      sum[t] += __shfl_down(sum[t], offset, 32);
    if (lane == 0 && first + t < rows)
      logits[(first + t) * kExperts + expert] = sum[t];
  }
}

__device__ void MaxPair(float& value, int& index) {
  for (int offset = 16; offset > 0; offset /= 2) {
    float other = __shfl_down(value, offset, 32);
    int other_index = __shfl_down(index, offset, 32);
    if (threadIdx.x % 32 + offset < 32 &&
        (other > value || (other == value && other_index < index))) {
      value = other;
      index = other_index;
    }
  }
}

__global__ void SelectExpertsKernel(const float* logits,
                                    const float* correction, std::int32_t* ids,
                                    float* weights, std::uint32_t* counts) {
  __shared__ float probabilities[kExperts];
  __shared__ float best_values[8];
  __shared__ int best_indices[8];
  __shared__ int chosen;
  const int e = threadIdx.x;
  float score = -INFINITY;
  if (e < kExperts) {
    probabilities[e] = 1.0f / (1.0f + expf(-logits[blockIdx.x * kExperts + e]));
    score = probabilities[e] + correction[e];
  }
  __syncthreads();
  for (int slot = 0; slot < kUsed; ++slot) {
    float value = score;
    int index = e;
    MaxPair(value, index);
    if (e % 32 == 0) {
      best_values[e / 32] = value;
      best_indices[e / 32] = index;
    }
    __syncthreads();
    if (e < 32) {
      value = e < 8 ? best_values[e] : -INFINITY;
      index = e < 8 ? best_indices[e] : 256;
      MaxPair(value, index);
      if (e == 0) {
        chosen = index;
        ids[blockIdx.x * kUsed + slot] = index;
        weights[blockIdx.x * kUsed + slot] = probabilities[index];
        if (counts)
          atomicAdd(counts + index, 1u);
      }
    }
    __syncthreads();
    if (e == chosen)
      score = -INFINITY;
  }
  if (e == 0) {
    float sum = 0.0f;
    for (int slot = 0; slot < kUsed; ++slot)
      sum += weights[blockIdx.x * kUsed + slot];
    sum = fmaxf(sum, 6.103515625e-5f);
    for (int slot = 0; slot < kUsed; ++slot)
      weights[blockIdx.x * kUsed + slot] =
          (weights[blockIdx.x * kUsed + slot] / sum) * 2.5f;
  }
}

__global__ void PrefillBoundsKernel(const std::uint32_t* counts,
                                    std::int32_t* bounds, std::int32_t* tiles48,
                                    std::int32_t* tiles128,
                                    std::int32_t* tile_counts) {
  __shared__ int sizes[kExperts];
  const int e = threadIdx.x;
  if (e < kExperts)
    sizes[e] = int(counts[e]);
  __syncthreads();
  if (e >= kExperts)
    return;
  int start = 0, t48 = 0, t128 = 0;
  for (int j = 0; j < e; ++j) {
    start += ((sizes[j] + 15) / 16) * 16;
    t48 += (sizes[j] + 47) / 48;
    t128 += (sizes[j] + 127) / 128;
  }
  const int n = sizes[e];
  bounds[e] = start;
  for (int t = 0; t < (n + 47) / 48; ++t)
    tiles48[t48 + t] = e | (t << 16);
  for (int t = 0; t < (n + 127) / 128; ++t)
    tiles128[t128 + t] = e | (t << 16);
  if (e == kExperts - 1) {
    bounds[kExperts] = start + ((n + 15) / 16) * 16;
    tile_counts[0] = t48 + (n + 47) / 48;
    tile_counts[1] = t128 + (n + 127) / 128;
  }
}

__global__ void PrefillScatterKernel(const std::int32_t* ids,
                                     const std::int32_t* bounds,
                                     std::int32_t* rows_in,
                                     std::int32_t* rows_out, int slots) {
  __shared__ int wave_count[8];
  const int e = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  int offset = bounds[e];
  for (int first = 0; first < slots; first += 256) {
    const int slot = first + tid;
    const bool hit = slot < slots && ids[slot] == e;
    const auto mask = static_cast<std::uint32_t>(__ballot(hit));
    if (lane == 0)
      wave_count[wave] = __popc(mask);
    __syncthreads();
    int rank = __popc(mask & ((std::uint32_t{1} << lane) - 1));
    for (int w = 0; w < wave; ++w)
      rank += wave_count[w];
    if (hit) {
      rows_in[offset + rank] = slot / kUsed;
      rows_out[offset + rank] = slot;
    }
    for (int w = 0; w < 8; ++w)
      offset += wave_count[w];
    __syncthreads();
  }
}

__global__ void ClippedSwiGluKernel(const float* gate, const float* up,
                                    float* output, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float g = fminf(gate[i], 10.0f);
  const float u = fminf(fmaxf(up[i], -10.0f), 10.0f);
  output[i] = (g / (1.0f + expf(-g))) * u;
}

template<class Input>
__global__ void CombineExpertsKernel(const Input* routed, const float* weights,
                                     const float* shared, float* output) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kHidden)
    return;
  const int t = blockIdx.y;
  float sum = 0.0f;
  for (int s = 0; s < kUsed; ++s)
    sum +=
        float(routed[(t * kUsed + s) * kHidden + i]) * weights[t * kUsed + s];
  output[t * kHidden + i] = sum + shared[t * kHidden + i];
}
template<class Input, class Output>
__global__ void ConvertKernel(const Input* input, Output* output, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = static_cast<Output>(input[i]);
}
__global__ void AddResidualKernel(const float* residual, const float* branch,
                                  float* output, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = residual[i] + branch[i];
}
}  // namespace

void RouterLogits(const float* input, const float* weight, float* logits,
                  int tokens, hipStream_t stream) {
  if (tokens >= 8) {
    RouterPrefillKernel<<<dim3(kExperts / 16, (tokens + 7) / 8), 512, 0,
                          stream>>>(input, weight, logits, tokens);
    return;
  }
  RouterLogitsKernel<<<dim3((kExperts + 3) / 4, tokens), 128, 0, stream>>>(
      input, weight, logits);
}
void SelectExperts(const float* logits, const float* correction,
                   std::int32_t* ids, float* weights, int tokens,
                   hipStream_t stream, std::uint32_t* counts) {
  SelectExpertsKernel<<<tokens, 256, 0, stream>>>(logits, correction, ids,
                                                  weights, counts);
}
void ClippedSwiGlu(const float* gate, const float* up, float* output,
                   int elements, hipStream_t stream) {
  ClippedSwiGluKernel<<<(elements + 255) / 256, 256, 0, stream>>>(
      gate, up, output, elements);
}
void PrefillRoutes(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* bounds, std::int32_t* rows_in,
                   std::int32_t* rows_out, std::int32_t* tiles48,
                   std::int32_t* tiles128, std::int32_t* tile_counts,
                   int tokens, hipStream_t stream) {
  const std::size_t bytes = (tokens * kUsed + kExperts * 15) * sizeof(int);
  (void)hipMemsetAsync(rows_in, 0xff, bytes, stream);
  (void)hipMemsetAsync(rows_out, 0xff, bytes, stream);
  PrefillBoundsKernel<<<1, 256, 0, stream>>>(counts, bounds, tiles48, tiles128,
                                             tile_counts);
  PrefillScatterKernel<<<kExperts, 256, 0, stream>>>(ids, bounds, rows_in,
                                                     rows_out, tokens * kUsed);
}
void CombineExperts(const float* routed, const float* weights,
                    const float* shared, float* output, int tokens,
                    hipStream_t stream) {
  CombineExpertsKernel<<<dim3((kHidden + 255) / 256, tokens), 256, 0, stream>>>(
      routed, weights, shared, output);
}
void CombineExperts(const __half* routed, const float* weights,
                    const float* shared, float* output, int tokens,
                    hipStream_t stream) {
  CombineExpertsKernel<<<dim3((kHidden + 255) / 256, tokens), 256, 0, stream>>>(
      routed, weights, shared, output);
}
void ToHalf(const float* input, __half* output, int elements,
            hipStream_t stream) {
  ConvertKernel<<<(elements + 255) / 256, 256, 0, stream>>>(input, output,
                                                            elements);
}
void ToFloat(const __half* input, float* output, int elements,
             hipStream_t stream) {
  ConvertKernel<<<(elements + 255) / 256, 256, 0, stream>>>(input, output,
                                                            elements);
}
void AddResidual(const float* residual, const float* branch, float* output,
                 int elements, hipStream_t stream) {
  AddResidualKernel<<<(elements + 255) / 256, 256, 0, stream>>>(
      residual, branch, output, elements);
}
}  // namespace gufo::models::gigachat4

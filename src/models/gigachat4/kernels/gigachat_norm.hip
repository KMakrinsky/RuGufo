#include <cmath>

#include "gigachat_norm.hpp"

namespace gufo::models::gigachat4 {
namespace {
__device__ float SumWave(float value) {
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_down(value, offset, 32);
  return value;
}
__device__ float GateChannel(float norm, const float* down,
                             const float* hidden) {
  float value = 0;
#pragma unroll
  for (int rank = 0; rank < 16; ++rank)
    value = fmaf(down[rank], hidden[rank], value);
  return (norm * (1.0f / (1.0f + expf(-value)))) * 2.0f;
}

template<bool Residual, bool Split = false>
__global__ void GatedNormKernel(const float* input, const float* gamma,
                                const float* up, const float* down,
                                float* output, int width, float epsilon,
                                const float* residual) {
  extern __shared__ float storage[];
  float* norm = storage;
  float* partial = norm + width;
  float* hidden = partial + 8;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  input += blockIdx.x * width;
  output += blockIdx.x * (Split ? width + 16 : width);
  float sum = 0;
  for (int i = tid; i < width; i += 256)
    sum = fmaf(input[i], input[i], sum);
  sum = SumWave(sum);
  if (lane == 0)
    partial[wave] = sum;
  __syncthreads();
  if (wave == 0) {
    sum = SumWave(lane < 8 ? partial[lane] : 0.0f);
    if (lane == 0)
      partial[0] = rsqrtf(sum / float(width) + epsilon);
  }
  __syncthreads();
  const float inverse = partial[0];
  for (int i = tid; i < width; i += 256)
    norm[i] = (input[i] * inverse) * gamma[i];
  __syncthreads();
  const int first_rank = Split ? blockIdx.y * 4 : 0;
  for (int rank = first_rank + wave; rank < first_rank + (Split ? 4 : 16);
       rank += 8) {
    float value = 0;
#pragma unroll 8
    for (int i = lane; i < width; i += 32)
      value = fmaf(up[rank * width + i], norm[i], value);
    value = SumWave(value);
    if (lane == 0) {
      if constexpr (Split)
        output[width + rank] = value / (1.0f + expf(-value));
      else
        hidden[rank] = value / (1.0f + expf(-value));
    }
  }
  if constexpr (Split) {
    if (blockIdx.y == 0)
      for (int i = tid; i < width; i += 256)
        output[i] = norm[i];
    return;
  }
  __syncthreads();
  for (int i = tid; i < width; i += 256) {
    float result = GateChannel(norm[i], down + i * 16, hidden);
    if constexpr (Residual) {
      asm volatile("" : "+v"(result));
      result = residual[blockIdx.x * width + i] + result;
    }
    output[i] = result;
  }
}
__global__ void FinishGate(const float* rows, const float* down, float* output,
                           int width, const float* residual) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (i >= width)
    return;
  const float* row = rows + t * (width + 16);
  float result = GateChannel(row[i], down + i * 16, row + width);
  if (residual) {
    asm volatile("" : "+v"(result));
    result += residual[t * width + i];
  }
  output[t * width + i] = result;
}
}  // namespace
bool GatedNorm(const float* input, const float* gamma, const float* gate_up,
               const float* gate_down, float* output, int tokens, int width,
               float epsilon, hipStream_t stream, const float* residual,
               float* scratch) {
  if (width < 1 || width > 8192 || tokens < 1 || !(epsilon > 0))
    return false;
  if (scratch && tokens <= 8 && width >= 512) {
    GatedNormKernel<false, true>
        <<<dim3(tokens, 4), 256, (width + 24) * sizeof(float), stream>>>(
            input, gamma, gate_up, gate_down, scratch, width, epsilon, nullptr);
    FinishGate<<<dim3((width + 127) / 128, tokens), 128, 0, stream>>>(
        scratch, gate_down, output, width, residual);
  } else if (residual)
    GatedNormKernel<true>
        <<<tokens, 256, (width + 24) * sizeof(float), stream>>>(
            input, gamma, gate_up, gate_down, output, width, epsilon, residual);
  else
    GatedNormKernel<false>
        <<<tokens, 256, (width + 24) * sizeof(float), stream>>>(
            input, gamma, gate_up, gate_down, output, width, epsilon, nullptr);
  return true;
}
}  // namespace gufo::models::gigachat4

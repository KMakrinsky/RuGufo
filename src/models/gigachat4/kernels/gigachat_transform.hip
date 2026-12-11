#include <cmath>

#include "gigachat_transform.hpp"

namespace gufo::models::gigachat4 {
namespace {
struct ArgmaxValue {
  float value;
  int index, invalid, pad;
};
__device__ ArgmaxValue Best(ArgmaxValue a, ArgmaxValue b) {
  const int invalid = a.invalid | b.invalid;
  if (b.value > a.value || (b.value == a.value && b.index < a.index))
    a = b;
  a.invalid = invalid;
  return a;
}
__device__ ArgmaxValue ReduceArgmax(ArgmaxValue v, ArgmaxValue* waves) {
  const int tid = threadIdx.x, lane = tid & 31;
  for (int d = 16; d; d >>= 1)
    v = Best(v, {__shfl_xor(v.value, d, 32), __shfl_xor(v.index, d, 32),
                 __shfl_xor(v.invalid, d, 32), 0});
  if (lane == 0)
    waves[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    v = tid < 8 ? waves[tid] : ArgmaxValue{-INFINITY, 0x7fffffff, 0, 0};
    for (int d = 16; d; d >>= 1)
      v = Best(v, {__shfl_xor(v.value, d, 32), __shfl_xor(v.index, d, 32),
                   __shfl_xor(v.invalid, d, 32), 0});
  }
  return v;
}
__global__ void ArgmaxPartialKernel(const float* logits, ArgmaxValue* partial,
                                    int width, int chunks) {
  __shared__ ArgmaxValue waves[8];
  ArgmaxValue best{-INFINITY, 0x7fffffff, 0, 0};
  const int row = blockIdx.y;
  for (int j = threadIdx.x; j < 1024; j += 256) {
    const int index = blockIdx.x * 1024 + j;
    if (index < width) {
      const float value = logits[row * width + index];
      best = Best(best, {value, index, !isfinite(value), 0});
    }
  }
  best = ReduceArgmax(best, waves);
  if (threadIdx.x == 0)
    partial[row * chunks + blockIdx.x] = best;
}
__global__ void ArgmaxFinishKernel(const ArgmaxValue* partial,
                                   std::int32_t* indices, int chunks) {
  __shared__ ArgmaxValue waves[8];
  ArgmaxValue best{-INFINITY, 0x7fffffff, 0, 0};
  for (int j = threadIdx.x; j < chunks; j += 256)
    best = Best(best, partial[blockIdx.x * chunks + j]);
  best = ReduceArgmax(best, waves);
  if (threadIdx.x == 0)
    indices[blockIdx.x] = best.invalid ? -1 : best.index;
}
__global__ void EmbedQ4KKernel(const std::uint8_t* table,
                               const std::int32_t* ids, float* output,
                               int width) {
  const int token = blockIdx.x;
  table += std::size_t(ids[token]) * (width / 256) * 144;
  for (int d = threadIdx.x; d < width; d += 256) {
    const auto* b = table + (d / 256) * 144;
    const int within = d % 256, g = within / 32;
    const auto* scales = b + 4;
    const int sc = g < 4 ? scales[g] & 63
                         : (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4);
    const int mn = g < 4 ? scales[g + 4] & 63
                         : (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4);
    const int q = (b[16 + (g / 2) * 32 + within % 32] >> (4 * (g % 2))) & 15;
    const float scale = float(*reinterpret_cast<const __half*>(b)) * float(sc);
    const float minimum =
        float(*reinterpret_cast<const __half*>(b + 2)) * float(mn);
    output[token * width + d] = scale * float(q) - minimum;
  }
}
__global__ void ScaleKernel(float* x, std::size_t n, float scale) {
  const std::size_t i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    x[i] *= scale;
}
__global__ void CopyColumnsKernel(const float* x, float* y, int width, int si,
                                  int so) {
  const int row = blockIdx.x;
  for (int col = threadIdx.x; col < width; col += 256)
    y[row * so + col] = x[row * si + col];
}
__global__ void SigmoidGateKernel(const float* x, const float* gate, float* y,
                                  std::size_t n) {
  const std::size_t i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    y[i] = x[i] / (1.0f + expf(-gate[i]));
}
__global__ void SoftcapKernel(float* x, int n, float cap) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    x[i] = cap * tanhf(x[i] / cap);
}
__global__ void GigaRopeKernel(float* data, int heads, int width, int offset,
                               int first, bool neox) {
  const int row = blockIdx.x, pair = threadIdx.x;
  const float theta_scale = powf(100000.0f, -2.0f / 64.0f);
  const float extrap =
      float(first + row / heads) * powf(theta_scale, float(pair));
  // ggml YaRN correction dimensions floor/ceil, computed from the pinned
  // original context and beta parameters. No frequency-factor tensor exists.
  const float low =
      floorf(64.0f * logf(32768.0f / (32.0f * 2.0f * 3.14159265358979323846f)) /
             (2.0f * logf(100000.0f)));
  const float high =
      ceilf(64.0f * logf(32768.0f / (2.0f * 3.14159265358979323846f)) /
            (2.0f * logf(100000.0f)));
  const float mix =
      1.0f -
      fminf(1.0f, fmaxf(0.0f, (float(pair) - low) / fmaxf(.001f, high - low)));
  const float interp = extrap * .03125f;
  const float theta = interp * (1.0f - mix) + extrap * mix;
  const float magnitude = .7426255941390991f * (1.0f + .1f * logf(32.0f));
  float c, s;
  const int position = first + row / heads;
  if (position >= 4096) {
    // Raising a rounded F32 theta_scale to pair and multiplying by a large
    // position magnifies phase error. Compute the YaRN phase/trigonometry
    // in F64 beyond the previously qualified context, then return to F32.
    const double blend =
        1.0 - fmin(1.0, fmax(0.0, (double(pair) - low) / double(high - low)));
    const double phase = double(position) *
                         pow(100000.0, -double(pair) / 32.0) *
                         ((1.0 - blend) / 32.0 + blend);
    c = float(cos(phase)) * magnitude;
    s = float(sin(phase)) * magnitude;
  } else {
    c = cosf(theta) * magnitude;
    s = sinf(theta) * magnitude;
  }
  const int a = row * width + offset + (neox ? pair : pair * 2);
  const int b = a + (neox ? 32 : 1);
  const float x = data[a], y = data[b];
  data[a] = x * c - y * s;
  data[b] = x * s + y * c;
}
__global__ void Q5ZeroToAffineKernel(const std::uint8_t* input,
                                     std::uint8_t* output, std::size_t blocks) {
  const std::size_t i = blockIdx.x * 256 + threadIdx.x;
  if (i >= blocks)
    return;
  input += i * 22;
  output += i * 24;
  const __half d = *reinterpret_cast<const __half*>(input);
  *reinterpret_cast<__half*>(output) = d;
  *reinterpret_cast<__half*>(output + 2) = __float2half(-16.0f * float(d));
#pragma unroll
  for (int j = 0; j < 20; ++j)
    output[j + 4] = input[j + 2];
}
}  // namespace
void Scale(float* values, std::size_t count, float scale, hipStream_t stream) {
  ScaleKernel<<<(count + 255) / 256, 256, 0, stream>>>(values, count, scale);
}
void EmbedQ4K(const void* table, const std::int32_t* tokens, float* output,
              int count, int width, hipStream_t stream) {
  EmbedQ4KKernel<<<count, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(table), tokens, output, width);
}
void CopyColumns(const float* input, float* output, int rows, int columns,
                 int si, int so, hipStream_t stream) {
  CopyColumnsKernel<<<rows, 256, 0, stream>>>(input, output, columns, si, so);
}
void SigmoidGate(const float* input, const float* gate, float* output,
                 std::size_t count, hipStream_t stream) {
  SigmoidGateKernel<<<(count + 255) / 256, 256, 0, stream>>>(input, gate,
                                                             output, count);
}
void LogitSoftcap(float* logits, int count, float cap, hipStream_t stream) {
  SoftcapKernel<<<(count + 255) / 256, 256, 0, stream>>>(logits, count, cap);
}
void GreedyArgmax(const float* logits, std::int32_t* indices, void* scratch,
                  int rows, int width, hipStream_t stream) {
  const int chunks = (width + 1023) / 1024;
  auto* partial = static_cast<ArgmaxValue*>(scratch);
  ArgmaxPartialKernel<<<dim3(chunks, rows), 256, 0, stream>>>(logits, partial,
                                                              width, chunks);
  ArgmaxFinishKernel<<<rows, 256, 0, stream>>>(partial, indices, chunks);
}
void GigaRope(float* data, int tokens, int heads, int width, int offset,
              int first, bool neox, hipStream_t stream) {
  GigaRopeKernel<<<tokens * heads, 32, 0, stream>>>(data, heads, width, offset,
                                                    first, neox);
}
void Q5ZeroToAffine(const void* input, void* output, std::size_t blocks,
                    hipStream_t stream) {
  Q5ZeroToAffineKernel<<<(blocks + 255) / 256, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(input),
      static_cast<std::uint8_t*>(output), blocks);
}
}  // namespace gufo::models::gigachat4

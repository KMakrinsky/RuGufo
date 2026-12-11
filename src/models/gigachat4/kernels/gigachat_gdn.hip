#include <cmath>

#include "gigachat_gdn.hpp"

namespace gufo::models::gigachat4 {
namespace {
template<bool Single, typename Input>
__global__ void PrepareHeadsKernel(const Input* x, const float* w,
                                   float* history, float* q, float* k, float* v,
                                   int tokens, float* history_after_each) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= tokens * 64)
    return;
  const int t = row / 64, h = row % 64;
  float values[4], sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * 128 + j * 32 + lane;
    float convolution = 0;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const int source = t + tap - 3;
      const float value =
          source < 0 ? history[(source + 3) * 8192 + c] : float(x[source * 8192 + c]);
      convolution = fmaf(value, w[c * 4 + tap], convolution);
    }
    float activated = convolution / (1 + expf(-convolution));
    asm volatile("" : "+v"(activated));
    values[j] = activated;
    sum = fmaf(values[j], values[j], sum);
    if constexpr (Single) {
      // Each channel has exactly one owner; all of its history reads are done.
      const float h1 = history[8192 + c], h2 = history[2 * 8192 + c];
      history[c] = h1;
      history[8192 + c] = h2;
      history[2 * 8192 + c] = x[c];
      if (history_after_each) {
        history_after_each[c] = h1;
        history_after_each[8192 + c] = h2;
        history_after_each[2 * 8192 + c] = x[c];
      }
    }
  }
  float* target;
  if (h < 32) {
    for (int d = 16; d > 0; d /= 2)
      sum += __shfl_xor(sum, d, 32);
    const float scale = rsqrtf(sum + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      values[j] *= scale;
    target = h < 16 ? q + t * 2048 + h * 128 : k + t * 2048 + (h - 16) * 128;
  } else
    target = v + t * 4096 + (h - 32) * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    target[j * 32 + lane] = values[j];
}
template<typename Input>
__global__ void HistoryKernel(const Input* x, float* history, int tokens,
                              float* history_after_each) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 8192)
    return;
  if (history_after_each)
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < 3; ++j) {
        const int row = t + j - 2;
        history_after_each[(t * 3 + j) * 8192 + c] =
            row < 0 ? history[(row + 3) * 8192 + c] : float(x[row * 8192 + c]);
      }
  float last[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int row = tokens + j - 3;
    last[j] = row < 0 ? history[(row + 3) * 8192 + c] : float(x[row * 8192 + c]);
  }
#pragma unroll
  for (int j = 0; j < 3; ++j)
    history[j * 8192 + c] = last[j];
}
__global__ void GatesKernel(const float* alpha_projection,
                            const float* beta_projection, const float* a,
                            const float* dt, float* gate, float* beta,
                            int tokens) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= tokens * 32)
    return;
  const int h = i % 32;
  const float alpha = alpha_projection[i] + dt[h];
  gate[i] = a[h] * (alpha > 20 ? alpha : log1pf(expf(alpha)));
  beta[i] = 1 / (1 + expf(-beta_projection[i]));
}
// Four adjacent value columns share each wave. Eight lanes sum the 128 key
// coordinates of a column; the recurrent state stays in registers across rows.
// A head is split over eight blocks so a single token fills gfx1151's CUs.
template<bool Checkpoint>
__global__ void GdnRecurKernel(const float* q, const float* k, const float* v,
                               const float* g, const float* beta, float* state,
                               float* output, int tokens,
                               float* state_after_each) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x % 8;
  const int col = blockIdx.y * 16 + threadIdx.x / 8;
  state += (h * 128 + col) * 128;
  float s[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    s[j] = state[j * 8 + lane];
  for (int t = 0; t < tokens; ++t) {
    const float* qt = q + (t * 16 + h / 2) * 128;
    const float* kt = k + (t * 16 + h / 2) * 128;
    float qr[16], kr[16], dot = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      qr[j] = qt[j * 8 + lane];
      kr[j] = kt[j * 8 + lane];
      dot = fmaf(s[j], kr[j], dot);
    }
    for (int d = 4; d > 0; d /= 2)
      dot += __shfl_xor(dot, d, 8);
    const float decay = expf(g[t * 32 + h]);
    const float error =
        (v[(t * 32 + h) * 128 + col] - decay * dot) * beta[t * 32 + h];
    float result = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[j] = fmaf(kr[j], error, decay * s[j]);
      result = fmaf(s[j], qr[j], result);
      if constexpr (Checkpoint)
        state_after_each[((t * 32 + h) * 128 + col) * 128 + j * 8 + lane] =
            s[j];
    }
    for (int d = 4; d > 0; d /= 2)
      result += __shfl_xor(result, d, 8);
    if (lane == 0)
      output[(t * 32 + h) * 128 + col] = result * 0.08838834764831845f;
  }
#pragma unroll
  for (int j = 0; j < 16; ++j)
    state[j * 8 + lane] = s[j];
}
template<typename Output>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  const float* nw, Output* output, int rows,
                                  float epsilon) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows)
    return;
  float values[4], sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = raw[row * 128 + j * 32 + lane];
    sum = fmaf(values[j], values[j], sum);
  }
  for (int d = 16; d > 0; d /= 2)
    sum += __shfl_xor(sum, d, 32);
  const float inv = rsqrtf(sum / 128.0f + epsilon);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = j * 32 + lane, i = row * 128 + c;
    output[i] =
        ((values[j] * inv) * nw[c]) * (1.0f / (1.0f + expf(-z[i]))) * 2.0f;
  }
}
}  // namespace
void GdnPrepare(const float* qkv, const float* conv_weight, float* history,
                float* q, float* k, float* v, int tokens, hipStream_t stream,
                float* history_after_each) {
  if (tokens == 1) {
    PrepareHeadsKernel<true><<<16, 128, 0, stream>>>(
        qkv, conv_weight, history, q, k, v, tokens, history_after_each);
  } else {
    PrepareHeadsKernel<false><<<(tokens * 64 + 3) / 4, 128, 0, stream>>>(
        qkv, conv_weight, history, q, k, v, tokens, nullptr);
    // Multiple token blocks can read the old history; update after all readers.
    HistoryKernel<<<32, 256, 0, stream>>>(qkv, history, tokens,
                                          history_after_each);
  }
}
void GdnPreparePacked(const __half* qkv, const float* weight, float* history,
                      float* q, float* k, float* v, int tokens, hipStream_t stream) {
  PrepareHeadsKernel<false><<<(tokens * 64 + 3) / 4, 128, 0, stream>>>(
      qkv, weight, history, q, k, v, tokens, nullptr);
  HistoryKernel<<<32, 256, 0, stream>>>(qkv, history, tokens, nullptr);
}
void GdnGates(const float* alpha, const float* beta_projection, const float* a,
              const float* dt, float* gate_log, float* beta, int tokens,
              hipStream_t stream) {
  GatesKernel<<<(tokens * 32 + 255) / 256, 256, 0, stream>>>(
      alpha, beta_projection, a, dt, gate_log, beta, tokens);
}
bool GdnRecur(const float* q, const float* k, const float* v,
              const float* gate_log, const float* beta, float* state,
              float* output, int tokens, hipStream_t stream,
              float* state_after_each) {
  if (tokens < 1 || tokens > 2048)
    return false;
  if (state_after_each)
    GdnRecurKernel<true><<<dim3(32, 8), 128, 0, stream>>>(
        q, k, v, gate_log, beta, state, output, tokens, state_after_each);
  else
    GdnRecurKernel<false><<<dim3(32, 8), 128, 0, stream>>>(
        q, k, v, gate_log, beta, state, output, tokens, nullptr);
  return true;
}
void GdnEpilogue(const float* raw, const float* z, const float* norm_weight,
                 float* output, int tokens, float epsilon, hipStream_t stream) {
  GdnEpilogueKernel<<<(tokens * 32 + 3) / 4, 128, 0, stream>>>(
      raw, z, norm_weight, output, tokens * 32, epsilon);
}
void GdnEpiloguePacked(const float* raw, const float* z, const float* weight,
                       __half* output, int tokens, float epsilon, hipStream_t stream) {
  GdnEpilogueKernel<<<(tokens * 32 + 3) / 4, 128, 0, stream>>>(
      raw, z, weight, output, tokens * 32, epsilon);
}
}  // namespace gufo::models::gigachat4

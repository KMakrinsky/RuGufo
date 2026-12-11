#include <cmath>

#include "gigachat_mla.hpp"

namespace gufo::models::gigachat4 {
namespace {
template<bool maximum>
__device__ float BlockReduce(float value, float* partial) {
  for (int d = 16; d > 0; d /= 2) {
    const float other = __shfl_xor(value, d, 32);
    value = maximum ? fmaxf(value, other) : value + other;
  }
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  if (lane == 0)
    partial[wave] = value;
  __syncthreads();
  if (wave == 0) {
    value = lane < 8 ? partial[lane] : (maximum ? -INFINITY : 0);
    for (int d = 16; d > 0; d /= 2) {
      const float other = __shfl_xor(value, d, 32);
      value = maximum ? fmaxf(value, other) : value + other;
    }
    if (lane == 0)
      partial[0] = value;
  }
  __syncthreads();
  value = partial[0];
  __syncthreads();
  return value;
}
__global__ void DenseDecodeAttention(const float* query, const __half* kv,
                                     float* output, int cached, int first,
                                     float scale,
                                     const std::uint8_t* selected) {
  extern __shared__ float storage[];
  float* scores = storage;
  float* partial = scores + cached + 576;
  const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid % 32,
            wave = tid / 32;
  const int visible = min(cached, first + t + 1);
  float* qr = scores + cached;
  query += (t * 32 + h) * 576;
  for (int i = tid; i < 576; i += 256)
    qr[i] = query[i];
  __syncthreads();
  for (int pos = wave; pos < visible; pos += 8) {
    float score = -INFINITY;
    if (!selected || selected[t * cached + pos]) {
      score = 0;
#pragma unroll
      for (int j = 0; j < 18; ++j)
        score = fmaf(qr[j * 32 + lane], float(kv[pos * 576 + j * 32 + lane]),
                     score);
      for (int d = 16; d > 0; d /= 2)
        score += __shfl_xor(score, d, 32);
      score *= scale;
    }
    if (lane == 0)
      scores[pos] = score;
  }
  __syncthreads();
  float maximum = -INFINITY;
  for (int pos = tid; pos < visible; pos += 256)
    maximum = fmaxf(maximum, scores[pos]);
  maximum = BlockReduce<true>(maximum, partial);
  float sum = 0;
  for (int pos = tid; pos < visible; pos += 256) {
    const float p = expf(scores[pos] - maximum);
    scores[pos] = p;
    sum += p;
  }
  sum = BlockReduce<false>(sum, partial);
  for (int i = tid; i < 512; i += 256) {
    float value = 0;
#pragma unroll 8
    for (int pos = 0; pos < visible; ++pos)
      value = fmaf(scores[pos], float(kv[pos * 576 + i]), value);
    output[(t * 32 + h) * 512 + i] = value / sum;
  }
}

// Each tile holds 16 selected positions and eight heads. Scatter into dense
// score slots so the denominator uses the same per-lane summation order.
__global__ void SparseDecodeScores(const float* queries, const __half* keys,
                                   const int* list, float* scores, int cached,
                                   float scale) {
  const int t = blockIdx.z, h = blockIdx.y * 8 + threadIdx.x / 32,
            lane = threadIdx.x % 32;
  const int start = blockIdx.x * 16;
  const int* positions = list + t * 2049;
  int count = positions[2048];
  if (count < 1 || count > 2048 || start >= count)
    return;
  const int end = min(16, count - start);
  const int mypos = lane < end ? positions[start + lane] : 0;
  float q[18];
#pragma unroll
  for (int j = 0; j < 18; ++j)
    q[j] = queries[(t * 32 + h) * 576 + j * 32 + lane];
  for (int k = 0; k < end; ++k) {
    const int pos = __shfl(mypos, k, 32);
    float s = 0;
#pragma unroll
    for (int j = 0; j < 18; ++j)
      s = fmaf(q[j], float(keys[pos * 576 + j * 32 + lane]), s);
    for (int d = 16; d; d /= 2)
      s += __shfl_xor(s, d, 32);
    if (!lane)
      scores[(t * 32 + h) * cached + pos] = s * scale;
  }
}
// Transform the selected entries and compact their numerators into the first
// 2048 scratch floats. Stage via shared memory before overwriting dense scores.
__global__ void SparseDecodeSoftmax(float* dense, const int* list,
                                    const std::uint8_t* selected, int cached,
                                    int first) {
  int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  int visible = min(cached, first + t + 1);
  float* scores = dense + (t * 32 + h) * cached;
  const int* positions = list + t * 2049;
  const int count = positions[2048];
  if (count < 1 || count > 2048)
    return;
  __shared__ float partial[8], packed[2048];
  float maximum = -INFINITY;
  for (int pos = tid; pos < visible; pos += 256)
    if (selected[t * cached + pos])
      maximum = fmaxf(maximum, scores[pos]);
  maximum = BlockReduce<true>(maximum, partial);
  float sum = 0;
  for (int pos = tid; pos < visible; pos += 256)
    if (selected[t * cached + pos]) {
      const float p = expf(scores[pos] - maximum);
      scores[pos] = p;
      sum += p;
    }
  sum = BlockReduce<false>(sum, partial);
  for (int j = tid; j < count; j += 256)
    packed[j] = scores[positions[j]];
  __syncthreads();
  for (int j = tid; j < count; j += 256)
    scores[j] = packed[j];
  if (!tid)
    scores[2048] = sum;
}
// Four waves share one 64-channel KV tile for four heads. Keep the ascending
// selected-position FMA sequence for each independent output channel.
__global__ void SparseDecodeValues(const float* scores, const __half* kv,
                                   const int* list, float* output, int cached) {
  const int t = blockIdx.z, h = blockIdx.y * 4 + threadIdx.x / 32,
            lane = threadIdx.x % 32;
  const int channel = blockIdx.x * 64 + 2 * lane;
  const int* positions = list + t * 2049;
  const int n = positions[2048];
  scores += (t * 32 + h) * cached;
  float x = 0, y = 0;
  if (n >= 1 && n <= 2048) {
    for (int start = 0; start < n; start += 32) {
      const int j = start + lane;
      int pos = j < n ? positions[j] : 0;
      float p = j < n ? scores[j] : 0;
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int idx = __shfl(pos, i, 32);
        const float w = __shfl(p, i, 32);
        if (start + i < n) {
          const float2 f = __half22float2(
              *reinterpret_cast<const __half2*>(kv + idx * 576 + channel));
          x = fmaf(w, f.x, x);
          y = fmaf(w, f.y, y);
        }
      }
    }
    x /= scores[2048];
    y /= scores[2048];
  } else {
    x = NAN;
    y = NAN;
  }
  *reinterpret_cast<float2*>(output + (t * 32 + h) * 512 + channel) =
      make_float2(x, y);
}
}  // namespace
bool MlaAttention(const float* query, const __half* cache, float* output,
                  int tokens, int cached_tokens, int first_position,
                  float scale, const std::uint8_t* selected, hipStream_t stream,
                  float* scratch, const std::int32_t* positions) {
  if (tokens < 1 || tokens > 2048 || cached_tokens < 1 ||
      cached_tokens > kMaxContext || first_position < 0 ||
      first_position + tokens > cached_tokens || !(scale > 0))
    return false;
  if (cached_tokens > 4096) {
    if (tokens > 8 || !scratch || !positions || !selected)
      return false;
    SparseDecodeScores<<<dim3(128, 4, tokens), 256, 0, stream>>>(
        query, cache, positions, scratch, cached_tokens, scale);
    if (hipGetLastError() != hipSuccess)
      return false;
    SparseDecodeSoftmax<<<dim3(tokens, 32), 256, 0, stream>>>(
        scratch, positions, selected, cached_tokens, first_position);
    if (hipGetLastError() != hipSuccess)
      return false;
    SparseDecodeValues<<<dim3(8, 8, tokens), 128, 0, stream>>>(
        scratch, cache, positions, output, cached_tokens);
    return hipGetLastError() == hipSuccess;
  }
  DenseDecodeAttention<<<dim3(tokens, 32), 256,
                         (cached_tokens + 576 + 8) * sizeof(float), stream>>>(
      query, cache, output, cached_tokens, first_position, scale, selected);
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::models::gigachat4

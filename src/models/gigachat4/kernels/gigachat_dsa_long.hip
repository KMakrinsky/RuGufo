#include <cmath>

#include "gigachat_dsa.hpp"

namespace gufo::models::gigachat4 {
namespace {
__device__ unsigned Ordered(float value) {
  // The original comparator considers the two signed zeroes equal.
  const unsigned bits = value == 0 ? 0u : __float_as_uint(value);
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}
__device__ int Prefix(int value, int* scratch) {
  const int tid = threadIdx.x;
  scratch[tid] = value;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    const int add = tid >= step ? scratch[tid - step] : 0;
    __syncthreads();
    scratch[tid] += add;
    __syncthreads();
  }
  return scratch[tid] - value;
}
// Find the 2048th score with four byte-radix passes; resolve equal scores by
// position. Storage is independent of cache length and no score is rounded.
__global__ void RadixMask(const float* scores, std::uint8_t* selected,
                          int cached, int first) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int visible = min(cached, first + t + 1);
  __shared__ unsigned histogram[256], prefix, mask, remaining;
  __shared__ int counts[256];
  if (tid == 0) {
    prefix = 0;
    mask = 0;
    remaining = min(2048, visible);
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    histogram[tid] = 0;
    __syncthreads();
    for (int pos = tid; pos < visible; pos += 256) {
      const unsigned key = Ordered(scores[t * cached + pos]);
      if ((key & mask) == prefix)
        atomicAdd(histogram + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    if (tid == 0) {
      for (int bin = 255; bin >= 0; --bin) {
        if (remaining > histogram[bin])
          remaining -= histogram[bin];
        else {
          prefix |= unsigned(bin) << shift;
          break;
        }
      }
      mask |= 255u << shift;
    }
    __syncthreads();
  }
  const int extent = (cached + 255) / 256;
  const int begin = tid * extent, end = min(begin + extent, cached);
  int equals = 0;
  for (int pos = begin; pos < min(end, visible); ++pos)
    equals += Ordered(scores[t * cached + pos]) == prefix;
  int rank = Prefix(equals, counts);
  for (int pos = begin; pos < end; ++pos) {
    bool keep = false;
    if (pos < visible) {
      const unsigned key = Ordered(scores[t * cached + pos]);
      keep = key > prefix || (key == prefix && rank < int(remaining));
      rank += key == prefix;
    }
    selected[t * cached + pos] = keep;
  }
}
// PP consumes the top set in position order. Find its exact score threshold
// and compact consecutive wave-sized spans without a dense mask round-trip.
template<bool EmitMask>
__global__ void RadixPositions(const float* scores, int* positions,
                               int cached, int first, std::uint8_t* output_mask) {
  const int t = blockIdx.x, tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int visible = min(cached, first + t + 1);
  const float* row = scores + t * cached;
  int* output = positions + t * 2049;
  if constexpr (EmitMask) {
    output_mask += t * cached;
    for (int p = visible + tid; p < cached; p += 256) output_mask[p] = 0;
  }
  if (visible <= 2048) {
    for (int p = tid; p < visible; p += 256) {
      output[p] = p;
      if constexpr (EmitMask) output_mask[p] = 1;
    }
    if (tid == 0) output[2048] = visible;
    return;
  }
  __shared__ unsigned histogram[256], prefix, mask, remaining;
  __shared__ int greater[8], equal[8];
  if (tid == 0) {
    prefix = 0;
    mask = 0;
    remaining = 2048;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    const unsigned match = prefix, bits = mask;
    histogram[tid] = 0;
    __syncthreads();
    for (int p = tid; p < visible; p += 256) {
      const unsigned key = Ordered(row[p]);
      if ((key & bits) == match)
        atomicAdd(&histogram[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      for (int bin = 255; bin >= 0; --bin) {
        if (remaining > histogram[bin]) {
          remaining -= histogram[bin];
        } else {
          prefix |= unsigned(bin) << shift;
          mask |= 255u << shift;
          // The entire bin fits. Comparing >= its lowest representable key
          // gives exactly the desired set, regardless of the lower bytes.
          if (remaining == histogram[bin]) remaining = visible;
          break;
        }
      }
    }
    __syncthreads();
    if (remaining == visible) break;
  }
  const unsigned threshold = prefix;
  const int quota = remaining;
  const int span = ((visible + 255) / 256) * 32;
  const int start = wave * span, end = min(start + span, visible);
  const unsigned lower = (1u << lane) - 1;
  int gt = 0, eq = 0;
  for (int base = start; base < end; base += 32) {
    const int p = base + lane;
    const unsigned key = p < end ? Ordered(row[p]) : 0;
    gt += __popc(unsigned(__ballot(p < end && key > threshold)));
    eq += __popc(unsigned(__ballot(p < end && key == threshold)));
  }
  if (lane == 0) { greater[wave] = gt; equal[wave] = eq; }
  __syncthreads();
  int out = 0, ties = 0;
  for (int i = 0; i < wave; ++i) { out += greater[i]; ties += equal[i]; }
  out += min(ties, quota);
  for (int base = start; base < end; base += 32) {
    const int p = base + lane;
    const unsigned key = p < end ? Ordered(row[p]) : 0;
    const unsigned same = unsigned(__ballot(p < end && key == threshold));
    const bool keep = p < end && (key > threshold ||
        (key == threshold && ties + __popc(same & lower) < quota));
    if constexpr (EmitMask) { if (p < end) output_mask[p] = keep; }
    const unsigned selected = unsigned(__ballot(keep));
    if (keep) output[out + __popc(selected & lower)] = p;
    ties += __popc(same);
    out += __popc(selected);
  }
  if (tid == 0) output[2048] = 2048;
}
__global__ void CompactMask(const std::uint8_t* selected, int* positions,
                            int cached) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int extent = (cached + 255) / 256;
  const int begin = tid * extent, end = min(begin + extent, cached);
  __shared__ int counts[256];
  int count = 0;
  for (int p = begin; p < end; ++p)
    count += selected[t * cached + p] != 0;
  int rank = Prefix(count, counts);
  for (int p = begin; p < end; ++p)
    if (selected[t * cached + p]) {
      if (rank < 2048)
        positions[t * 2049 + rank] = p;
      ++rank;
    }
  if (tid == 0)
    positions[t * 2049 + 2048] = counts[255];
}
__global__ void OrderedIds(const float* scores, const std::uint8_t* selected,
                           int* ids, int cached) {
  const int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float values[2048];
  __shared__ int order[2048], counts[256];
  for (int i = tid; i < 2048; i += 256) {
    values[i] = -INFINITY;
    order[i] = 0x7fffffff;
  }
  const int extent = (cached + 255) / 256, begin = tid * extent;
  const int end = min(begin + extent, cached);
  int count = 0;
  for (int p = begin; p < end; ++p)
    count += selected[t * cached + p] != 0;
  int rank = Prefix(count, counts);
  for (int p = begin; p < end; ++p)
    if (selected[t * cached + p] && rank < 2048) {
      values[rank] = scores[t * cached + p];
      order[rank++] = p;
    }
  __syncthreads();
  for (int width = 2; width <= 2048; width *= 2)
    for (int distance = width / 2; distance; distance /= 2) {
      for (int i = tid; i < 2048; i += 256) {
        const int j = i ^ distance;
        if (j > i) {
          const bool better = values[j] > values[i] ||
                              (values[j] == values[i] && order[j] < order[i]);
          const bool worse = values[i] > values[j] ||
                             (values[i] == values[j] && order[i] < order[j]);
          if ((i & width) ? worse : better) {
            const float v = values[i];
            values[i] = values[j];
            values[j] = v;
            const int p = order[i];
            order[i] = order[j];
            order[j] = p;
          }
        }
      }
      __syncthreads();
    }
  for (int i = tid; i < 2048; i += 256)
    ids[t * 2048 + i] = i < counts[255] ? order[i] : -1;
}
}  // namespace

bool DsaSelectLong(const float* scores, std::uint8_t* selected,
                   std::int32_t* ids, int tokens, int cached, int first,
                   hipStream_t stream) {
  RadixMask<<<tokens, 256, 0, stream>>>(scores, selected, cached, first);
  if (ids)
    OrderedIds<<<tokens, 256, 0, stream>>>(scores, selected, ids, cached);
  return hipGetLastError() == hipSuccess;
}
bool DsaPositions(const std::uint8_t* selected, std::int32_t* positions,
                  int tokens, int cached, hipStream_t stream) {
  if (!selected || !positions || tokens < 1 || tokens > 2048 || cached < 1 ||
      cached > kMaxContext)
    return false;
  CompactMask<<<tokens, 256, 0, stream>>>(selected, positions, cached);
  return hipGetLastError() == hipSuccess;
}
bool DsaScorePositions(const float* scores, std::int32_t* positions, int tokens,
                       int cached, int first, hipStream_t stream, std::uint8_t* mask) {
  if (!scores || !positions || tokens < 1 || tokens > 2048 || cached < 1 ||
      cached > kMaxContext || first < 0 || first + tokens > cached) return false;
  if (mask) RadixPositions<true><<<tokens, 256, 0, stream>>>(scores, positions, cached, first, mask);
  else RadixPositions<false><<<tokens, 256, 0, stream>>>(scores, positions, cached, first, nullptr);
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::models::gigachat4

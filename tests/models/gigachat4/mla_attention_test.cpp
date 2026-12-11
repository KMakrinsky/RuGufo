#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_dsa.hpp"
#include "src/models/gigachat4/kernels/gigachat_mla.hpp"
#include "tools/gigachat4/native/probe_support.hpp"

using namespace gufo::models::gigachat4;

namespace {
template<bool Max>
__device__ float ReferenceReduction(float value, float* waves) {
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  for (int d = 16; d; d /= 2) {
    const float other = __shfl_xor(value, d, 32);
    value = Max ? fmaxf(value, other) : value + other;
  }
  if (!lane)
    waves[wave] = value;
  __syncthreads();
  if (!wave) {
    value = lane < 8 ? waves[lane] : (Max ? -INFINITY : 0.f);
    for (int d = 16; d; d /= 2) {
      const float other = __shfl_xor(value, d, 32);
      value = Max ? fmaxf(value, other) : value + other;
    }
    if (!lane)
      waves[0] = value;
  }
  __syncthreads();
  value = waves[0];
  __syncthreads();
  return value;
}

// One block owns a head throughout. Iterate the dense mask directly, so a
// broken compact-position list, incorrect compaction or reordered PV cannot
// reproduce the reference merely by sharing those operations.
__global__ void ReferenceSparseAttention(const float* queries,
                                         const __half* cache,
                                         const std::uint8_t* mask,
                                         float* scratch, float* output,
                                         int cached, int first, float scale) {
  const int t = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  const int lane = tid % 32, wave = tid / 32, visible = first + t + 1;
  float* scores = scratch + (t * 32 + head) * cached;
  __shared__ float waves[8];
  for (int p = wave; p < visible; p += 8) {
    float dot = -INFINITY;
    if (mask[t * cached + p]) {
      dot = 0.f;
      for (int k = lane; k < 576; k += 32)
        dot = fmaf(queries[(t * 32 + head) * 576 + k],
                   float(cache[p * 576 + k]), dot);
      for (int offset = 16; offset; offset /= 2)
        dot += __shfl_xor(dot, offset, 32);
      dot *= scale;
    }
    if (lane == 0)
      scores[p] = dot;
  }
  __syncthreads();
  float max_value = -INFINITY;
  for (int p = tid; p < visible; p += 256)
    max_value = fmaxf(max_value, scores[p]);
  max_value = ReferenceReduction<true>(max_value, waves);
  float sum = 0.f;
  for (int p = tid; p < visible; p += 256) {
    const float e = expf(scores[p] - max_value);
    scores[p] = e;
    sum += e;
  }
  sum = ReferenceReduction<false>(sum, waves);
  for (int k = tid; k < 512; k += 256) {
    float value = 0.f;
    for (int p = 0; p < visible; ++p)
      if (mask[t * cached + p])
        value = fmaf(scores[p], float(cache[p * 576 + k]), value);
    output[(t * 32 + head) * 512 + k] = value / sum;
  }
}
}  // namespace

int main(int argc, char**) try {
  std::mt19937 random(4451);
  std::normal_distribution<float> normal(0, 1);
  int cases = 0, exact_cases = 0;
  double worst_relative = 0;
  const std::vector<std::pair<int, int>> shapes =
      argc > 1 ? std::vector<std::pair<int, int>>{{1, 4097},  {4, 16384},
                                                  {1, 32768}, {4, 33281},
                                                  {1, 65536}, {3, 69632},
                                                  {1, 73728}, {3, kMaxContext},
                                                  {9, 10241}}
               : std::vector<std::pair<int, int>>{
                     {1, 1}, {3, 17}, {9, 33}, {33, 257}, {2, 2053}, {1, 4096}};
  for (const auto shape : shapes) {
    const int n = shape.first, cached = shape.second, first = cached - n;
    const float scale = 0.1308608055114746f;
    for (float magnitude : {0.2f, 2.0f}) {
      std::vector<float> q(n * 32 * 576), output(n * 32 * 512);
      std::vector<__half> kv(cached * 576);
      std::vector<std::uint8_t> selected(n * cached);
      for (auto& value : q)
        value = normal(random) * magnitude;
      for (auto& value : kv)
        value = __float2half(normal(random) * magnitude);
      for (int t = 0; t < n; ++t)
        for (int pos = 0; pos < cached; ++pos)
          // Include whole empty tiles and a guaranteed final visible key.
          selected[t * cached + pos] =
              pos <= first + t &&
              ((pos >= 16 &&
                (cached > 4096 ? pos % ((cached + 2046) / 2047) == 0
                               : pos % 7 != 0)) ||
               pos == first + t);
      Buffer dq(q.size() * 4), dk(kv.size() * 2), ds(selected.size()),
          dy(output.size() * 4), scratch(n * 32 * cached * 4),
          positions(n * 2049 * 4);
      Check(hipMemcpy(dq.data, q.data(), dq.bytes, hipMemcpyHostToDevice));
      Check(hipMemcpy(dk.data, kv.data(), dk.bytes, hipMemcpyHostToDevice));
      Check(
          hipMemcpy(ds.data, selected.data(), ds.bytes, hipMemcpyHostToDevice));
      if (!DsaPositions(static_cast<std::uint8_t*>(ds.data), positions.i(), n,
                        cached, nullptr))
        throw std::runtime_error("position list rejected");
      for (int path : {0, 1, 2}) {
        const bool wmma = path != 0, compact = path == 2;
        if ((compact && cached <= 4096) || (!wmma && n > 8 && cached > 4096))
          continue;
        const bool ok =
            wmma ? MlaPrefillWmma(dq.f(), dk.h(), dy.f(), n, cached, first,
                                  scale, static_cast<std::uint8_t*>(ds.data),
                                  nullptr, compact ? positions.i() : nullptr)
                 : MlaAttention(dq.f(), dk.h(), dy.f(), n, cached, first, scale,
                                static_cast<std::uint8_t*>(ds.data), nullptr,
                                scratch.f(), positions.i());
        if (!ok)
          throw std::runtime_error("valid attention shape rejected");
        Check(
            hipMemcpy(output.data(), dy.data, dy.bytes, hipMemcpyDeviceToHost));
        if (!wmma && cached > 4096) {
          ReferenceSparseAttention<<<dim3(n, 32), 256>>>(
              dq.f(), dk.h(), static_cast<std::uint8_t*>(ds.data), scratch.f(),
              dy.f(), cached, first, scale);
          Check(hipGetLastError());
          std::vector<float> reference(output.size());
          Check(hipMemcpy(reference.data(), dy.data, dy.bytes,
                          hipMemcpyDeviceToHost));
          if (std::memcmp(reference.data(), output.data(), dy.bytes) != 0)
            throw std::runtime_error(
                "sparse decode differs from dense-order FP32 reference");
          ++exact_cases;
        }
        double error = 0, reference_norm = 0;
        for (int t = 0; t < n; ++t)
          for (int h = 0; h < 32; ++h) {
            // Independent scalar double-precision formula. The WMMA oracle
            // accounts only for its declared F16 boundaries, not GPU reduction.
            std::vector<double> scores(cached, -INFINITY), result(512, 0);
            for (int pos = 0; pos <= first + t; ++pos) {
              if (!selected[t * cached + pos])
                continue;
              double dot = 0;
              for (int d = 0; d < 576; ++d) {
                const float source = q[(t * 32 + h) * 576 + d];
                const double query =
                    wmma ? float(__float2half(source * scale)) : source;
                dot += query * float(kv[pos * 576 + d]);
              }
              scores[pos] = wmma ? dot : dot * scale;
            }
            double maximum = -INFINITY, denominator = 0;
            const int tile = wmma ? 16 : cached;
            for (int begin = 0; begin < cached; begin += tile) {
              const int end = std::min(cached, begin + tile);
              const double next =
                  std::max(maximum, *std::max_element(scores.begin() + begin,
                                                      scores.begin() + end));
              const double factor =
                  std::isfinite(maximum) ? std::exp(maximum - next) : 0;
              for (double& value : result)
                value *= factor;
              denominator *= factor;
              for (int pos = begin; pos < end; ++pos) {
                const double p = std::isfinite(scores[pos])
                                     ? std::exp(scores[pos] - next)
                                     : 0;
                denominator += p;
                if (p == 0)
                  continue;
                const double weight = wmma ? float(__float2half(float(p))) : p;
                for (int d = 0; d < 512; ++d)
                  result[d] += weight * float(kv[pos * 576 + d]);
              }
              maximum = next;
            }
            for (int d = 0; d < 512; ++d) {
              const double expected = result[d] / denominator;
              const double actual = output[(t * 32 + h) * 512 + d];
              if (!std::isfinite(actual))
                throw std::runtime_error("non-finite attention");
              error += (actual - expected) * (actual - expected);
              reference_norm += expected * expected;
            }
          }
        const double relative = std::sqrt(error / reference_norm);
        worst_relative = std::max(worst_relative, relative);
        if (relative > (wmma ? 1e-4 : 1e-5)) {
          std::cerr << "n=" << n << " cache=" << cached << " wmma=" << wmma
                    << " amplitude=" << magnitude << " relative=" << relative
                    << '\n';
          throw std::runtime_error("independent attention oracle mismatch");
        }
        ++cases;
      }
    }
  }
  std::cout << "MLA: " << cases << " FP64 cases passed, maximum relative L2 "
            << worst_relative << ", " << exact_cases
            << " bit-exact sparse decode cases\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

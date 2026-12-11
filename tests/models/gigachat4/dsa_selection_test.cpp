#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_dsa.hpp"
#include "src/models/gigachat4/kernels/gigachat_moe.hpp"
#include "tools/gigachat4/native/probe_support.hpp"

using namespace gufo::models::gigachat4;
int main() try {
  std::mt19937 random(2901);
  int cases = 0;
  for (int cached :
       {1, 17, 2048, 2049, 2053, 2080, 2081, 4096, 4097, 8192, 16384, 32768,
        33281, 65536, 65537, 69632, 73728, kMaxContext}) {
    const int n = std::min(cached, 9), first = cached - n;
    std::vector<float> scores(n * cached);
    for (int i = 0; i < int(scores.size()); ++i) {
      const int value = int(random() % 13) - 6;
      scores[i] = i % 31 == 0           ? INFINITY
                  : i % 37 == 0         ? -INFINITY
                  : value == 0 && i % 2 ? -0.0f
                                        : float(value);
    }
    Buffer values(scores.size() * 4), mask(scores.size()), ids(n * 2048 * 4);
    Check(hipMemcpy(values.data, scores.data(), values.bytes,
                    hipMemcpyHostToDevice));
    if (!DsaSelect(values.f(), static_cast<std::uint8_t*>(mask.data), ids.i(),
                   n, cached, first, nullptr))
      throw std::runtime_error("selection rejected valid shape");
    std::vector<std::uint8_t> selected(n * cached);
    std::vector<std::int32_t> actual_ids(n * 2048);
    Check(hipMemcpy(selected.data(), mask.data, mask.bytes,
                    hipMemcpyDeviceToHost));
    Check(hipMemcpy(actual_ids.data(), ids.data, ids.bytes,
                    hipMemcpyDeviceToHost));
    for (int t = 0; t < n; ++t) {
      std::vector<int> order(first + t + 1);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[t * cached + a] > scores[t * cached + b];
      });
      order.resize(std::min<int>(2048, order.size()));
      std::vector<std::uint8_t> expected(cached);
      for (int id : order)
        expected[id] = 1;
      for (int pos = 0; pos < cached; ++pos)
        if (selected[t * cached + pos] != expected[pos])
          throw std::runtime_error("causal/tied selection mask mismatch");
      for (int i = 0; i < 2048; ++i)
        if (actual_ids[t * 2048 + i] != (i < int(order.size()) ? order[i] : -1))
          throw std::runtime_error("stable top-k order mismatch");
    }
    if (!DsaSelect(values.f(), static_cast<std::uint8_t*>(mask.data), nullptr,
                   n, cached, first, nullptr))
      throw std::runtime_error("mask-only selection rejected");
    std::vector<std::uint8_t> mask_only(selected.size());
    Check(hipMemcpy(mask_only.data(), mask.data, mask.bytes,
                    hipMemcpyDeviceToHost));
    if (mask_only != selected)
      throw std::runtime_error(
          "mask-only selection differs from ordered top-k");
    Buffer compact(n * 2049 * 4);
    if (!DsaPositions(static_cast<std::uint8_t*>(mask.data), compact.i(), n,
                      cached, nullptr))
      throw std::runtime_error("position compaction rejected");
    std::vector<int> positions(n * 2049);
    Check(hipMemcpy(positions.data(), compact.data, compact.bytes,
                    hipMemcpyDeviceToHost));
    for (int t = 0; t < n; ++t) {
      int count = 0;
      for (int p = 0; p < cached; ++p)
        if (selected[t * cached + p] && positions[t * 2049 + count++] != p)
          throw std::runtime_error("nonascending or wrong compact position");
      if (count != positions[t * 2049 + 2048])
        throw std::runtime_error("compact count mismatch");
    }
    Buffer direct(n * 2049 * 4);
    Check(hipMemset(mask.data, 0xa5, mask.bytes));
    if (!DsaScorePositions(values.f(), direct.i(), n, cached, first, nullptr,
                           static_cast<std::uint8_t*>(mask.data)))
      throw std::runtime_error("direct selection rejected");
    Check(hipMemcpy(mask_only.data(), mask.data, mask.bytes,
                    hipMemcpyDeviceToHost));
    if (mask_only != selected)
      throw std::runtime_error(
          "fused selection mask differs from ordered top-k");
    std::vector<int> ranked(positions.size());
    Check(hipMemcpy(ranked.data(), direct.data, direct.bytes,
                    hipMemcpyDeviceToHost));
    for (int t = 0; t < n; ++t) {
      const int i = t * 2049, count = positions[i + 2048];
      if (count != ranked[i + 2048] ||
          !std::equal(positions.begin() + i, positions.begin() + i + count,
                      ranked.begin() + i))
        throw std::runtime_error("direct positions differ from stable top-k");
    }
    ++cases;
  }
  // An overfull mask reports its true count without overwriting the list's
  // sentinel; long scalar attention rejects this count instead of reading OOB.
  {
    Buffer mask(4097), compact(2050 * 4);
    Check(hipMemset(mask.data, 1, mask.bytes));
    Check(hipMemset(compact.data, 0x5a, compact.bytes));
    if (!DsaPositions(static_cast<std::uint8_t*>(mask.data), compact.i(), 1,
                      4097, nullptr))
      throw std::runtime_error("overfull mask compaction rejected");
    std::vector<int> positions(2050);
    Check(hipMemcpy(positions.data(), compact.data, compact.bytes,
                    hipMemcpyDeviceToHost));
    if (positions[2048] != 4097 || positions[2049] != 0x5a5a5a5a)
      throw std::runtime_error("overfull mask overwrote position storage");
    for (int i = 0; i < 2048; ++i)
      if (positions[i] != i)
        throw std::runtime_error("overfull mask ordering mismatch");
    if (DsaSelect(nullptr, nullptr, nullptr, 1, kMaxContext + 1, 0, nullptr))
      throw std::runtime_error("out-of-range DSA accepted");
    ++cases;
  }
  // WMMA score formula uses independently rounded query/key inputs.
  for (const auto shape : {std::pair{1, 65},
                           {9, 273},
                           {33, 10241},
                           {16, 32767},
                           {17, 32768},
                           {1, 32769},
                           {17, 69632},
                           {1, 73728},
                           {17, kMaxContext}}) {
    const int n = shape.first, cached = shape.second, first = cached - n;
    std::normal_distribution<float> dist(0, 0.7f);
    std::vector<float> q(n * 64 * 128), weights(n * 64), actual(n * cached);
    std::vector<__half> keys(cached * 128);
    for (auto& value : q)
      value = dist(random);
    for (auto& value : weights)
      value = dist(random);
    for (auto& value : keys)
      value = __float2half(dist(random));
    Buffer dq(q.size() * 4), dw(weights.size() * 4), dk(keys.size() * 2),
        ds(actual.size() * 4);
    Check(hipMemcpy(dq.data, q.data(), dq.bytes, hipMemcpyHostToDevice));
    Check(hipMemcpy(dw.data, weights.data(), dw.bytes, hipMemcpyHostToDevice));
    Check(hipMemcpy(dk.data, keys.data(), dk.bytes, hipMemcpyHostToDevice));
    if (!DsaScores(dq.f(), dk.h(), dw.f(), ds.f(), n, cached, first, nullptr))
      throw std::runtime_error("score shape rejected");
    Check(hipMemcpy(actual.data(), ds.data, ds.bytes, hipMemcpyDeviceToHost));
    Buffer packed(q.size() * 2);
    ToHalf(dq.f(), packed.h(), q.size(), nullptr);
    if (!DsaScoresF16(packed.h(), dk.h(), dw.f(), ds.f(), n, cached, first,
                      nullptr))
      throw std::runtime_error("packed score shape rejected");
    std::vector<float> packed_actual(actual.size());
    Check(hipMemcpy(packed_actual.data(), ds.data, ds.bytes,
                    hipMemcpyDeviceToHost));
    if (std::memcmp(packed_actual.data(), actual.data(), ds.bytes))
      throw std::runtime_error("packed query scores not byte-exact");
    double error = 0, norm = 0;
    for (int t = 0; t < n; ++t)
      for (int pos = 0; pos < cached; ++pos) {
        if (cached > 4096 && pos % 257 != 0 && pos < first)
          continue;
        if (pos > first + t) {
          if (actual[t * cached + pos] != -INFINITY)
            throw std::runtime_error("noncausal score");
          continue;
        }
        double expected = 0;
        for (int h = 0; h < 64; ++h) {
          double dot = 0;
          for (int d = 0; d < 128; ++d)
            dot += double(float(__float2half(q[(t * 64 + h) * 128 + d]))) *
                   float(keys[pos * 128 + d]);
          expected += std::max(dot, 0.0) * weights[t * 64 + h];
        }
        const double diff = actual[t * cached + pos] - expected;
        if (!std::isfinite(diff))
          throw std::runtime_error("non-finite DSA score");
        error += diff * diff;
        norm += expected * expected;
      }
    if (std::sqrt(error / norm) > 1e-5)
      throw std::runtime_error("FP64 indexer mismatch");
    ++cases;
  }
  std::cout << "DSA: " << cases << " independent cases passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

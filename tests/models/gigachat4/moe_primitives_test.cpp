#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_moe.hpp"

using namespace gufo::models::gigachat4;
static void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
template<class T>
struct Device {
  T* data;
  std::size_t size;
  explicit Device(std::size_t n) : size(n) {
    Check(hipMalloc(&data, n * sizeof(T)));
  }
  ~Device() { (void)hipFree(data); }
  void Put(const std::vector<T>& x) {
    Check(hipMemcpy(data, x.data(), size * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Get() {
    std::vector<T> x(size);
    Check(hipMemcpy(x.data(), data, size * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
};
static void Near(double actual, double expected, double tolerance) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
    throw std::runtime_error("numerical mismatch");
}

int main() try {
  int checks = 0;
  for (int n : {1, 3, 33, 2048}) {
    std::vector<__half> half(n * kUsed * kHidden);
    std::vector<float> expanded(half.size()), weights(n * kUsed),
        shared(n * kHidden);
    for (std::size_t i = 0; i < half.size(); ++i) {
      half[i] = __float2half(float(std::sin(i * .17) * .3));
      expanded[i] = float(half[i]);
    }
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = float((i % 11) + 1) / 19;
    for (std::size_t i = 0; i < shared.size(); ++i)
      shared[i] = float(std::cos(i * .13) * .2);
    Device<__half> dh(half.size());
    Device<float> df(expanded.size()), dw(weights.size()), ds(shared.size()),
        da(shared.size()), db(shared.size());
    dh.Put(half);
    df.Put(expanded);
    dw.Put(weights);
    ds.Put(shared);
    CombineExperts(df.data, dw.data, ds.data, da.data, n, nullptr);
    CombineExperts(dh.data, dw.data, ds.data, db.data, n, nullptr);
    const auto a = da.Get(), b = db.Get();
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
      throw std::runtime_error("packed expert combination changed arithmetic");
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < kHidden; ++i) {
        double sum = shared[t * kHidden + i];
        for (int s = 0; s < kUsed; ++s)
          sum += double(expanded[(t * kUsed + s) * kHidden + i]) *
                 weights[t * kUsed + s];
        Near(b[t * kHidden + i], sum, 3e-7);
      }
    ++checks;
  }
  for (int rows : {1, 8, 33}) {
    for (bool ties : {false, true}) {
      std::vector<float> logits(rows * kExperts), bias(kExperts);
      for (int e = 0; e < kExperts; ++e)
        bias[e] = ties ? 0 : ((e * 31) % 197 - 98) * 0.007f;
      for (int t = 0; t < rows; ++t)
        for (int e = 0; e < kExperts; ++e)
          logits[t * kExperts + e] =
              ties ? 0 : ((e * 53 + t * 19) % 401 - 200) * 0.03f;
      Device<float> dl(logits.size()), db(bias.size()), dw(rows * kUsed);
      Device<std::int32_t> di(rows * kUsed);
      Device<unsigned> dc(kExperts);
      dl.Put(logits);
      db.Put(bias);
      Check(hipMemset(dc.data, 0, kExperts * 4));
      SelectExperts(dl.data, db.data, di.data, dw.data, rows, nullptr, dc.data);
      auto ids = di.Get();
      auto weights = dw.Get();
      auto counts = dc.Get();
      std::vector<unsigned> expected_counts(kExperts, 0);
      for (int t = 0; t < rows; ++t) {
        std::vector<double> probs(kExperts), scores(kExperts);
        std::vector<int> order(kExperts);
        std::iota(order.begin(), order.end(), 0);
        for (int e = 0; e < kExperts; ++e) {
          probs[e] = 1.0 / (1.0 + std::exp(-double(logits[t * kExperts + e])));
          scores[e] = probs[e] + bias[e];
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return scores[a] > scores[b]; });
        double sum = 0;
        for (int j = 0; j < kUsed; ++j)
          sum += probs[order[j]];
        for (int j = 0; j < kUsed; ++j) {
          if (ids[t * kUsed + j] != order[j])
            throw std::runtime_error("router ordering");
          ++expected_counts[order[j]];
          Near(weights[t * kUsed + j], probs[order[j]] / sum * 2.5, 2e-6);
        }
      }
      if (counts != expected_counts)
        throw std::runtime_error("expert counts");
      ++checks;
    }
  }
  for (int count : {1, 33, 6144, 25345}) {
    std::vector<float> gate(count), up(count);
    for (int i = 0; i < count; ++i) {
      gate[i] = ((i * 31) % 1001 - 500) * 0.1f;
      up[i] = ((i * 19) % 601 - 300) * 0.1f;
    }
    Device<float> dg(count), du(count), dy(count);
    dg.Put(gate);
    du.Put(up);
    ClippedSwiGlu(dg.data, du.data, dy.data, count, nullptr);
    auto out = dy.Get();
    for (int i = 0; i < count; ++i) {
      double g = std::min(double(gate[i]), 10.0),
             u = std::clamp(double(up[i]), -10.0, 10.0);
      Near(out[i], g / (1 + std::exp(-g)) * u, 1e-4);
    }
    ++checks;
  }
  for (int rows : {1, 7, 8, 9, 33, 129}) {
    std::vector<float> x(rows * kHidden), w(kExperts * kHidden);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = ((i * 13) % 101 - 50.0f) * 0.01f;
    for (std::size_t i = 0; i < w.size(); ++i)
      w[i] = ((i * 29) % 103 - 51.0f) * 0.001f;
    Device<float> dx(x.size()), dw(w.size()), dy(rows * kExperts);
    dx.Put(x);
    dw.Put(w);
    RouterLogits(dx.data, dw.data, dy.data, rows, nullptr);
    auto y = dy.Get();
    for (int t = 0; t < rows; ++t)
      for (int e = 0; e < kExperts; ++e) {
        double sum = 0;
        for (int i = 0; i < kHidden; ++i)
          sum += double(x[t * kHidden + i]) * w[e * kHidden + i];
        Near(y[t * kExperts + e], sum, 1e-5);
      }
    ++checks;
  }
  for (int n : {1, 33, 127, 128, 129, 2048})
    for (bool skewed : {false, true}) {
      std::vector<int> ids(n * kUsed), bounds(kExperts + 1), t48, t128;
      std::vector<std::uint32_t> counts(kExperts);
      for (int s = 0; s < n * kUsed; ++s) {
        ids[s] = skewed ? s % 8 : ((s * 37) + s / 23) % kExperts;
        ++counts[ids[s]];
      }
      for (int e = 0; e < kExperts; ++e) {
        bounds[e + 1] = bounds[e] + ((int(counts[e]) + 15) / 16) * 16;
        for (int t = 0; t < (int(counts[e]) + 47) / 48; ++t)
          t48.push_back(e | (t << 16));
        for (int t = 0; t < (int(counts[e]) + 127) / 128; ++t)
          t128.push_back(e | (t << 16));
      }
      std::vector<int> in(n * kUsed + kExperts * 15, -1), out(in.size(), -1);
      auto cursor = bounds;
      for (int s = 0; s < n * kUsed; ++s) {
        const int at = cursor[ids[s]]++;
        in[at] = s / kUsed;
        out[at] = s;
      }
      Device<int> di(ids.size()), db(bounds.size()), din(in.size()),
          dout(in.size()), dt48(t48.size()), dt128(t128.size()), dc(2);
      Device<std::uint32_t> counts_gpu(counts.size());
      di.Put(ids);
      counts_gpu.Put(counts);
      PrefillRoutes(di.data, counts_gpu.data, db.data, din.data, dout.data,
                    dt48.data, dt128.data, dc.data, n, nullptr);
      const std::vector<int> lengths{int(t48.size()), int(t128.size())};
      if (db.Get() != bounds || din.Get() != in || dout.Get() != out ||
          dt48.Get() != t48 || dt128.Get() != t128 || dc.Get() != lengths)
        throw std::runtime_error(
            "GPU prefill mapping differs from stable CPU map");
      ++checks;
    }
  std::cout << checks << " independent CPU/GPU cases passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}

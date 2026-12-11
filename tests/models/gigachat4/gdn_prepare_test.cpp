#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_gdn.hpp"

using namespace gufo::models::gigachat4;
static void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
template<typename T>
struct Device {
  T* data;
  std::size_t count;
  explicit Device(const std::vector<T>& values) : count(values.size()) {
    Check(hipMalloc(&data, count * sizeof(T)));
    Check(hipMemcpy(data, values.data(), count * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> Get() const {
    std::vector<T> result(count);
    Check(hipMemcpy(result.data(), data, count * sizeof(T),
                    hipMemcpyDeviceToHost));
    return result;
  }
};
static void Near(double actual, double expected) {
  if (!std::isfinite(actual) ||
      std::abs(actual - expected) > 2e-6 + 1e-5 * std::abs(expected))
    throw std::runtime_error("FP64 GDN preparation mismatch");
}
int main() try {
  std::mt19937 rng(789);
  std::normal_distribution<float> dist(0, 0.3f);
  int cases = 0;
  for (int tokens : {1, 2, 3, 8, 9, 32, 33}) {
    std::vector<float> x(tokens * 8192), w(8192 * 4), history(3 * 8192),
        projection(tokens * 64), a(32), dt(32);
    for (auto* vector : {&x, &w, &history, &projection, &dt})
      for (auto& value : *vector)
        value = dist(rng);
    for (auto& value : a)
      value = -std::exp(double(dist(rng)));
    std::vector<__half> packed_x(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      packed_x[i] = __float2half(x[i]);
      x[i] = float(packed_x[i]);
    }
    projection[0] = 80;
    projection[1] = -80;
    projection[32] = 80;
    projection[33] = -80;
    std::vector<double> conv(x.size());
    for (int t = 0; t < tokens; ++t)
      for (int c = 0; c < 8192; ++c) {
        double sum = 0;
        for (int tap = 0; tap < 4; ++tap) {
          const int row = t + tap - 3;
          sum += double(w[c * 4 + tap]) *
                 (row < 0 ? history[(row + 3) * 8192 + c] : x[row * 8192 + c]);
        }
        conv[t * 8192 + c] = sum / (1 + std::exp(-sum));
      }
    Device dx(x), dw(w), dh(history);
    Device dq(std::vector<float>(tokens * 2048)),
        dk(std::vector<float>(tokens * 2048)),
        dv(std::vector<float>(tokens * 4096));
    GdnPrepare(dx.data, dw.data, dh.data, dq.data, dk.data, dv.data, tokens,
               nullptr);
    auto q = dq.Get(), k = dk.Get(), v = dv.Get(), h = dh.Get();
    Device packed_input(packed_x);
    Device packed_history(history);
    GdnPreparePacked(packed_input.data, dw.data, packed_history.data, dq.data,
                     dk.data, dv.data, tokens, nullptr);
    if (dq.Get() != q || dk.Get() != k || dv.Get() != v ||
        packed_history.Get() != h)
      throw std::runtime_error("packed convolution or history mismatch");
    Device norm(std::vector<float>(w.begin(), w.begin() + 128));
    Device activated(std::vector<float>(v.size(), 0));
    Device packed_activated(std::vector<__half>(v.size(), __float2half(0)));
    GdnEpilogue(dv.data, dx.data, norm.data, activated.data, tokens, 1e-6f,
                nullptr);
    GdnEpiloguePacked(dv.data, dx.data, norm.data, packed_activated.data,
                      tokens, 1e-6f, nullptr);
    auto f32 = activated.Get();
    auto f16 = packed_activated.Get();
    for (std::size_t i = 0; i < f32.size(); ++i) {
      const __half expected = __float2half(f32[i]);
      if (std::memcmp(&expected, &f16[i], sizeof(expected)) != 0)
        throw std::runtime_error("packed GDN epilogue rounding mismatch");
    }
    for (int t = 0; t < tokens; ++t)
      for (int head = 0; head < 64; ++head) {
        double inv = 1;
        if (head < 32) {
          double ss = 0;
          for (int i = 0; i < 128; ++i)
            ss += conv[t * 8192 + head * 128 + i] *
                  conv[t * 8192 + head * 128 + i];
          inv = 1 / std::sqrt(ss + float(1e-6));
        }
        for (int i = 0; i < 128; ++i) {
          const double actual = head < 16 ? q[t * 2048 + head * 128 + i]
                                : head < 32
                                    ? k[t * 2048 + (head - 16) * 128 + i]
                                    : v[t * 4096 + (head - 32) * 128 + i];
          Near(actual, conv[t * 8192 + head * 128 + i] * inv);
        }
      }
    for (int j = 0; j < 3; ++j)
      for (int c = 0; c < 8192; ++c) {
        const int row = tokens + j - 3;
        if (h[j * 8192 + c] !=
            (row < 0 ? history[(row + 3) * 8192 + c] : x[row * 8192 + c]))
          throw std::runtime_error("convolution history mismatch");
      }
    std::vector<float> alpha_rows(tokens * 32), beta_rows(tokens * 32);
    for (int t = 0; t < tokens; ++t)
      for (int h = 0; h < 32; ++h) {
        alpha_rows[t * 32 + h] = projection[t * 64 + h];
        beta_rows[t * 32 + h] = projection[t * 64 + 32 + h];
      }
    Device dp(alpha_rows), dbp(beta_rows), da(a), dd(dt),
        dg(std::vector<float>(tokens * 32)),
        db(std::vector<float>(tokens * 32));
    GdnGates(dp.data, dbp.data, da.data, dd.data, dg.data, db.data, tokens,
             nullptr);
    auto gate = dg.Get(), beta = db.Get();
    for (int t = 0; t < tokens; ++t)
      for (int head = 0; head < 32; ++head) {
        double alpha = double(projection[t * 64 + head]) + dt[head];
        Near(gate[t * 32 + head],
             a[head] * (std::max(alpha, 0.0) +
                        std::log1p(std::exp(-std::abs(alpha)))));
        Near(beta[t * 32 + head],
             1 / (1 + std::exp(-double(projection[t * 64 + 32 + head]))));
      }
    ++cases;
  }
  std::cout
      << cases
      << " FP64 GDN convolution/normalization/gate/history cases passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

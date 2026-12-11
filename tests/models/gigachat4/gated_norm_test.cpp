#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_norm.hpp"

using gufo::models::gigachat4::GatedNorm;
static void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
struct Device {
  float* data;
  explicit Device(const std::vector<float>& x) {
    Check(hipMalloc(&data, x.size() * sizeof(float)));
    Check(hipMemcpy(data, x.data(), x.size() * sizeof(float),
                    hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

int main() try {
  constexpr float epsilon = 1e-5f;
  int cases = 0;
  double largest_error = 0;
  std::mt19937 rng(9347);
  std::normal_distribution<float> normal(0, 1);
  for (int width : {128, 512, 513, 1536, 2560, 8192}) {
    for (int tokens : {1, 8, 33}) {
      for (float scale : {0.0f, 0.0001f, 0.7f}) {
        std::vector<float> x(width * tokens), gamma(width), up(16 * width),
            down(width * 16);
        for (auto& v : x)
          v = normal(rng) * scale;
        for (auto& v : gamma)
          v = 1 + normal(rng) * 0.1f;
        for (auto& v : up)
          v = normal(rng) * float(0.5 / std::sqrt(width));
        for (auto& v : down)
          v = normal(rng) * 0.1f;
        // Independent double-precision composition of the published formula.
        std::vector<double> expected(x.size()), z(width), h(16);
        for (int t = 0; t < tokens; ++t) {
          double ss = 0;
          for (int i = 0; i < width; ++i)
            ss += double(x[t * width + i]) * x[t * width + i];
          const double inv = 1 / std::sqrt(ss / width + epsilon);
          for (int i = 0; i < width; ++i)
            z[i] = double(x[t * width + i]) * inv * gamma[i];
          for (int r = 0; r < 16; ++r) {
            double v = 0;
            for (int i = 0; i < width; ++i)
              v += double(up[r * width + i]) * z[i];
            h[r] = v / (1 + std::exp(-v));
          }
          for (int i = 0; i < width; ++i) {
            double v = 0;
            for (int r = 0; r < 16; ++r)
              v += double(down[i * 16 + r]) * h[r];
            expected[t * width + i] = 2 * z[i] / (1 + std::exp(-v));
          }
        }
        Device dx(x), dg(gamma), du(up), dd(down);
        // In-place output is part of the contract, also tests all readers
        // finish.
        if (!GatedNorm(dx.data, dg.data, du.data, dd.data, dx.data, tokens,
                       width, epsilon, nullptr))
          throw std::runtime_error("valid shape rejected");
        Check(hipGetLastError());
        std::vector<float> actual(x.size());
        Check(hipMemcpy(actual.data(), dx.data, actual.size() * 4,
                        hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < actual.size(); ++i) {
          const double error = std::abs(actual[i] - expected[i]);
          largest_error = std::max(largest_error, error);
          if (!std::isfinite(actual[i]) ||
              error > 3e-5 + 2e-5 * std::abs(expected[i]))
            throw std::runtime_error("FP64 GatedNorm oracle mismatch");
        }
        ++cases;
        Device original(x), residual(x),
            workspace(std::vector<float>(tokens * (width + 16)));
        if (tokens <= 8) {
          Device inplace(x);
          if (!GatedNorm(inplace.data, dg.data, du.data, dd.data, inplace.data,
                         tokens, width, epsilon, nullptr, nullptr,
                         workspace.data))
            throw std::runtime_error("in-place split shape rejected");
          std::vector<float> split(x.size());
          Check(hipMemcpy(split.data(), inplace.data,
                          split.size() * sizeof(float), hipMemcpyDeviceToHost));
          if (split != actual)
            throw std::runtime_error("split GatedNorm changed in-place values");
        }
        if (!GatedNorm(original.data, dg.data, du.data, dd.data, residual.data,
                       tokens, width, epsilon, nullptr, residual.data,
                       workspace.data))
          throw std::runtime_error("residual shape rejected");
        std::vector<float> fused(x.size());
        Check(hipMemcpy(fused.data(), residual.data, fused.size() * 4,
                        hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < fused.size(); ++i) {
          const float separate = x[i] + actual[i];
          const double oracle = x[i] + expected[i];
          if (!std::isfinite(fused[i]) || fused[i] != separate ||
              std::abs(fused[i] - oracle) > 3e-5 + 2e-5 * std::abs(oracle))
            throw std::runtime_error("fused residual mismatch");
        }
        ++cases;
      }
    }
  }
  if (GatedNorm(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 8193, epsilon,
                nullptr) ||
      GatedNorm(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 2560, epsilon,
                nullptr) ||
      GatedNorm(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 2560, 0,
                nullptr))
    throw std::runtime_error("invalid shape accepted");
  std::cout << cases
            << " FP64 GatedNorm cases passed; max_abs=" << largest_error
            << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

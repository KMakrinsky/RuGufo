#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_transform.hpp"

using namespace gufo::models::gigachat4;
static void Check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
struct Device {
  void* p = nullptr;
  explicit Device(std::size_t bytes) { Check(hipMalloc(&p, bytes)); }
  ~Device() { (void)hipFree(p); }
  void Put(const void* x, std::size_t n) {
    Check(hipMemcpy(p, x, n, hipMemcpyHostToDevice));
  }
  void Get(void* x, std::size_t n) {
    Check(hipMemcpy(x, p, n, hipMemcpyDeviceToHost));
  }
};
static void Half(std::uint8_t* p, float f) {
  const __half h = __float2half(f);
  std::memcpy(p, &h, 2);
}
static float ReadHalf(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, 2);
  return float(h);
}

int main() try {
  int cases = 0;
  // Encode known logical Q5 values; compare every decoded value after
  // conversion.
  constexpr int blocks = 257;
  std::vector<std::uint8_t> source(blocks * 22), converted(blocks * 24);
  for (int b = 0; b < blocks; ++b) {
    auto* p = source.data() + 22 * b;
    Half(p, (b % 2 ? -1.0f : 1.0f) * float(b + 1) / 8192);
    std::uint32_t high = 0;
    for (int j = 0; j < 32; ++j) {
      const int q = (b + j * 7) % 32;
      high |= std::uint32_t(q >> 4) << j;
      p[6 + j % 16] |= std::uint8_t((q & 15) << (4 * (j / 16)));
    }
    std::memcpy(p + 2, &high, 4);
  }
  Device src(source.size()), dst(converted.size());
  src.Put(source.data(), source.size());
  Q5ZeroToAffine(src.p, dst.p, blocks, nullptr);
  dst.Get(converted.data(), converted.size());
  for (int b = 0; b < blocks; ++b)
    for (int j = 0; j < 32; ++j) {
      const auto* p = converted.data() + 24 * b;
      std::uint32_t high;
      std::memcpy(&high, p + 4, 4);
      const int q =
          ((p[8 + j % 16] >> (4 * (j / 16))) & 15) | (((high >> j) & 1) << 4);
      const float actual = ReadHalf(p) * q + ReadHalf(p + 2);
      const float expected =
          ReadHalf(source.data() + 22 * b) * ((b + j * 7) % 32 - 16);
      if (actual != expected)
        throw std::runtime_error("Q5 values changed");
    }
  ++cases;
  // Known Q4_K values cover all six scale/min bits and both nibble halves.
  std::vector<std::uint8_t> table(3 * 144);
  std::vector<float> expect(3 * 256), actual(expect.size());
  std::vector<int> ids = {2, 0, 1};
  for (int row = 0; row < 3; ++row) {
    auto* p = table.data() + row * 144;
    Half(p, .0078125f);
    Half(p + 2, .00390625f);
    for (int g = 0; g < 8; ++g) {
      const int sc = (row * 9 + g * 11) % 64, mn = (row * 17 + g * 13) % 64;
      if (g < 4) {
        p[4 + g] |= sc;
        p[8 + g] |= mn;
      } else {
        p[4 + g + 4] |= (sc & 15) | ((mn & 15) << 4);
        p[4 + g - 4] |= (sc >> 4) << 6;
        p[4 + g] |= (mn >> 4) << 6;
      }
      for (int j = 0; j < 32; ++j) {
        const int q = (row + g + j) % 16;
        p[16 + (g / 2) * 32 + j] |= q << (4 * (g % 2));
      }
    }
  }
  for (int t = 0; t < 3; ++t)
    for (int g = 0; g < 8; ++g)
      for (int j = 0; j < 32; ++j) {
        const int row = ids[t];
        expect[t * 256 + g * 32 + j] =
            .0078125f * ((row * 9 + g * 11) % 64) * ((row + g + j) % 16) -
            .00390625f * ((row * 17 + g * 13) % 64);
      }
  Device tab(table.size()), tid(ids.size() * 4), out(actual.size() * 4);
  tab.Put(table.data(), table.size());
  tid.Put(ids.data(), ids.size() * 4);
  EmbedQ4K(tab.p, static_cast<int*>(tid.p), static_cast<float*>(out.p), 3, 256,
           nullptr);
  out.Get(actual.data(), actual.size() * 4);
  if (actual != expect)
    throw std::runtime_error("Q4 embedding mismatch");
  ++cases;
  double worst = 0;
  for (int kind = 0; kind < 3; ++kind)
    for (int first : {0, 2047, 2048, 4095, 16383, 16384, 32767, 32768, 33279,
                      65535, 65536, 73727}) {
      const int heads = kind == 0 ? 32 : kind == 1 ? 1 : 64;
      const int width = kind == 0 ? 192 : kind == 1 ? 576 : 128;
      const int offset = kind == 0 ? 128 : kind == 1 ? 512 : 0;
      const bool neox = kind == 2;
      std::vector<float> input(heads * width), result(input.size());
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = float(std::sin(i * .713));
      std::vector<double> expected(input.begin(), input.end());
      const double lo = std::floor(
          32 * std::log(32768 / (64 * std::acos(-1.0))) / std::log(100000));
      const double hi = std::ceil(32 * std::log(32768 / (2 * std::acos(-1.0))) /
                                  std::log(100000));
      const double mag = double(.7426255941390991f) * (1 + .1 * std::log(32));
      for (int h = 0; h < heads; ++h)
        for (int j = 0; j < 32; ++j) {
          const double mix = 1 - std::clamp((j - lo) / (hi - lo), 0.0, 1.0);
          const double theta = first * std::pow(100000, -double(j) / 32) *
                               ((1 - mix) / 32 + mix);
          const int a = h * width + offset + (neox ? j : 2 * j),
                    b = a + (neox ? 32 : 1);
          expected[a] =
              mag * (input[a] * std::cos(theta) - input[b] * std::sin(theta));
          expected[b] =
              mag * (input[a] * std::sin(theta) + input[b] * std::cos(theta));
        }
      Device data(input.size() * 4);
      data.Put(input.data(), input.size() * 4);
      GigaRope(static_cast<float*>(data.p), 1, heads, width, offset, first,
               neox, nullptr);
      data.Get(result.data(), result.size() * 4);
      double err = 0, denom = 0;
      for (std::size_t i = 0; i < result.size(); ++i) {
        err += std::pow(result[i] - expected[i], 2);
        denom += expected[i] * expected[i];
        const int d = int(i) % width;
        if ((d < offset || d >= offset + 64) && result[i] != input[i])
          throw std::runtime_error("RoPE touched non-rotary channel");
      }
      const double rel = std::sqrt(err / denom);
      worst = std::max(worst, rel);
      if (!std::isfinite(rel) || rel > 2e-4) {
        std::cerr << "RoPE kind=" << kind << " position=" << first
                  << " relative=" << rel << '\n';
        throw std::runtime_error("RoPE FP64 mismatch");
      }
      ++cases;
    }
  for (int width : {1, 33, 257, 1024, 1025, 128256})
    for (int rows : {1, 4, 8})
      for (bool nonfinite : {false, true}) {
        std::vector<float> x(rows * width);
        std::vector<int> expected(rows), actual(rows);
        for (int row = 0; row < rows; ++row) {
          for (int i = 0; i < width; ++i)
            x[row * width + i] = float((i * 29 + row * 71) % 997) * .01f - 5;
          // Equal maxima in different chunks, including the exact ragged tail.
          x[row * width + width - 1] = 10;
          x[row * width + width / 3] = 10;
          if (nonfinite)
            x[row * width + width / 2] =
                row % 2 ? std::numeric_limits<float>::quiet_NaN()
                        : std::numeric_limits<float>::infinity();
          const auto begin = x.begin() + row * width;
          expected[row] =
              nonfinite ? -1
                        : int(std::max_element(begin, begin + width) - begin);
        }
        Device dx(x.size() * 4), di(rows * 4),
            scratch(rows * ((width + 1023) / 1024) * 16);
        dx.Put(x.data(), x.size() * 4);
        GreedyArgmax(static_cast<float*>(dx.p), static_cast<int*>(di.p),
                     scratch.p, rows, width, nullptr);
        di.Get(actual.data(), actual.size() * 4);
        if (actual != expected)
          throw std::runtime_error("greedy argmax tie/nonfinite/tail mismatch");
        ++cases;
      }
  std::cout << "passed " << cases
            << " transform cases; worst RoPE relative L2=" << worst << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

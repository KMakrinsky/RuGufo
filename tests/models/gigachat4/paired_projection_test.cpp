#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/models/gigachat4/kernels/gigachat_pair.hpp"

using namespace gufo::models::gigachat4;
static void Check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
struct Device {
  void* p;
  template<class T>
  explicit Device(const std::vector<T>& x) {
    Check(hipMalloc(&p, x.size() * sizeof(T)));
    Check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(p); }
};
int main() try {
  std::mt19937 rng(641281);
  int cases = 0, clipped = 0;
  double worst = 0;
  for (int k : {256, 512})
    for (int n : {1, 9, 33, 129})
      for (float amplitude : {.03f, 4.0f}) {
        constexpr int m = 65, e = 3, used = 2;
        std::vector<std::uint8_t> gate(e * m * (k / 256) * 144),
            up(gate.size());
        std::vector<double> wg(e * m * k), wu(wg.size());
        for (int which = 0; which < 2; ++which) {
          auto& bytes = which ? up : gate;
          auto& decoded = which ? wu : wg;
          for (int row = 0; row < e * m; ++row)
            for (int block = 0; block < k / 256; ++block) {
              auto* p = bytes.data() + (row * (k / 256) + block) * 144;
              const __half d = __float2half(.00390625f),
                           dm = __float2half(.001953125f);
              std::memcpy(p, &d, 2);
              std::memcpy(p + 2, &dm, 2);
              for (int group = 0; group < 8; ++group) {
                const int sc = 1 + int(rng() % 63), mn = int(rng() % 64);
                if (group < 4) {
                  p[4 + group] |= sc;
                  p[8 + group] |= mn;
                } else {
                  p[8 + group] |= (sc & 15) | ((mn & 15) << 4);
                  p[group] |= (sc >> 4) << 6;
                  p[4 + group] |= (mn >> 4) << 6;
                }
                for (int j = 0; j < 32; ++j) {
                  const int code = int(rng() % 16);
                  p[16 + (group / 2) * 32 + j] |= code << (4 * (group % 2));
                  decoded[row * k + block * 256 + group * 32 + j] = float(
                      __float2half(float(d) * sc * code - float(dm) * mn));
                }
              }
            }
        }
        std::vector<__half> input(n * k);
        for (auto& v : input)
          v = __float2half(amplitude *
                           (float(int(rng() % 2001) - 1000) / 1000));
        std::vector<int> ids(n * used), counts(e), bounds(e + 1), tiles;
        for (int t = 0; t < n; ++t)
          for (int s = 0; s < used; ++s) {
            const int expert = n == 129 ? s : (t + s) % e;
            ids[t * used + s] = expert;
            ++counts[expert];
          }
        for (int expert = 0; expert < e; ++expert) {
          bounds[expert + 1] =
              bounds[expert] + ((counts[expert] + 15) / 16) * 16;
          for (int t = 0; t < (counts[expert] + 127) / 128; ++t)
            tiles.push_back(expert | (t << 16));
        }
        std::vector<int> rin(bounds.back(), -1), rout(rin.size(), -1),
            cursor = bounds;
        for (int i = 0; i < n * used; ++i) {
          const int at = cursor[ids[i]]++;
          rin[at] = i / used;
          rout[at] = i;
        }
        std::vector<__half> output(n * used * m, __float2half(-999));
        Device dg(gate), du(up), dx(input), dt(tiles), db(bounds), di(rin),
            dout(rout), dy(output);
        if (!ClippedPairQ4F16(dg.p, du.p, static_cast<__half*>(dx.p),
                              static_cast<int*>(dt.p), unsigned(tiles.size()),
                              static_cast<int*>(db.p), static_cast<int*>(di.p),
                              static_cast<int*>(dout.p),
                              static_cast<__half*>(dy.p), m, k, nullptr))
          throw std::runtime_error("paired shape rejected");
        Check(hipMemcpy(output.data(), dy.p, output.size() * 2,
                        hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (int slot = 0; slot < n * used; ++slot)
          for (int row = 0; row < m; ++row) {
            double g = 0, u = 0;
            for (int col = 0; col < k; ++col) {
              const double x = float(input[(slot / used) * k + col]);
              const int at = (ids[slot] * m + row) * k + col;
              g += wg[at] * x;
              u += wu[at] * x;
            }
            if (g > 10 || std::abs(u) > 10)
              ++clipped;
            g = std::min(g, 10.0);
            u = std::clamp(u, -10.0, 10.0);
            const double expected =
                float(__float2half(float((g / (1 + std::exp(-g))) * u)));
            const double actual = float(output[slot * m + row]);
            if (!std::isfinite(actual))
              throw std::runtime_error("nonfinite pair");
            num += (actual - expected) * (actual - expected);
            den += expected * expected;
          }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        worst = std::max(worst, rel);
        if (rel > 1e-3)
          throw std::runtime_error("paired FP64 oracle mismatch");
        ++cases;
      }
  if (!clipped)
    throw std::runtime_error("clipping coverage missing");
  std::cout << "passed " << cases
            << " paired projection cases; clipped=" << clipped
            << " worst relative L2=" << worst << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

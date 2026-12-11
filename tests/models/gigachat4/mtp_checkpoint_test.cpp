#include <algorithm>
#include <cmath>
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
struct Device {
  float* data;
  std::size_t count;
  explicit Device(const std::vector<float>& x) : count(x.size()) {
    Check(hipMalloc(&data, count * 4));
    Check(hipMemcpy(data, x.data(), count * 4, hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<float> Get() const {
    std::vector<float> x(count);
    Check(hipMemcpy(x.data(), data, count * 4, hipMemcpyDeviceToHost));
    return x;
  }
};

int main() try {
  constexpr int S = 32 * 128 * 128, HS = 3 * 8192;
  std::mt19937 rng(731);
  std::normal_distribution<float> random(0, .03f);
  int cases = 0;
  for (int n : {1, 2, 3, 4, 6, 8}) {
    std::vector<float> x(n * 8192), w(4 * 8192), h(HS), state(S),
        gates(n * 32, -.1f), beta(n * 32, .6f);
    for (auto* values : {&x, &w, &h, &state})
      for (auto& value : *values)
        value = random(rng);
    Device dx(x), dw(w), dh(h), ds(state), sequential(state), dg(gates),
        db(beta), dq(std::vector<float>(n * 2048)),
        dk(std::vector<float>(n * 2048)), dv(std::vector<float>(n * 4096)),
        dout(std::vector<float>(n * 4096)),
        one_out(std::vector<float>(n * 4096)),
        snapshots(std::vector<float>(n * S)),
        history_snapshots(std::vector<float>(n * HS));
    GdnPrepare(dx.data, dw.data, dh.data, dq.data, dk.data, dv.data, n, nullptr,
               history_snapshots.data);
    if (!GdnRecur(dq.data, dk.data, dv.data, dg.data, db.data, ds.data,
                  dout.data, n, nullptr, snapshots.data))
      throw std::runtime_error("checkpoint recurrence rejected");
    const auto histories = history_snapshots.Get(), states = snapshots.Get();
    for (int t = 0; t < n; ++t) {
      for (int j = 0; j < 3; ++j)
        for (int c = 0; c < 8192; ++c) {
          const int row = t + j - 2;
          const float expected =
              row < 0 ? h[(row + 3) * 8192 + c] : x[row * 8192 + c];
          if (histories[(t * 3 + j) * 8192 + c] != expected)
            throw std::runtime_error(
                "checkpoint history differs from causal prefix");
        }
      GdnRecur(dq.data + t * 2048, dk.data + t * 2048, dv.data + t * 4096,
               dg.data + t * 32, db.data + t * 32, sequential.data,
               one_out.data + t * 4096, 1, nullptr);
      const auto prefix = sequential.Get();
      if (!std::equal(prefix.begin(), prefix.end(), states.begin() + t * S))
        throw std::runtime_error(
            "checkpoint differs from ordinary scalar continuation");
    }
    if (dout.Get() != one_out.Get() || ds.Get() != sequential.Get())
      throw std::runtime_error("checkpoint recording changed recurrence");
    // Independent double-precision state update for nine dispersed columns,
    // checked at every accepted-prefix boundary, including nonzero initial
    // state.
    const auto q = dq.Get(), k = dk.Get(), v = dv.Get();
    for (int head : {0, 7, 31})
      for (int col : {0, 17, 127}) {
        const int offset = (head * 128 + col) * 128;
        std::vector<double> oracle(state.begin() + offset,
                                   state.begin() + offset + 128);
        for (int t = 0; t < n; ++t) {
          const int kh = (t * 16 + head / 2) * 128;
          const double decay = std::exp(double(gates[t * 32 + head]));
          double dot = 0;
          for (int d = 0; d < 128; ++d)
            dot += oracle[d] * k[kh + d];
          const double error = (v[(t * 32 + head) * 128 + col] - decay * dot) *
                               beta[t * 32 + head];
          for (int d = 0; d < 128; ++d) {
            oracle[d] = decay * oracle[d] + k[kh + d] * error;
            const float actual = states[t * S + offset + d];
            if (!std::isfinite(actual) || std::abs(actual - oracle[d]) >
                                              2e-6 + 2e-5 * std::abs(oracle[d]))
              throw std::runtime_error("checkpoint FP64 state mismatch");
          }
        }
      }
    ++cases;
  }
  std::cout << cases
            << " MTP checkpoint cases passed: causal history, scalar prefixes, "
               "FP64 state\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

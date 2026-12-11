#pragma once
#include <vector>

#include "probe_support.hpp"
#include "src/models/gigachat4/kernels/gigachat_moe.hpp"

namespace gufo::models::gigachat4::native {
struct Mapping {
  int experts, used;
  std::vector<int> bounds, in, out, tiles48, tiles128;
  Buffer db, di, dout, dt48, dt128, tile_counts{2 * 4};
  Mapping(int tokens, int e, int u)
      : experts(e),
        used(u),
        bounds(e + 1),
        in(tokens * u + e * 15),
        out(in.size()),
        db((e + 1) * 4),
        di(in.size() * 4),
        dout(in.size() * 4),
        dt48((e + tokens * u) * 4),
        dt128((e + tokens * u) * 4) {}
  void BuildGpu(const int* ids, const std::uint32_t* counts, int tokens,
                hipStream_t stream) {
    if (experts != 192 || used != 8)
      throw std::runtime_error("GPU mapping requires Giga routed geometry");
    gufo::models::gigachat4::PrefillRoutes(ids, counts, db.i(), di.i(),
                                           dout.i(), dt48.i(), dt128.i(),
                                           tile_counts.i(), tokens, stream);
    int lengths[2];
    Check(hipMemcpyAsync(lengths, tile_counts.data, sizeof(lengths),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    if (lengths[0] < 0 || lengths[1] < 0 ||
        std::size_t(lengths[0]) * 4 > dt48.bytes ||
        std::size_t(lengths[1]) * 4 > dt128.bytes)
      throw std::runtime_error("invalid GPU routing tile counts");
    tiles48.resize(lengths[0]);
    tiles128.resize(lengths[1]);
  }
  void Build(const std::vector<int>& ids, hipStream_t stream) {
    std::vector<int> counts(experts, 0);
    for (int e : ids)
      ++counts.at(e);
    bounds[0] = 0;
    tiles48.clear();
    tiles128.clear();
    for (int e = 0; e < experts; ++e) {
      bounds[e + 1] = bounds[e] + ((counts[e] + 15) / 16) * 16;
      for (int t = 0; t < (counts[e] + 47) / 48; ++t)
        tiles48.push_back(e | (t << 16));
      for (int t = 0; t < (counts[e] + 127) / 128; ++t)
        tiles128.push_back(e | (t << 16));
    }
    std::fill(in.begin(), in.end(), -1);
    std::fill(out.begin(), out.end(), -1);
    auto cursors = bounds;
    for (std::size_t s = 0; s < ids.size(); ++s) {
      int p = cursors[ids[s]]++;
      in[p] = int(s) / used;
      out[p] = int(s);
    }
    auto put = [&](Buffer& b, const std::vector<int>& v) {
      Check(hipMemcpyAsync(b.data, v.data(), v.size() * 4,
                           hipMemcpyHostToDevice, stream));
    };
    put(db, bounds);
    put(di, in);
    put(dout, out);
    put(dt48, tiles48);
    put(dt128, tiles128);
  }
};

}  // namespace gufo::models::gigachat4::native

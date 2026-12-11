// Native GigaChat4 trunk; the TextModelRunner adapter owns API request state.
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <gufo/ext/families/qwen/qwen4exp_kernels.hpp>
#include <gufo/ext/families/qwen/qwen4exp_mmq.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <string>

#include "down_vec.hpp"
#include "probe_support.hpp"
#include "routed_mapping.hpp"
#include "src/models/gigachat4/kernels/gigachat_dsa.hpp"
#include "src/models/gigachat4/kernels/gigachat_gdn.hpp"
#include "src/models/gigachat4/kernels/gigachat_mla.hpp"
#include "src/models/gigachat4/kernels/gigachat_moe.hpp"
#include "src/models/gigachat4/kernels/gigachat_norm.hpp"
#include "src/models/gigachat4/kernels/gigachat_pair.hpp"
#include "src/models/gigachat4/kernels/gigachat_transform.hpp"

namespace gufo::models::gigachat4::native {
using namespace gufo::models::gigachat4;
namespace qwen = gufo::models::qwen4exp::rocm;
constexpr int B = 2048, DsaRows = 256, H = 2560, V = 128256;
static void ProjectStatus(int result) {
  if (result)
    throw std::runtime_error("native quantized projection rejected");
}
struct Weight {
  int type, k, m, experts;
  Buffer buffer;
  Weight(int t, int a, int b, int e, std::size_t bytes)
      : type(t), k(a), m(b), experts(e), buffer(bytes) {}
};
struct LayerState {
  Buffer history, state, keys, index;
  explicit LayerState(bool mla, int capacity)
      : history(mla ? 4 : 3 * 8192 * 4),
        state(mla ? 4 : 32 * 128 * 128 * 4),
        keys(mla ? capacity * 576 * 2 : 4),
        index(mla ? capacity * 128 * 2 : 4) {
    for (auto* b : {&history, &state, &keys, &index})
      Check(hipMemset(b->data, 0, b->bytes));
  }
};
struct NativeModel {
  std::size_t resident_bytes = 0;
  std::function<bool()> cancelled;
  std::map<std::string, std::unique_ptr<Weight>> weights;
  std::vector<std::unique_ptr<LayerState>> states;
  hipStream_t stream{};
  int layers, capacity;
  std::filesystem::path out;
  int trace_step = -1;
  int active_n = 0;
  bool profiling = false;
  bool observe_masks = false;
  bool packed_dsa = true;
  bool fused_sparse = false;
  void ObserveMask(const std::uint8_t* mask, int rows, int cached, int first,
                   int layer) {
    std::vector<std::uint8_t> host(std::size_t(rows) * cached);
    Check(hipMemcpyAsync(host.data(), mask, host.size(), hipMemcpyDeviceToHost,
                         stream));
    Check(hipStreamSynchronize(stream));
    const auto path = out / "mask-occupancy.tsv";
    const bool header = !std::filesystem::exists(path);
    std::ofstream file(path, std::ios::app);
    if (header)
      file << "layer\tquery_position\tvisible\tselected\tactive_tiles\tall_"
              "tiles\n";
    for (int row = 0; row < rows; ++row) {
      const int visible = std::min(cached, first + row + 1);
      int chosen = 0, active = 0;
      for (int tile = 0; tile < visible; tile += 16) {
        int count = 0;
        for (int pos = tile; pos < std::min(tile + 16, visible); ++pos)
          count += host[std::size_t(row) * cached + pos] != 0;
        chosen += count;
        active += count != 0;
      }
      if (chosen != std::min(2048, visible))
        throw std::runtime_error("diagnostic mask cardinality mismatch");
      file << layer << '\t' << first + row << '\t' << visible << '\t' << chosen
           << '\t' << active << '\t' << (visible + 15) / 16 << '\n';
    }
  }
  std::vector<std::string> marks;
  std::vector<hipEvent_t> profile_events;
  int profile_pass = 0;
  void InitProfile() {
    if (!profile_events.empty())
      return;
    profile_events.resize(4096);
    marks.reserve(profile_events.size());
    for (auto& event : profile_events)
      Check(hipEventCreate(&event));
  }
  void Mark(const std::string& label) {
    if (!profiling)
      return;
    InitProfile();
    if (marks.size() == profile_events.size())
      throw std::runtime_error("profile event capacity exceeded");
    Check(hipEventRecord(profile_events[marks.size()], stream));
    marks.push_back(label);
  }
  void FinishProfile(int n) {
    if (!profiling)
      return;
    std::ofstream f(out /
                    ("profile-" + std::to_string(profile_pass++) + ".tsv"));
    f << "stage\tmilliseconds\ttokens\n";
    Check(hipEventSynchronize(profile_events[marks.size() - 1]));
    for (std::size_t i = 1; i < marks.size(); ++i) {
      float ms;
      Check(hipEventElapsedTime(&ms, profile_events[i - 1], profile_events[i]));
      f << marks[i] << '\t' << ms << '\t' << n << '\n';
    }
    marks.clear();
  }
  Mapping routed{B, 192, 8};
  std::map<std::pair<int, int>, std::unique_ptr<Mapping>> fixed_maps;
  Buffer half_input{B * 32 * 576 * 2}, half_output{B * 8 * H * 2};
  Buffer hidden{B * H * 4}, normalized{B * H * 4}, branch{B * H * 4};
  Buffer norm_scratch{8 * (H + 16) * sizeof(float)};
  Buffer qkv{B * 8192 * 4}, z{B * 4096 * 4}, qg{B * 2048 * 4}, kg{B * 2048 * 4},
      vg{B * 4096 * 4};
  Buffer raw{B * 4096 * 4}, alpha{B * 32 * 4}, beta_projection{B * 32 * 4},
      gates{B * 32 * 4}, betas{B * 32 * 4};
  Buffer fgate{32 * 8192 * 4}, fup{32 * 8192 * 4}, fact{B * 8 * 768 * 2},
      fdown{B * 8 * H * 4};
  Buffer shared_act{B * 8192 * 4}, shared{B * H * 4};
  Buffer router{B * 192 * 4}, ids{B * 8 * 4}, mixture{B * 8 * 4},
      counts{192 * 4}, zero_ids{B * 32 * 4}, head_ids{B * 32 * 4};
  Buffer qr{B * 1536 * 4}, qr_norm{B * 1536 * 4}, q{B * 32 * 192 * 4},
      qnope{B * 32 * 128 * 4}, qabs{B * 32 * 512 * 4};
  Buffer kv{B * 576 * 4}, latent{B * 512 * 4}, latent_norm{B * 512 * 4},
      query{B * 32 * 576 * 4}, mla_raw{B * 32 * 512 * 4};
  Buffer iq{B * 64 * 128 * 4}, ik{B * 128 * 4}, iw{B * 64 * 4}, scores,
      selection;
  Buffer positions{DsaRows * 2049 * 4};
  Buffer tokens{B * 4}, logits{V * 4};
  Buffer dense_q8{8 * 8192 / 32 * 36}, batch_logits{8 * V * 4};
  Buffer greedy_ids{8 * 4}, greedy_scratch{8 * ((V + 1023) / 1024) * 16};
  std::unique_ptr<Buffer> features;
  std::vector<int> predictions;
  std::array<float*, 32> checkpoint_state{}, checkpoint_history{};

  explicit NativeModel(const core::GgufReader& reader, int context,
                       bool mtp = false)
      : layers(32),
        capacity(context),
        scores(DsaRows * context * 4),
        selection(DsaRows * context) {
    ProjectStatus(qwen4exp_mmq_init(0));
    std::size_t loaded = 0;
    for (const auto& t : reader.GetTensors()) {
      const std::string name(t.name);
      if (name.starts_with("blk.") &&
          std::stoi(name.substr(4)) >= 32 + int(mtp))
        continue;
      if (t.dimensions.empty() || t.dimensions.size() > 4 || !t.sized ||
          !t.data || !t.size_bytes)
        throw std::runtime_error("invalid GGUF tensor: " + name);
      const int type = int(t.type), k = int(t.dimensions[0]);
      const int m = t.dimensions.size() > 1 ? int(t.dimensions[1]) : 1;
      const int e = t.dimensions.size() > 2 ? int(t.dimensions[2]) : 1;
      const auto bytes = t.size_bytes;
      if (k < 1 || m < 1 || e < 1 ||
          (t.dimensions.size() > 3 && t.dimensions[3] != 1))
        throw std::runtime_error("unsupported tensor shape: " + name);
      if (type != 0 && type != 6 && type != 12 && type != 14)
        throw std::runtime_error(
            "preview supports the tested Q4_K_M tensor formats only: " + name);
      auto w = std::make_unique<Weight>(type, k, m, e,
                                        type == 6 ? bytes / 22 * 24 : bytes);
      auto upload = [&](Buffer& dest) {
        for (std::size_t offset = 0; offset < bytes; offset += (4 << 20))
          Check(hipMemcpy(static_cast<char*>(dest.data) + offset,
                          static_cast<const char*>(t.data) + offset,
                          std::min<std::size_t>(4 << 20, bytes - offset),
                          hipMemcpyHostToDevice));
      };
      if (type == 6) {
        if (bytes % 22)
          throw std::runtime_error("Q5 block alignment");
        Buffer original(bytes);
        upload(original);
        Q5ZeroToAffine(original.data, w->buffer.data, bytes / 22, stream);
        Check(hipStreamSynchronize(stream));
        w->type = 7;
      } else
        upload(w->buffer);
      loaded += w->buffer.bytes;
      weights.emplace(name, std::move(w));
    }
    resident_bytes = loaded;
    Check(hipMemset(zero_ids.data, 0, zero_ids.bytes));
    std::vector<int> heads(B * 32);
    for (int i = 0; i < B * 32; ++i)
      heads[i] = i % 32;
    Check(hipMemcpy(head_ids.data, heads.data(), head_ids.bytes,
                    hipMemcpyHostToDevice));
    for (int l = 0; l < layers; ++l)
      states.push_back(std::make_unique<LayerState>(l % 4 == 3, capacity));
    if (mtp) {
      if (layers != 32 || !weights.count("blk.32.nextn.eh_proj.weight"))
        throw std::runtime_error("MTP requires the full trunk and MTP binding");
      states.push_back(std::make_unique<LayerState>(true, capacity));
      features = std::make_unique<Buffer>(B * H * 4);
    }
    // Initial uploads and LayerState zeroing use the default stream.
    // Complete them before a nonblocking execution stream can use the state.
    Check(hipStreamSynchronize(nullptr));
    Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::cout << "native weights loaded GiB=" << double(loaded) / (1ull << 30)
              << " context_capacity=" << capacity << std::endl;
  }
  std::size_t ScratchBytes() const {
    std::size_t bytes = 0;
    for (const auto* b : {&half_input, &half_output,
                          &hidden,     &normalized,
                          &branch,     &norm_scratch,
                          &qkv,        &z,
                          &qg,         &kg,
                          &vg,         &raw,
                          &alpha,      &beta_projection,
                          &gates,      &betas,
                          &fgate,      &fup,
                          &fact,       &fdown,
                          &shared_act, &shared,
                          &router,     &ids,
                          &mixture,    &counts,
                          &zero_ids,   &head_ids,
                          &qr,         &qr_norm,
                          &q,          &qnope,
                          &qabs,       &kv,
                          &latent,     &latent_norm,
                          &query,      &mla_raw,
                          &iq,         &ik,
                          &iw,         &positions,
                          &tokens,     &logits,
                          &dense_q8,   &batch_logits,
                          &greedy_ids, &greedy_scratch,
                          &scores,     &selection})
      bytes += b->bytes;
    if (features)
      bytes += features->bytes;
    auto mapping = [](const Mapping& m) {
      return m.db.bytes + m.di.bytes + m.dout.bytes + m.dt48.bytes +
             m.dt128.bytes + m.tile_counts.bytes;
    };
    bytes += mapping(routed);
    for (const auto& [key, m] : fixed_maps)
      bytes += mapping(*m);
    return bytes;
  }
  ~NativeModel() {
    for (auto event : profile_events)
      (void)hipEventDestroy(event);
    if (stream) {
      (void)hipStreamSynchronize(stream);
      qwen4exp_mmq_release_stream(stream);
      (void)hipStreamDestroy(stream);
    }
  }
  void Reset() {
    for (auto& state : states)
      for (auto* b :
           {&state->history, &state->state, &state->keys, &state->index})
        Check(hipMemsetAsync(b->data, 0, b->bytes, stream));
    Check(hipStreamSynchronize(stream));
  }
  void SaveFinal() {
    Check(hipStreamSynchronize(stream));
    logits.Write(out / "final-logits.bin");
    for (int l = 0; l < layers; ++l) {
      const auto prefix = out / ("final-" + std::to_string(l));
      states[l]->state.Write(prefix.string() + "-state.bin");
      states[l]->history.Write(prefix.string() + "-history.bin");
      states[l]->keys.Write(prefix.string() + "-keys.bin");
      states[l]->index.Write(prefix.string() + "-index.bin");
    }
  }
  Weight& W(const std::string& name) {
    auto it = weights.find(name);
    if (it == weights.end())
      throw std::runtime_error("missing tensor " + name);
    return *it->second;
  }
  float* F(const std::string& name) {
    auto& w = W(name);
    if (w.type != 0)
      throw std::runtime_error("expected F32 " + name);
    return w.buffer.f();
  }
  void Trace(const std::string& name, const float* data, std::size_t size) {
    if (trace_step < 0)
      return;
    Check(hipStreamSynchronize(stream));
    std::vector<float> host(size);
    Check(hipMemcpy(host.data(), data, size * 4, hipMemcpyDeviceToHost));
    std::ofstream output(
        out / (std::to_string(trace_step) + "-" + name + ".bin"),
        std::ios::binary);
    output.write(reinterpret_cast<const char*>(host.data()), size * 4);
    if (!output)
      throw std::runtime_error("trace write failed");
  }
  void Norm(const std::string& prefix, const float* x, float* y, int n,
            int width, const float* residual = nullptr) {
    if (!GatedNorm(x, F(prefix + ".weight"), F(prefix + "_gate_up.weight"),
                   F(prefix + "_gate_down.weight"), y, n, width, 1e-6f, stream,
                   residual, n <= 8 && width <= H ? norm_scratch.f() : nullptr))
      throw std::runtime_error("GatedNorm rejected " + prefix);
    if (profiling)
      Mark(prefix + ".norm");
  }
  void MM(const std::string& name, const float* x, float* y, int n,
          const int* routes = nullptr, int used = 1, int bound = -1,
          const __half* packed_input = nullptr,
          __half* packed_output = nullptr) {
    auto& w = W(name);
    if (!routes)
      routes = zero_ids.i();
    if (active_n > 32) {
      if (w.type == 12 && w.experts == 1 && !packed_output && n >= 128 &&
          w.m >= 512 && w.k % 256 == 0) {
        if (!packed_input)
          ToHalf(x, half_input.h(), std::size_t(n) * w.k, stream);
        if (!qwen::DenseQ4KPrefill(w.buffer.data,
                                   packed_input ? packed_input : half_input.h(),
                                   y, n, w.m, w.k, stream))
          throw std::runtime_error("dense Q4_K projection rejected " + name);
        if (profiling)
          Mark(name + ".matmul");
        return;
      }
      Mapping* map = &routed;
      if (w.experts != 192) {
        const auto key = std::make_pair(n, w.experts);
        auto& cached = fixed_maps[key];
        if (!cached) {
          cached = std::make_unique<Mapping>(n, w.experts, 1);
          std::vector<int> host(n);
          for (int i = 0; i < n; ++i)
            host[i] = i % w.experts;
          cached->Build(host, stream);
        }
        map = cached.get();
      }
      if (!packed_input)
        ToHalf(x, half_input.h(), std::size_t(n) * w.k, stream);
      const bool half_result = w.type == 14;
      if (packed_output && !half_result)
        throw std::runtime_error(
            "packed output needs existing Q6 F16 boundary");
      const auto type = w.type == 12   ? qwen::WeightType::kQ4_K
                        : w.type == 14 ? qwen::WeightType::kQ6_K
                                       : qwen::WeightType::kQ5_1;
      const auto* in =
          w.experts == 192 && used == 1 ? map->dout.i() : map->di.i();
      const bool ok = qwen::RoutedF16Gemm(
          w.buffer.data, type, packed_input ? packed_input : half_input.h(),
          half_result ? map->dt128.i() : map->dt48.i(),
          unsigned(half_result ? map->tiles128.size() : map->tiles48.size()),
          half_result ? 128 : 48, map->db.i(), in, map->dout.i(), nullptr,
          half_result ? nullptr : y,
          half_result ? (packed_output ? packed_output : half_output.h())
                      : nullptr,
          w.m, w.k, stream);
      if (!ok)
        throw std::runtime_error("WMMA projection rejected " + name);
      if (half_result && !packed_output)
        ToFloat(half_output.h(), y, std::size_t(n) * used * w.m, stream);
      if (profiling)
        Mark(name + ".matmul");
      return;
    }
    if (w.experts == 192 && w.k == 768 && used == 1 && n <= 64) {
      ProjectStatus(
          qwen4exp_mmq_quantize_q8_1(x, dense_q8.data, n, w.k, stream));
      const int stride = int(qwen4exp_mmq_q8_1_bytes(n, w.k) / (n * 36));
      ProjectStatus(GigaDownVec(w.buffer.data, w.type, dense_q8.data, routes, y,
                                w.m, n, stride, stream));
      if (profiling)
        Mark(name + ".matmul");
      return;
    }
    if (n > 1 && n <= 8 && w.experts == 1 && (w.type == 12 || w.type == 14)) {
      ProjectStatus(
          qwen4exp_mmq_quantize_q8_1(x, dense_q8.data, n, w.k, stream));
      auto project = w.type == 12 ? qwen4exp_mmq_q4_K_dense_vec_preq
                                  : qwen4exp_mmq_q6_K_dense_vec_preq;
      ProjectStatus(
          project(w.buffer.data, dense_q8.data, y, w.m, n, w.k, stream));
      if (profiling)
        Mark(name + ".matmul");
      return;
    }
    const int max_rows = bound < 0 ? n : bound;
    struct RestoreHints {
      int rows = qwen4exp_mmq_get_routed_max_expert_rows();
      int cols = qwen4exp_mmq_get_routed_tile_cols();
      ~RestoreHints() {
        qwen4exp_mmq_set_routed_max_expert_rows(rows);
        qwen4exp_mmq_set_routed_tile_cols(cols);
      }
    } restore_hints;
    qwen4exp_mmq_set_routed_max_expert_rows(max_rows);
    qwen4exp_mmq_set_routed_tile_cols(max_rows > 128 ? 128 : 32);
    // n also includes flattened MLA heads/expert slots. Verification must
    // retain decode arithmetic even when 4 token rows expand to 128 heads.
    ProjectStatus(qwen4exp_mmq_moe_vec(w.type, w.buffer.data, x, routes, y, w.m,
                                       w.k, n, w.experts, used, stream));
    if (profiling)
      Mark(name + ".matmul");
  }
  // Prefill writes packed F16 into the supplied scratch and returns its view.
  // Decode writes F32 and returns null; the down projection chooses
  // accordingly.
  const __half* Pair(const std::string& gate, const std::string& up,
                     const float* x, float* y, int n) {
    auto& a = W(gate);
    auto& b = W(up);
    if (a.type != 12 || b.type != 12 || a.k != b.k || a.m != b.m ||
        a.experts != b.experts)
      throw std::runtime_error("paired Q4 shape mismatch");
    if (active_n <= 32) {
      const int used = a.experts == 1 ? 1 : 8;
      const int* routes = a.experts == 1 ? zero_ids.i() : ids.i();
      if (n > 1 && n <= 8 && a.experts == 1) {
        ProjectStatus(
            qwen4exp_mmq_quantize_q8_1(x, dense_q8.data, n, a.k, stream));
        ProjectStatus(qwen4exp_mmq_q4_K_dense_vec_preq(
            a.buffer.data, dense_q8.data, fgate.f(), a.m, n, a.k, stream));
        ProjectStatus(qwen4exp_mmq_q4_K_dense_vec_preq(
            b.buffer.data, dense_q8.data, fup.f(), a.m, n, a.k, stream));
      } else if (a.experts == 192 && n >= 2 && n <= 8 && a.k == 2560 &&
                 a.m == 768) {
        ProjectStatus(
            qwen4exp_mmq_quantize_q8_1(x, dense_q8.data, n, a.k, stream));
        const int stride = int(qwen4exp_mmq_q8_1_bytes(n, a.k) / (n * 36));
        GigaVerifyPair(a.buffer.data, b.buffer.data, dense_q8.data, routes,
                       fgate.f(), fup.f(), n, stride, stream);
      } else
        ProjectStatus(qwen4exp_mmq_moe_vec(
            12, a.buffer.data, x, routes, fgate.f(), a.m, a.k, n, a.experts,
            used, stream, b.buffer.data, fup.f()));
      ClippedSwiGlu(fgate.f(), fup.f(), y, n * used * a.m, stream);
      if (profiling)
        Mark(gate + ".pair");
      return nullptr;
    }
    Mapping* map = &routed;
    if (a.experts == 1) {
      auto& cached = fixed_maps[std::make_pair(n, 1)];
      if (!cached) {
        cached = std::make_unique<Mapping>(n, 1, 1);
        cached->Build(std::vector<int>(n, 0), stream);
      }
      map = cached.get();
    }
    ToHalf(x, half_input.h(), n * a.k, stream);
    if (!ClippedPairQ4F16(a.buffer.data, b.buffer.data, half_input.h(),
                          map->dt128.i(), unsigned(map->tiles128.size()),
                          map->db.i(), map->di.i(), map->dout.i(),
                          reinterpret_cast<__half*>(y), a.m, a.k, stream))
      throw std::runtime_error("paired Q4 rejected");
    if (profiling)
      Mark(gate + ".pair");
    return reinterpret_cast<const __half*>(y);
  }
  void Linear(int l, int n) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto& state = *states[l];
    const bool packed = active_n > 32 && trace_step < 0;
    const bool packed_qkv = packed && W(p + "attn_qkv.weight").type == 14;
    const __half* shared_input = nullptr;
    if (packed) {
      ToHalf(normalized.f(), half_input.h(), n * H, stream);
      shared_input = half_input.h();
    }
    MM(p + "attn_qkv.weight", normalized.f(), qkv.f(), n, nullptr, 1, -1,
       shared_input, packed_qkv ? qkv.h() : nullptr);
    MM(p + "attn_gate.weight", normalized.f(), z.f(), n, nullptr, 1, -1,
       shared_input);
    MM(p + "ssm_alpha.weight", normalized.f(), alpha.f(), n, nullptr, 1, -1,
       shared_input);
    MM(p + "ssm_beta.weight", normalized.f(), beta_projection.f(), n, nullptr,
       1, -1, shared_input);
    GdnGates(alpha.f(), beta_projection.f(), F(p + "ssm_a"),
             F(p + "ssm_dt.bias"), gates.f(), betas.f(), n, stream);
    if (packed_qkv)
      GdnPreparePacked(qkv.h(), F(p + "ssm_conv1d.weight"), state.history.f(),
                       qg.f(), kg.f(), vg.f(), n, stream);
    else
      GdnPrepare(qkv.f(), F(p + "ssm_conv1d.weight"), state.history.f(), qg.f(),
                 kg.f(), vg.f(), n, stream, checkpoint_history[l]);
    if (profiling)
      Mark(p + "gdn_prepare");
    if (!GdnRecur(qg.f(), kg.f(), vg.f(), gates.f(), betas.f(), state.state.f(),
                  raw.f(), n, stream, checkpoint_state[l]))
      throw std::runtime_error("GDN recurrence rejected");
    if (profiling)
      Mark(p + "gdn_recur");
    if (packed)
      GdnEpiloguePacked(raw.f(), z.f(), F(p + "ssm_norm.weight"), vg.h(), n,
                        1e-6f, stream);
    else
      GdnEpilogue(raw.f(), z.f(), F(p + "ssm_norm.weight"), vg.f(), n, 1e-6f,
                  stream);
    if (profiling)
      Mark(p + "gdn_epilogue");
    if (l <= 1) {
      Trace("linear_attn_qkv-" + std::to_string(l), qkv.f(), n * 8192);
      Trace("linear_attn_z-" + std::to_string(l), z.f(), n * 4096);
      Trace("linear_attn_norm-" + std::to_string(l), vg.f(), n * 4096);
    }
    MM(p + "ssm_out.weight", vg.f(), branch.f(), n, nullptr, 1, -1,
       packed ? vg.h() : nullptr);
  }
  void Mla(int l, int n, int first) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto& state = *states[l];
    MM(p + "attn_gate.weight", normalized.f(), z.f(), n);
    MM(p + "attn_q_a.weight", normalized.f(), qr.f(), n);
    Norm(p + "attn_q_a_norm", qr.f(), qr_norm.f(), n, 1536);
    Scale(qr_norm.f(), n * 1536, std::sqrt(2560.0f / 1536.0f), stream);
    MM(p + "attn_q_b.weight", qr_norm.f(), q.f(), n);
    if (l == 3)
      Trace("q-3", q.f(), n * 6144);
    CopyColumns(q.f(), qnope.f(), n * 32, 128, 192, 128, stream);
    GigaRope(q.f(), n, 32, 192, 128, first, false, stream);
    MlaCache(l, n, first);
    MM(p + "attn_k_b.weight", qnope.f(), qabs.f(), n * 32, head_ids.i(), 1, n);
    CopyColumns(qabs.f(), query.f(), n * 32, 512, 512, 576, stream);
    CopyColumns(q.f() + 128, query.f() + 512, n * 32, 64, 192, 576, stream);
    if (first + n > 2048) {
      MM(p + "indexer.attn_q_b.weight", qr_norm.f(), iq.f(), n);
      GigaRope(iq.f(), n, 64, 128, 0, first, true, stream);
      MM(p + "indexer.proj.weight", normalized.f(), iw.f(), n);
      Scale(iw.f(), n * 64, 1.0f / std::sqrt(8192.0f), stream);
    }
    if (l == 3) {
      Trace("Qcur-3", query.f(), n * 32 * 576);
      Trace("Kcur-3", kv.f(), n * 576);
      Trace("indexer_k-3", ik.f(), n * 128);
    }
    const bool packed = packed_dsa && n > 8 && first + n > 2048;
    if (packed)
      ToHalf(iq.f(), half_input.h(), n * 64 * 128, stream);
    for (int row = 0; row < n; row += DsaRows) {
      const int count = std::min(DsaRows, n - row);
      // Pass only causal keys once all rows use the long sparse path.
      const int visible_end = first + row + count;
      const int cached = fused_sparse && !observe_masks && visible_end > 4096
                             ? visible_end
                             : first + n;
      auto* mask = static_cast<std::uint8_t*>(selection.data);
      const bool direct_positions = (n <= 8 || (packed && fused_sparse)) &&
                                    cached > 4096 && !observe_masks;
      if ((profiling || packed || direct_positions) && cached > 2048) {
        Mark(p + "dsa_setup");
        const bool scored =
            packed
                ? DsaScoresF16(half_input.h() + row * 64 * 128, state.index.h(),
                               iw.f() + row * 64, scores.f(), count, cached,
                               first + row, stream)
                : DsaScores(iq.f() + row * 64 * 128, state.index.h(),
                            iw.f() + row * 64, scores.f(), count, cached,
                            first + row, stream);
        if (!scored)
          throw std::runtime_error("DSA score profile rejected");
        Mark(p + "dsa_scores");
        if (!(direct_positions
                  ? DsaScorePositions(scores.f(), positions.i(), count, cached,
                                      first + row, stream,
                                      n <= 8 ? mask : nullptr)
                  : DsaSelect(scores.f(), mask, nullptr, count, cached,
                              first + row, stream)))
          throw std::runtime_error("DSA selection profile rejected");
        Mark(p + "dsa_select");
      } else {
        if (!DsaMask(iq.f() + row * 64 * 128, state.index.h(),
                     iw.f() + row * 64, scores.f(), mask, count, cached,
                     first + row, stream))
          throw std::runtime_error("native DSA rejected");
        if (profiling)
          Mark(p + "dsa_mask");
      }
      if (!direct_positions && (n <= 8 || fused_sparse) && cached > 4096 &&
          !DsaPositions(mask, positions.i(), count, cached, stream))
        throw std::runtime_error("native DSA positions rejected");
      if (observe_masks)
        ObserveMask(mask, count, cached, first + row, l);
      // Choose precision by the original query batch, including a short tail.
      const bool ok =
          n > 8 ? MlaPrefillWmma(
                      query.f() + row * 32 * 576, state.keys.h(),
                      mla_raw.f() + row * 32 * 512, count, cached, first + row,
                      .1308608055114746f, mask, stream,
                      fused_sparse && cached > 4096 ? positions.i() : nullptr)
                : MlaAttention(query.f(), state.keys.h(), mla_raw.f(), count,
                               cached, first, .1308608055114746f, mask, stream,
                               half_input.f(), positions.i());
      if (!ok)
        throw std::runtime_error("native MLA rejected");
      Mark(p + "mla_core");
    }
    if (l == 3)
      Trace("mla_attention-3", mla_raw.f(), n * 32 * 512);
    MM(p + "attn_v_b.weight", mla_raw.f(), raw.f(), n * 32, head_ids.i(), 1, n);
    SigmoidGate(raw.f(), z.f(), raw.f(), n * 4096, stream);
    MM(p + "attn_output.weight", raw.f(), branch.f(), n);
  }
  // MTP catch-up only needs its cache-producing branch. Attention, FFN and
  // head cannot affect this single layer's keys and are omitted in that mode.
  void MlaCache(int l, int n, int first) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto& state = *states[l];
    MM(p + "attn_kv_a_mqa.weight", normalized.f(), kv.f(), n);
    if (l == 3)
      Trace("kv_cmpr_pe-3", kv.f(), n * 576);
    GigaRope(kv.f(), n, 1, 576, 512, first, false, stream);
    CopyColumns(kv.f(), latent.f(), n, 512, 576, 512, stream);
    Norm(p + "attn_kv_a_norm", latent.f(), latent_norm.f(), n, 512);
    Scale(latent_norm.f(), n * 512, std::sqrt(5.0f), stream);
    CopyColumns(latent_norm.f(), kv.f(), n, 512, 512, 576, stream);
    ToHalf(kv.f(), state.keys.h() + first * 576, n * 576, stream);
    MM(p + "indexer.attn_k.weight", normalized.f(), ik.f(), n);
    qwen::RmsNormRows(ik.f(), F(p + "indexer.k_norm.weight"), ik.f(), n, 128, 1,
                      1e-6f, stream);
    GigaRope(ik.f(), n, 1, 128, 0, first, true, stream);
    ToHalf(ik.f(), state.index.h() + first * 128, n * 128, stream);
  }
  void Ffn(int l, int n) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (l == 0 || l == 32) {
      const auto* packed = Pair(p + "ffn_gate.weight", p + "ffn_up.weight",
                                normalized.f(), shared_act.f(), n);
      MM(p + "ffn_down.weight", shared_act.f(), branch.f(), n, nullptr, 1, -1,
         packed);
      return;
    }
    RouterLogits(normalized.f(), F(p + "ffn_gate_inp.weight"), router.f(), n,
                 stream);
    if (active_n > 32)
      Check(hipMemsetAsync(counts.data, 0, counts.bytes, stream));
    SelectExperts(
        router.f(), F(p + "exp_probs_b.bias"), ids.i(), mixture.f(), n, stream,
        active_n > 32 ? static_cast<std::uint32_t*>(counts.data) : nullptr);
    if (active_n > 32)
      routed.BuildGpu(ids.i(), static_cast<std::uint32_t*>(counts.data), n,
                      stream);
    if (profiling)
      Mark(p + "routing");
    const auto* packed =
        Pair(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight",
             normalized.f(), fact.f(), n);
    const bool half_down =
        active_n > 32 && W(p + "ffn_down_exps.weight").type == 14;
    MM(p + "ffn_down_exps.weight", fact.f(), fdown.f(), n * 8, ids.i(), 1, n,
       packed, half_down ? fdown.h() : nullptr);
    const auto* shared_packed =
        Pair(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight",
             normalized.f(), shared_act.f(), n);
    MM(p + "ffn_down_shexp.weight", shared_act.f(), shared.f(), n, nullptr, 1,
       -1, shared_packed);
    if (half_down)
      CombineExperts(fdown.h(), mixture.f(), shared.f(), branch.f(), n, stream);
    else
      CombineExperts(fdown.f(), mixture.f(), shared.f(), branch.f(), n, stream);
  }
  void Layer(int l, int n, int first) {
    const std::string p = "blk." + std::to_string(l) + ".",
                      suffix = std::to_string(l);
    Norm(p + "attn_norm", hidden.f(), normalized.f(), n, H);
    Mark(p + "attn_norm");
    if (l <= 3)
      Trace("attn_norm-" + suffix, normalized.f(), n * H);
    if (l % 4 == 3 || l == 32)
      Mla(l, n, first);
    else
      Linear(l, n);
    Mark(p + (l % 4 == 3 ? "mla" : "gdn"));
    Trace("attn_out-" + suffix, branch.f(), n * H);
    Norm(p + "post_attention_norm", branch.f(), hidden.f(), n, H, hidden.f());
    if (l <= 1)
      Trace("attn_residual-" + suffix, hidden.f(), n * H);
    Norm(p + "ffn_norm", hidden.f(), normalized.f(), n, H);
    Mark(p + "mid_norms");
    if (l <= 1)
      Trace("ffn_norm-" + suffix, normalized.f(), n * H);
    Ffn(l, n);
    Mark(p + "ffn");
    if (l <= 1)
      Trace("ffn_out-" + suffix, branch.f(), n * H);
    Norm(p + "post_ffw_norm", branch.f(), hidden.f(), n, H, hidden.f());
    Mark(p + "post_norm");
    Trace("l_out-" + suffix, hidden.f(), n * H);
    Check(hipGetLastError());
  }
  void HeadLogits(const std::string& name, const float* input) {
    active_n = 1;
    MM(name, input, logits.f(), 1);
    LogitSoftcap(logits.f(), V, 30, stream);
  }
  int Head(const std::string& name, const float* input) {
    HeadLogits(name, input);
    GreedyArgmax(logits.f(), greedy_ids.i(), greedy_scratch.data, 1, V, stream);
    int selected;
    Check(hipMemcpyAsync(&selected, greedy_ids.data, sizeof(selected),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    if (selected < 0)
      throw std::runtime_error("nonfinite native logits");
    return selected;
  }
  void VerifyHead(const float* input, int n) {
    if (n < 2 || n > 8)
      throw std::runtime_error("verification head width");
    active_n = n;
    MM("output.weight", input, batch_logits.f(), n);
    LogitSoftcap(batch_logits.f(), n * V, 30, stream);
    Check(hipMemcpyAsync(logits.data, batch_logits.f() + (n - 1) * V,
                         logits.bytes, hipMemcpyDeviceToDevice, stream));
    GreedyArgmax(batch_logits.f(), greedy_ids.i(), greedy_scratch.data, n, V,
                 stream);
    predictions.resize(n);
    Check(hipMemcpyAsync(predictions.data(), greedy_ids.data, n * 4,
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    if (std::any_of(predictions.begin(), predictions.end(),
                    [](int x) { return x < 0; }))
      throw std::runtime_error("nonfinite verification logits");
  }
  int Forward(const std::vector<int>& input, int first, int step,
              bool every_head = false) {
    const int n = int(input.size());
    active_n = n;
    if (n < 1 || n > B || first < 0 || first + n > capacity)
      throw std::runtime_error("native context bounds");
    for (int id : input)
      if (id < 0 || id >= V)
        throw std::runtime_error("token outside vocabulary");
    trace_step = step;
    Mark("begin");
    Check(hipMemcpyAsync(tokens.data, input.data(), n * 4,
                         hipMemcpyHostToDevice, stream));
    EmbedQ4K(W("token_embd.weight").buffer.data, tokens.i(), hidden.f(), n, H,
             stream);
    Mark("embedding");
    Trace("model.input_embed", hidden.f(), n * H);
    for (int l = 0; l < layers; ++l) {
      if (cancelled && cancelled())
        throw std::runtime_error("request cancelled");
      Layer(l, n, first);
      if (step >= 0)
        std::cout << "step=" << step << " layer=" << l << " tokens=" << n
                  << std::endl;
    }
    if (layers < 32) {
      Check(hipStreamSynchronize(stream));
      FinishProfile(n);
      return -1;
    }
    const float* final_norm;
    if (features) {
      Norm("output_norm", hidden.f(), features->f(), n, H);
      final_norm = features->f() + (n - 1) * H;
    } else {
      Norm("output_norm", hidden.f() + (n - 1) * H, normalized.f(), 1, H);
      final_norm = normalized.f();
    }
    Trace("result_norm", final_norm, H);
    predictions.clear();
    if (every_head) {
      if (!features)
        throw std::runtime_error("verification needs all hidden rows");
      if (n > 1)
        VerifyHead(features->f(), n);
      else
        predictions.push_back(Head("output.weight", features->f()));
    } else
      predictions.push_back(Head("output.weight", final_norm));
    Mark("output_head");
    Trace("logits", logits.f(), V);
    FinishProfile(n);
    return predictions.back();
  }
};

}  // namespace gufo::models::gigachat4::native

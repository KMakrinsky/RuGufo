#pragma once
#include "engine.hpp"
namespace gufo::models::gigachat4::native {

// Native MTP state helpers. The API runner owns acceptance and cancellation.
struct TargetCheckpoint {
  struct Saved {
    int layer;
    Buffer state, history;
    Saved(int l, const LayerState& s, int width)
        : layer(l),
          state(s.state.bytes * width),
          history(s.history.bytes * width) {}
  };
  std::vector<std::unique_ptr<Saved>> saved;
  explicit TargetCheckpoint(NativeModel& m, int width) {
    for (int l = 0; l < 32; ++l)
      if (l % 4 != 3)
        saved.push_back(std::make_unique<Saved>(l, *m.states[l], width));
  }
  void Save(NativeModel& m) {
    for (auto& s : saved) {
      m.checkpoint_state[s->layer] = s->state.f();
      m.checkpoint_history[s->layer] = s->history.f();
    }
  }
  void Stop(NativeModel& m) {
    m.checkpoint_state.fill(nullptr);
    m.checkpoint_history.fill(nullptr);
  }
  void Restore(NativeModel& m, int first, int accepted) {
    for (auto& s : saved) {
      auto& d = *m.states[s->layer];
      Check(hipMemcpyAsync(d.state.data,
                           s->state.f() + (accepted - 1) * d.state.bytes / 4,
                           d.state.bytes, hipMemcpyDeviceToDevice, m.stream));
      Check(hipMemcpyAsync(
          d.history.data, s->history.f() + (accepted - 1) * d.history.bytes / 4,
          d.history.bytes, hipMemcpyDeviceToDevice, m.stream));
    }
    // Cursors are implicit in this probe. Erase stale tail rows as well, so
    // final-state comparisons cannot hide a discarded-token cache entry.
    for (int l = 3; l < 32; l += 4) {
      auto& s = *m.states[l];
      Check(hipMemsetAsync(s.keys.h() + first * 576, 0,
                           (m.capacity - first) * 576 * 2, m.stream));
      Check(hipMemsetAsync(s.index.h() + first * 128, 0,
                           (m.capacity - first) * 128 * 2, m.stream));
    }
  }
};

struct MtpHead {
  NativeModel& m;
  Buffer paired{B * H * 4}, pending{H * 4}, draft_hidden{H * 4};
  explicit MtpHead(NativeModel& model) : m(model) {
    Check(hipMemsetAsync(pending.data, 0, pending.bytes, m.stream));
  }
  void Copy(float* dst, const float* src, std::size_t n) {
    Check(hipMemcpyAsync(dst, src, n * 4, hipMemcpyDeviceToDevice, m.stream));
  }
  void ResetPending() {
    Check(hipMemsetAsync(pending.data, 0, pending.bytes, m.stream));
  }
  void Prepare(const std::vector<int>& input, const float* features) {
    const int n = int(input.size());
    if (n < 1 || n > B)
      throw std::runtime_error("MTP batch bounds");
    m.active_n = n;
    const std::string p = "blk.32.nextn.";
    Check(hipMemcpyAsync(m.tokens.data, input.data(), n * 4,
                         hipMemcpyHostToDevice, m.stream));
    EmbedQ4K(m.W(p + "embed_tokens.weight").buffer.data, m.tokens.i(),
             m.hidden.f(), n, H, m.stream);
    m.Norm(p + "enorm", m.hidden.f(), m.branch.f(), n, H);
    m.Norm(p + "hnorm", features, m.normalized.f(), n, H);
    m.Trace("mtp_enorm", m.branch.f(), n * H);
    m.Trace("mtp_hnorm", m.normalized.f(), n * H);
    CopyColumns(m.branch.f(), m.qkv.f(), n, H, H, 2 * H, m.stream);
    CopyColumns(m.normalized.f(), m.qkv.f() + H, n, H, H, 2 * H, m.stream);
    m.MM(p + "eh_proj.weight", m.qkv.f(), m.hidden.f(), n);
    m.Trace("mtp_eh_proj", m.hidden.f(), n * H);
  }
  int Draft(int token, const float* features, int pos,
            std::span<float> sampled_logits = {}) {
    if (pos < 0 || pos >= m.capacity)
      throw std::runtime_error("MTP position bounds");
    Prepare({token}, features);
    m.Layer(32, 1, pos);
    m.Norm("blk.32.nextn.shared_head_norm", m.hidden.f(), draft_hidden.f(), 1,
           H);
    m.Trace("mtp_result_norm", draft_hidden.f(), H);
    constexpr auto head = "blk.32.nextn.shared_head_head.weight";
    if (!sampled_logits.empty()) {
      if (sampled_logits.size() != V)
        throw std::invalid_argument("MTP draft vocabulary mismatch");
      m.HeadLogits(head, draft_hidden.f());
      Check(hipMemcpyAsync(sampled_logits.data(), m.logits.data, m.logits.bytes,
                           hipMemcpyDeviceToHost, m.stream));
      Check(hipStreamSynchronize(m.stream));
      return -1;
    }
    const int next = m.Head(head, draft_hidden.f());
    m.Trace("mtp_logits", m.logits.f(), V);
    return next;
  }
  // Pair token x_p with the target's output-normalized h_(p-1). Position 0
  // uses a zero h, matching the pinned reference's pending_h initialization.
  void CatchUp(const std::vector<int>& input, int first) {
    const int n = int(input.size());
    Copy(paired.f(), pending.f(), H);
    if (n > 1)
      Copy(paired.f() + H, m.features->f(), std::size_t(n - 1) * H);
    Prepare(input, paired.f());
    m.Norm("blk.32.attn_norm", m.hidden.f(), m.normalized.f(), n, H);
    m.MlaCache(32, n, first);
    Copy(pending.f(), m.features->f() + (n - 1) * H, H);
    auto& s = *m.states[32];
    Check(hipMemsetAsync(s.keys.h() + (first + n) * 576, 0,
                         (m.capacity - first - n) * 576 * 2, m.stream));
    Check(hipMemsetAsync(s.index.h() + (first + n) * 128, 0,
                         (m.capacity - first - n) * 128 * 2, m.stream));
  }
};

}  // namespace gufo::models::gigachat4::native

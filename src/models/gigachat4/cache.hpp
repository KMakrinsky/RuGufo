#pragma once
#include <gufo/ext/component_cache_resources.hpp>

#include "native/engine.hpp"
namespace gufo::models::gigachat4 {
struct Slot final : cache::Slot {
  std::size_t position = 0;
  bool valid = true;
  bool IsValid() const noexcept override { return valid; }
};
class ColdAdapter final : public cache::Adapter {
public:
  explicit ColdAdapter(native::NativeModel& model) : model_(model) {
    std::size_t bytes = model.logits.bytes;
    for (auto& s : model.states)
      bytes +=
          s->state.bytes + s->history.bytes + s->keys.bytes + s->index.bytes;
    descriptor_ = {{0}, 1, cache::ComponentKind::kPrivateState, 0, 0, bytes, 0};
  }
  cache::Capabilities GetCapabilities() const override { return {}; }
  std::span<const cache::ComponentDescriptor> Components() const override {
    return {&descriptor_, 1};
  }
  cache::Identity CompatibilityIdentity() const override {
    return {'g', 'i', 'g', 'a', '4', '-', 'c', 'o', 'l', 'd', '1'};
  }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard&) override {
    if (created_)
      throw std::invalid_argument("GigaChat4 preview supports one session");
    created_ = true;
    return std::make_unique<Slot>();
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& s) const override {
    return {{{0}, static_cast<const Slot&>(s).position}};
  }
  std::vector<cache::Rows> PlanPrefill(const cache::Slot&, cache::Rows first,
                                       cache::Rows end) const override {
    std::vector<cache::Rows> stops;
    while (first < end) {
      first = std::min(first + 2048, end);
      stops.push_back(first);
    }
    return stops;
  }
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override {
    throw std::logic_error("GigaChat4 preview has no snapshot restoration");
  }
  cache::Completion CapturePrivate(const cache::Slot&, cache::ComponentId,
                                   std::span<std::byte>,
                                   cache::Stream&) override {
    throw std::logic_error("snapshot disabled");
  }
  cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                cache::Rows, cache::Rows, std::span<std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("snapshot disabled");
  }
  cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                               cache::Rows, std::span<const std::byte>,
                               cache::Stream&) override {
    throw std::logic_error("snapshot disabled");
  }
  cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                std::span<const std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("snapshot disabled");
  }
  bool Validate(cache::Slot&,
                std::span<const cache::ComponentPosition>) override {
    return false;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    auto& s = static_cast<Slot&>(slot);
    s.valid = false;
    s.position = 0;
    try {
      model_.Reset();
      s.valid = true;
      return true;
    } catch (...) {
      return false;
    }
  }

private:
  native::NativeModel& model_;
  cache::ComponentDescriptor descriptor_;
  bool created_ = false;
};
class ColdStream final : public cache::Stream {
public:
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
}  // namespace gufo::models::gigachat4

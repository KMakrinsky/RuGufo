#include <limits>
#include <mutex>

#include "cache.hpp"
#include "native/mtp.hpp"
#include "provider.hpp"
#include "text.hpp"
namespace gufo::models::gigachat4 {
struct State final : ext::TextRunnerState {
  ColdAdapter& adapter;
  Slot& slot;
  CancellationCheck cancelled;
  std::optional<std::uint64_t> draft_rng;
  explicit State(ColdAdapter& a, Slot& s) : adapter(a), slot(s) {}
  void Invalidate() noexcept override { adapter.Invalidate(slot); }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
};
class Runner final : public ext::HipTextModelRunner {
public:
  Runner(const core::GgufReader& reader, std::uint32_t context, int drafts)
      : text_(reader), model_(reader, context, drafts > 0), drafts_(drafts) {
    model_.fused_sparse = true;
    if (drafts) {
      mtp_ = std::make_unique<native::MtpHead>(model_);
      checkpoint_ =
          std::make_unique<native::TargetCheckpoint>(model_, drafts + 1);
    }
  }
  ext::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "gigachat4-37b-a4b",
            .state_abi = "rugufo-giga4-preview1",
            .max_context = std::uint32_t(model_.capacity),
            .capabilities = {.incremental_prefill = true,
                             .final_token_advance_required = false,
                             .incremental_text_is_exact = true,
                             .multi_token_decode = drafts_ > 0,
                             .prefix_reuse = false},
            .scheduling = {2048, 1, std::size_t(drafts_ + 1)}};
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t state = 0;
    for (auto& s : model_.states)
      state +=
          s->state.bytes + s->history.bytes + s->keys.bytes + s->index.bytes;
    std::size_t scratch = model_.ScratchBytes();
    if (mtp_)
      scratch +=
          mtp_->paired.bytes + mtp_->pending.bytes + mtp_->draft_hidden.bytes;
    if (checkpoint_)
      for (const auto& s : checkpoint_->saved)
        scratch += s->state.bytes + s->history.bytes;
    // Reserve room for the shared matmul library's lazily allocated arenas.
    scratch += 512ULL << 20;
    return {.resident_weights_bytes = model_.resident_bytes,
            // This runner owns one already allocated state and scratch set.
            // Admission adds both claims; capacity must cover that same set.
            .state_capacity_bytes = state + scratch,
            .per_request_state_bytes = state,
            .temporary_scratch_bytes = scratch,
            .retained_snapshot_capacity_bytes = 0,
            .retained_snapshot_ceiling_bytes = 0,
            .requires_device_runtime_lock = true};
  }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{ext::TextExecutionPlanKind::kSerial, 1}};
  }
  std::string ToolDialectId() const override { return "gigachat4"; }
  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        native::V, [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{text_.Piece(id),
                                                       text_.IsStop(id)};
        });
  }
  std::uint32_t VocabularySize() const override { return native::V; }
  std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view s) const override {
    return text_.Encode(s, false);
  }
  std::vector<ext::TextRunnerToken> TokenizeControl(
      std::string_view s) const override {
    return text_.Encode(s, true);
  }
  std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& r) const override {
    return text_.Render(r);
  }
  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(
      const ext::ChatRequest& r) const override {
    return text_.EncodeChat(r);
  }
  ext::InitialOutputState InitialOutputState(
      const ext::ChatRequest& r) const override {
    return r.reasoning.enabled.value_or(true)
               ? ext::InitialOutputState::kThought
               : ext::InitialOutputState::kTextAfterThought;
  }
  std::string Decode(std::span<const ext::TextRunnerToken> t) const override {
    return text_.Decode(t);
  }
  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger&, std::size_t) const override {
    auto r = std::make_unique<ext::ComponentCacheResources>();
    r->adapter = std::make_unique<ColdAdapter>(model_);
    r->stream = []() { return std::make_unique<ColdStream>(); };
    r->allocate =
        [](const cache::PayloadRequest&) -> cache::ComponentCaptureBuffer {
      throw std::logic_error("GigaChat4 preview has no prefix cache");
    };
    r->can_capture = [](auto) { return false; };
    return r;
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter& a, cache::Slot& s) const override {
    return std::make_unique<State>(dynamic_cast<ColdAdapter&>(a),
                                   dynamic_cast<Slot&>(s));
  }
  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t pos) const override {
    auto& s = dynamic_cast<State&>(state);
    if (pos != 0)
      throw std::logic_error(
          "GigaChat4 preview cannot restore a nonempty prefix");
    if (!s.adapter.Invalidate(s.slot))
      throw std::runtime_error("GigaChat4 reset failed");
    s.draft_rng.reset();
    if (mtp_)
      mtp_->ResetPending();
  }
  bool HasDecodeFrontier(const ext::TextRunnerState& state) const override {
    return dynamic_cast<const State&>(state).slot.position != 0;
  }
  ext::TextPrefillStep Prefill(ext::TextRunnerState& state,
                               std::span<const ext::TextRunnerToken> prompt,
                               std::size_t offset,
                               std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    std::lock_guard lock(mutex_);
    if (offset != s.slot.position || offset >= prompt.size())
      throw std::invalid_argument("GigaChat4 prefill position mismatch");
    auto count =
        std::min({budget, prompt.size() - offset, std::size_t(native::B)});
    if (!count)
      throw std::invalid_argument("empty prefill budget");
    if (s.cancelled && s.cancelled())
      return {0, false, 0, true};
    model_.cancelled = s.cancelled;
    const std::vector<int> chunk(prompt.begin() + offset,
                                 prompt.begin() + offset + count);
    model_.Forward(chunk, int(offset), -1);
    if (mtp_)
      mtp_->CatchUp(chunk, int(offset));
    s.slot.position += count;
    return {count, s.slot.position == prompt.size()};
  }
  ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& s = dynamic_cast<State&>(state);
    std::lock_guard lock(mutex_);
    if (!s.slot.valid || s.slot.position == 0)
      throw std::logic_error("no decode frontier");
    std::vector<float> logits(native::V);
    native::Check(hipMemcpyAsync(logits.data(), model_.logits.data,
                                 model_.logits.bytes, hipMemcpyDeviceToHost,
                                 model_.stream));
    native::Check(hipStreamSynchronize(model_.stream));
    // Fixed-budget benchmarks must mask EOG, like llama.cpp ignore_eos,
    // rather than generate a stream of end markers after natural completion.
    MaskBenchmarkStops(s, logits);
    auto token = sampler.Sample(logits);
    bool stop = s.stop_at_eos() && text_.IsStop(token);
    auto logprobs =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : text_.Piece(token),
            .logprobs = std::move(logprobs)};
  }
  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    std::lock_guard lock(mutex_);
    model_.cancelled = s.cancelled;
    model_.Forward({int(token)}, int(s.slot.position), -1);
    if (mtp_)
      mtp_->CatchUp({int(token)}, int(s.slot.position));
    ++s.slot.position;
  }
  ext::TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!mtp_ || max_tokens < 2)
      return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    auto& s = dynamic_cast<State&>(state);
    const bool sampled = sampler.config().uses_random_sampling();
    const auto anchor = SelectNext(state, sampler);
    if (anchor.stop) {
      ext::TextDecodeStep step;
      step.stop = true;
      step.terminal_logprobs = anchor.logprobs;
      return step;
    }
    if ((!sampled && !sampler.CanSelectArgmax(anchor.token)) ||
        sampler.config().logprobs ||
        s.slot.position + 1 >= std::size_t(model_.capacity)) {
      Advance(state, anchor.token);
      ext::TextDecodeStep step;
      step.selections.push_back(anchor);
      return step;
    }
    std::lock_guard lock(mutex_);
    model_.cancelled = s.cancelled;
    const int first = int(s.slot.position);
    const int width = int(std::min({max_tokens - 1, std::size_t(drafts_),
                                    std::size_t(model_.capacity - first - 1)}));
    std::vector<int> candidates{int(anchor.token)};
    std::vector<sampling::SamplingDistribution> proposals;
    std::vector<float> logits;
    sampling::SamplingConfig draft_config;
    if (sampled) {
      logits.resize(native::V);
      // A bounded proposal limits CPU work. Only q is truncated here; p
      // retains the exact request sampler, including any penalties or grammar.
      draft_config.temperature = sampler.config().temperature;
      draft_config.top_k = 32;
      if (!s.draft_rng)
        s.draft_rng = sampler.rng_state() ^ 0xd1b54a32d192ed03ULL;
      proposals.reserve(width);
    }
    for (int i = 0; i < width; ++i) {
      if (s.cancelled && s.cancelled())
        throw std::runtime_error("request cancelled");
      const auto* features = i ? mtp_->draft_hidden.f() : mtp_->pending.f();
      auto next = mtp_->Draft(candidates.back(), features, first + i, logits);
      if (sampled) {
        MaskBenchmarkStops(s, logits);
        proposals.push_back(sampling::BuildDistribution(logits, draft_config));
        next = int(proposals.back().Sample(&*s.draft_rng));
      }
      candidates.push_back(next);
      if (sampled && s.stop_at_eos() && text_.IsStop(next))
        break;
    }
    checkpoint_->Save(model_);
    try {
      model_.Forward(candidates, first, -1, true);
    } catch (...) {
      checkpoint_->Stop(model_);
      throw;
    }
    checkpoint_->Stop(model_);
    auto working = sampler;
    working.Accept(anchor.token);
    int accepted = 1;
    if (sampled) {
      // Each row is p(. | prefix, previous accepted drafts). Rejection
      // commits a draw from (p - q)+ on the next step, after KV rollback.
      // Transfer the verification rows together, then sample in prefix order.
      logits.resize(proposals.size() * native::V);
      native::Check(hipMemcpyAsync(logits.data(), model_.batch_logits.data,
                                   logits.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, model_.stream));
      native::Check(hipStreamSynchronize(model_.stream));
      while (accepted < int(candidates.size())) {
        if (s.cancelled && s.cancelled())
          throw std::runtime_error("request cancelled");
        const auto token = std::uint32_t(candidates[accepted]);
        const auto& q = proposals[accepted - 1];
        const auto row = std::span(logits).subspan(
            std::size_t(accepted - 1) * native::V, native::V);
        MaskBenchmarkStops(s, row);
        const auto p = working.Distribution(row);
        if (working.Uniform() * q.probability(token) >= p.probability(token)) {
          working.DeferSample(SampleCorrection(p, q, working));
          break;
        }
        if (s.stop_at_eos() && text_.IsStop(token)) {
          working.DeferSample(token);
          break;
        }
        working.Accept(token);
        ++accepted;
      }
      sampler.CopyDrawStateFrom(working);
    } else {
      while (accepted < int(candidates.size())) {
        const auto predicted = model_.predictions[accepted - 1];
        if (candidates[accepted] != predicted || text_.IsStop(predicted) ||
            !working.CanSelectArgmax(predicted))
          break;
        working.Accept(predicted);
        ++accepted;
      }
    }
    const auto drafted = candidates.size() - 1;
    if (accepted != int(candidates.size()))
      checkpoint_->Restore(model_, first + accepted, accepted);
    candidates.resize(accepted);
    mtp_->CatchUp(candidates, first);
    // Verification logits must represent the accepted frontier, never a
    // discarded draft. CatchUp uses scratch but leaves batch_logits intact.
    native::Check(hipMemcpyAsync(
        model_.logits.data,
        model_.batch_logits.f() + (accepted - 1) * native::V,
        model_.logits.bytes, hipMemcpyDeviceToDevice, model_.stream));
    native::Check(hipStreamSynchronize(model_.stream));
    s.slot.position += accepted;
    ext::TextDecodeStep step;
    step.draft_rounds = 1;
    step.draft_tokens = drafted;
    step.draft_accepted_tokens = accepted - 1;
    for (auto token : candidates)
      step.selections.push_back(
          {.token = std::uint32_t(token), .piece = text_.Piece(token)});
    return step;
  }
  std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    return dynamic_cast<const State&>(state).slot.position;
  }

  // The benchmark calls the same Prefill/DecodeStep used by the API, but
  // retains a live prefix explicitly. It does not imply API prefix caching.
  void Benchmark(const ext::TextBenchOptions& opt) const {
    const auto* path = ext::FindOption<std::string>(opt.provider_options,
                                                    "--giga-bench-input");
    if (!path || opt.n_depths.size() != 1 || opt.n_prompts.size() != 1 ||
        opt.n_gens.size() != 1 || opt.repetitions != 1 ||
        opt.concurrency != std::vector<std::size_t>{1})
      throw std::invalid_argument(
          "Giga benchmark requires --giga-bench-input and one depth/pp/tg "
          "point, concurrency 1, repetition 1");
    const auto depth = opt.n_depths[0], pp = opt.n_prompts[0],
               tg = opt.n_gens[0];
    std::ifstream input(*path);
    std::vector<ext::TextRunnerToken> prompt;
    std::uint64_t token;
    while (input >> token) {
      if (token >= VocabularySize())
        throw std::invalid_argument("invalid input token");
      prompt.push_back(std::uint32_t(token));
    }
    if (!input.eof() || prompt.size() != depth + pp || pp == 0 || tg < 2 ||
        prompt.size() + tg >= std::size_t(model_.capacity))
      throw std::invalid_argument("benchmark token count/capacity mismatch");
    using Clock = std::chrono::steady_clock;
    auto seconds = [](auto from) {
      return std::chrono::duration<double>(Clock::now() - from).count();
    };
    ColdAdapter adapter(model_);
    Slot slot;
    State state(adapter, slot);
    state.SetStopAtEos(false);
    auto prefill_to = [&](std::size_t end) {
      const auto view = std::span(prompt).first(end);
      while (slot.position < end)
        Prefill(state, view, slot.position, 2048);
      native::Check(hipStreamSynchronize(model_.stream));
    };
    // Warm both prefill and decode before the measured cold state.
    prefill_to(std::min<std::size_t>(128, prompt.size()));
    sampling::SamplerState warm(opt.sampling);
    for (std::size_t i = 0; i < 8;) {
      auto step =
          DecodeStep(state, std::min<std::size_t>(8 - i, drafts_ + 1), warm);
      if (step.selections.empty())
        throw std::runtime_error("empty benchmark warmup");
      for (const auto& item : step.selections)
        warm.Accept(item.token);
      i += step.selections.size();
    }
    ReconcileComponentState(state, 0);
    const auto start = Clock::now();
    prefill_to(depth);
    const double prefix_s = seconds(start);
    const auto pp_start = Clock::now();
    prefill_to(prompt.size());
    const double pp_s = seconds(pp_start);
    sampling::SamplerState sampler(opt.sampling, prompt);
    const auto first = SelectNext(state, sampler);
    const double ttft_s = seconds(start);
    std::vector<ext::TextRunnerToken> output{first.token};
    std::vector<std::pair<std::size_t, double>> events{{1, 0.0}};
    sampler.Accept(first.token);
    const auto decode_start = Clock::now();
    Advance(state, first.token);
    std::size_t rounds = 0, drafted = 0, accepted = 0;
    while (output.size() < tg) {
      ext::TextDecodeStep step;
      if (tg - output.size() == 1)
        step.selections.push_back(SelectNext(state, sampler));
      else
        step = DecodeStep(state, tg - output.size(), sampler);
      if (step.stop || step.selections.empty())
        throw std::runtime_error("unexpected short benchmark output");
      for (const auto& item : step.selections) {
        output.push_back(item.token);
        sampler.Accept(item.token);
      }
      rounds += step.draft_rounds;
      drafted += step.draft_tokens;
      accepted += step.draft_accepted_tokens;
      events.emplace_back(output.size(), seconds(decode_start));
    }
    const double decode_s = seconds(decode_start);
    const double task_s = seconds(start);
    std::ofstream answer(*path + ".answer.txt", std::ios::binary);
    answer << text_.Decode(output);
    if (!answer)
      throw std::runtime_error("cannot write benchmark output");
    auto eos = std::find_if(output.begin(), output.end(),
                            [&](auto id) { return text_.IsStop(id); });
    std::cout << "GIGA_BENCH {\"depth\":" << depth << ",\"pp_tokens\":" << pp
              << ",\"generated_tokens\":" << output.size()
              << ",\"prefix_s\":" << prefix_s << ",\"pp_s\":" << pp_s
              << ",\"pp_tps\":" << pp / pp_s << ",\"decode_s\":" << decode_s
              << ",\"tg_tps\":" << (tg - 1) / decode_s
              << ",\"cold_ttft_s\":" << ttft_s << ",\"cold_task_s\":" << task_s
              << ",\"mtp_width\":" << drafts_ << ",\"draft_rounds\":" << rounds
              << ",\"draft_tokens\":" << drafted
              << ",\"draft_accepted\":" << accepted << ",\"first_eos_index\":"
              << (eos == output.end() ? -1 : std::int64_t(eos - output.begin()))
              << ",\"tokens\":[";
    for (std::size_t i = 0; i < output.size(); ++i)
      std::cout << (i ? "," : "") << output[i];
    std::cout << "],\"events\":[";
    for (std::size_t i = 0; i < events.size(); ++i)
      std::cout << (i ? "," : "") << '[' << events[i].first << ','
                << events[i].second << ']';
    std::cout << "]}\n";
  }

private:
  static void MaskBenchmarkStops(const State& state, std::span<float> logits) {
    if (!state.stop_at_eos())
      for (std::uint32_t id : {2U, 128001U})
        logits[id] = -std::numeric_limits<float>::infinity();
  }

  static std::uint32_t SampleCorrection(
      const sampling::SamplingDistribution& target,
      const sampling::SamplingDistribution& draft,
      sampling::SamplerState& sampler) {
    std::vector<sampling::Probability> residual;
    residual.reserve(target.entries().size());
    for (const auto& entry : target.entries()) {
      const double weight = entry.value - draft.probability(entry.token);
      if (weight > 0)
        residual.push_back({entry.token, weight});
    }
    // Identical distributions cannot reject. Retain the target as a safe
    // fallback if normalization rounding ever leaves no residual mass.
    if (residual.empty())
      return target.Sample(sampler.mutable_rng_state());
    return sampling::SamplingDistribution(std::move(residual))
        .Sample(sampler.mutable_rng_state());
  }

  Text text_;
  mutable native::NativeModel model_;
  mutable std::mutex mutex_;
  int drafts_;
  std::unique_ptr<native::MtpHead> mtp_;
  std::unique_ptr<native::TargetCheckpoint> checkpoint_;
};
std::shared_ptr<ext::TextModelRunner> Create(const ext::TextRunnerOptions& o,
                                             std::string* error) {
  try {
    if (o.session_count != 1)
      throw std::invalid_argument("GigaChat4 preview supports --sessions 1");
    if (o.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
        o.speculative.backend != ext::TextSpeculativeBackend::kMtp)
      throw std::invalid_argument(
          "GigaChat4 preview supports embedded MTP only");
    int drafts = o.speculative.backend == ext::TextSpeculativeBackend::kMtp
                     ? int(o.speculative.max_draft_tokens)
                     : 0;
    if (const auto* width = ext::FindOption<std::int64_t>(
            o.provider_options, "--giga-mtp-tokens")) {
      if (*width < 1 || *width > 7)
        throw std::invalid_argument("--giga-mtp-tokens must be 1..7");
      if (drafts)
        drafts = int(*width);
    }
    if (drafts < 0 || drafts > 7 ||
        (o.speculative.backend == ext::TextSpeculativeBackend::kMtp && !drafts))
      throw std::invalid_argument("MTP draft width must be 1..7");
    if (!o.speculative.draft_model_path.empty() &&
        !std::filesystem::equivalent(o.speculative.draft_model_path,
                                     o.model_path))
      throw std::invalid_argument(
          "GigaChat4 uses the MTP head embedded in its main GGUF");
    if (!o.vision_model_path.empty())
      throw std::invalid_argument("GigaChat4 preview is text-only");
    const auto context = o.max_context ? o.max_context : kMaxContext;
    if (context > kMaxContext || context < 128)
      throw std::invalid_argument("GigaChat4 preview context must be 128.." +
                                  std::to_string(kMaxContext));
    auto reader = o.reader;
    if (!reader)
      reader = core::GgufReader::OpenFile(o.model_path, error);
    if (!reader || !Probe(*reader))
      throw std::invalid_argument("requires GigaChat4-37B-A4B GGUF");
    Validate(*reader, drafts > 0);
    return std::make_shared<Runner>(*reader, context, drafts);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}
int RunBenchmark(const ext::TextBenchOptions& opt,
                 const std::shared_ptr<const core::GgufReader>& reader,
                 std::chrono::steady_clock::time_point) {
  try {
    ext::TextRunnerOptions options;
    options.model_path = opt.model_path;
    options.reader = reader;
    // Keep every research point at the same capacity, including 64K + PP2048.
    options.max_context = opt.max_context ? opt.max_context : 73728;
    options.provider_options = opt.provider_options;
    if (opt.speculative_backend == "mtp") {
      options.speculative.backend = ext::TextSpeculativeBackend::kMtp;
      options.speculative.max_draft_tokens = 3;
      options.speculative.draft_model_path = opt.mtp_model_path;
    } else if (!opt.speculative_backend.empty() &&
               opt.speculative_backend != "off") {
      throw std::invalid_argument("Giga benchmark supports off or mtp");
    }
    std::string error;
    auto runner = Create(options, &error);
    if (!runner)
      throw std::runtime_error(error);
    dynamic_cast<Runner&>(*runner).Benchmark(opt);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
}  // namespace gufo::models::gigachat4

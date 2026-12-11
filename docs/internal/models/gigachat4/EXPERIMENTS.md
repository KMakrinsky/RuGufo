# GigaChat4 retained implementation

Production code lives in `src/models/gigachat4/`, behind the text-provider
extension API. These are the contracts needed to maintain it.

- GatedNorm uses FP32 RMSNorm, the rank-16 SiLU gate, sigmoid and scale two.
- Router bias affects expert selection only. Eight unbiased sigmoid weights
  are normalized and scaled by 2.5; shared expert coefficient is one.
- Expert gate is clipped above at ten before SiLU; up is clipped to [-10,10].
- GDN uses interleaved head repetition, FP32 recurrent state, convolution
  history and query scale 1/sqrt(128). Chunked continuation must preserve both
  state and history, not merely the visible output.
- MLA uses bounded sparse attention and context-sized caches. WMMA introduces
  explicit F16 boundaries, described in [Quality](QUALITY.md).
- DSA retains lower positions on tied scores. Compact selection must preserve
  the exact chosen set across dispatch boundaries.
- MTP verifies a batch and restores rejected prefixes, including recurrent
  state, convolution history and MLA/index tails. Greedy mode compares token
  IDs. Sampled mode draws from the draft distribution and accepts with
  `min(1, p(token) / q(token))`. On rejection it draws from the normalized
  positive part of `p - q` and defers the correction until the next decode step.
  The draft samples from its 32 highest logits; the target uses the full request
  sampler, including GCML constraints and penalties. Logprobs requests use
  ordinary target decoding. A seed is repeatable within one mode; turning MTP
  on changes the draws used for a sampled continuation.
- The API currently performs a fresh prefill per request. There is one live
  state/scratch set and no prefix snapshot restoration.

CPU and GPU regressions remain with the implementation and under
`tests/models/gigachat4/`. Local profiler captures and historical candidate
copies are excluded from Git; use the standard profiling tools when changing
kernels. Component latency is not full-model PP/TG.

# GigaChat4 native kernels

This is a native HIP preview provider with a TextModelRunner adapter, an
independent tokenizer/template and embedded greedy and sampled MTP verification.
The provider is registered; qualification is summarized in QUALITY.md.
Keep model-specific arithmetic here. Production uses public extension family
exports; development captures and copied kernels are not tracked.

Read `docs/internal/models/gigachat4/{QUALITY,BENCHMARKS,EXPERIMENTS}.md`.
Use independent FP64 formulas plus bounded pinned-reference captures, including
all tensor strides. Never infer model quality from two native paths agreeing.

- GatedNorm is FP32 RMSNorm, rank-16 SiLU gate, sigmoid and scale 2; epsilon
  is checkpoint metadata (1e-6 here). Gate-down keeps the original GGUF layout.
- Router correction bias changes selection only. Mixture probabilities come
  from unbiased sigmoid, are normalized over eight experts and scaled by 2.5.
- Clip expert gate above at 10 before SiLU; clip up to [-10,10]. Shared expert
  coefficient is 1. The first dense layer is a separate arithmetic contract.
- GDN repeats heads interleaved: value head h reads key head h/2. State is
  FP32 [head,value,key]. Query scale is 1/sqrt(128); output sigmoid scale is 2.
- Check recurrence state and convolution history after chunked continuation;
  validating only the visible output is insufficient. MTP checkpoints
  must match scalar decoding at every accepted prefix, including history and
  erased MLA/index cache tails. See docs/internal/models/gigachat4/QUALITY.md.
- Sampled MTP must preserve the target distribution, including constraints,
  after each accepted prefix. Rejected proposals restore the model state and
  retain only the correction draw and the committed history.
- Quantized matmul and WMMA use different activation precision. Compare both
  against FP64 dequantized original weight bytes, not only against each other.
- MLA WMMA scales Q in F32 then rounds to F16; per-16-key unnormalized
  probabilities round to F16; online statistics and value accumulators are F32.
  Keep the failed HIP pp2048 bound distinct from the passing CPU-teacher control.
- DSA WMMA rounds queries to F16 as the pinned HIP teacher does. Keep lower
  position on a score tie. A mask-only partial selector must preserve the same
  set as the ordered top-k, including both sides of its dispatch boundary.
- Fused Q4 gate/up must materialize the F32 SwiGLU denominator, division and
  product before narrowing to F16. Missing barriers changed 736 of 12.6M
  activations and amplified over 32 layers, despite identical projection sums.
- Component replay latency is not model pp/tg. The single hot layer can fit
  active experts in MALL; full-model traffic and end-to-end checks remain required.

Do not modify the pagefile or duplicate checkpoint files for experiments.

# Russian-language models on Strix Halo

RuGufo adds model-specific providers to GUFO while keeping upstream runners
separate. Its first integrated model is GigaChat4-37B-A4B Q4_K_M.

## Extension boundary

Each provider owns GGUF validation, tokenizer and chat framing, native kernels,
recurrent state and speculative decoding. Sharing a mathematical building block
does not imply that another model's state layout or arithmetic is compatible.
Reuse the public family exports where their contracts match; keep shared-core
changes small so upstream updates remain practical.

GigaChat4 supports text, GCML tools and embedded MTP through the launcher and
API. Its current limits are one active session, no vision and no cross-request
prefix reuse. See the [model guide](../../models/gigachat4.md),
[benchmarks](../models/gigachat4/BENCHMARKS.md) and
[quality report](../models/gigachat4/QUALITY.md).

## Acceptance criteria for another model

1. Pin author weights, architecture, tokenizer, template and license.
2. Test metadata and framing independently before GPU execution.
3. Compare operators and layer outputs against independent references; include
   continuation, state/history, position boundaries and speculative rollback.
4. Exercise streaming, cancellation, tool execution through an actual client
   and the documented memory/context limits.
5. Measure PP2048, TG512 and complete task times on identical inputs against
   the recommended reference engine. Keep reasoning accounting explicit.
6. Inspect Russian text, calculations and generated artifacts. A plausible
   answer is not sufficient evidence of numerical or functional correctness.

The runtime, tests, final measurements and concise reports belong in Git.
Raw profiles, failed experiments and machine-specific working files stay in
the local archive. Model licenses remain separate from the engine's MIT license.

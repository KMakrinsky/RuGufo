# GigaChat4 tool calling

Local qualification on 11 December 2026, Windows / Strix Halo, author
Q4_K_M GGUF, 32768 context, reasoning on, greedy MTP=3. This extends the
Windows preview and its OpenAI-compatible API.

## Implementation

The Giga provider registers its own GCML dialect, tagged string/JSON argument
grammar, streaming scanner and decoded-token constraint vocabulary. Tool
descriptions use the author’s TypeScript namespace layout. Historical calls
use GCML; adjacent tool results are matched by call ID, ordered by the preceding
calls and rendered as function responses. Missing or duplicate IDs are rejected.
User strings are tokenized separately from control framing.

The shared server still handles OpenAI tool choices, schema validation and
streamed argument deltas. MTP verifies each accepted target argmax against the
active grammar; an illegal candidate falls back to target sampling. No shared
Qwen provider or GPU kernel changes are required.

## Evidence

- CPU parser checks cover raw Cyrillic paths, typed arguments, malformed JSON,
  every byte boundary of a streamed call and acceptance by the native grammar.
- Ten tool/template fixtures match the pinned author Jinja byte for byte,
  including nested/union/ref schemas and reordered parallel tool replies.
- Seven existing tokenizer/template fixtures still match the author template
  and pinned llama.cpp token IDs.
- Live automatic `read_file` returned a proper OpenAI call. The continuation
  consumed its tool result and returned the correct sum, 400, over SSE.
- Forced streamed `save_result` preserved a Cyrillic filename, `[3,5,8]` and
  Boolean `true`; finish reason was `tool_calls`. MTP drafted 81 tokens.
- DeepSeek Harness 0.2.1-rc.5 Standard mode completed a real file task in 109 s,
  nine model steps: locate/read CSV, run PowerShell, save JSON and Markdown,
  reread results and finish. All department totals and the aggregate profit
  87000 were independently checked. The model detected and repaired its initial
  Markdown row-joining error without a corrective user message. Harness showed
  about 69 generated tokens/s, including reasoning; this is one functional run,
  not a benchmark distribution.

Run the CPU checks with `gigachat4_text_test --tool-parser` and
`tools/gigachat4/check_tool_frontend.py --native ... --model ... --output ...`.
The original text regression is `tools/gigachat4/check_text_frontend.py`.
Raw request logs and the synthetic Harness workspace are retained locally,
not included in the repository or portable runtime.

## Scope

This qualifies a short ordinary agent loop, not every third-party tool schema,
long-running agent stability, web browsing or image input. There is still no
prefix reuse: each agent step prefills the submitted history. Permissions and
execution are enforced by Harness; RuGufo itself does not execute tools.

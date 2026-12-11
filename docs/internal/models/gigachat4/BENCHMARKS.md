# GigaChat4 benchmarks

Measured on 11 December 2026: Windows, Ryzen AI MAX+ 395 / Radeon 8060S,
128 GiB, Balanced mode. Same author Q4_K_M GGUF and exact input token IDs;
RuGufo HIP versus the author-recommended llama.cpp Vulkan build.
[Environment and binary hashes](benchmarks/environment.json).

## Method

- Prepared context depths: 0, 2048, 4096, 8192, 16384, 32768 and 65536 tokens.
  The X axis is linear, including zero.
- PP measures approximately 2048 **new** tokens after the prepared prefix.
  At zero it is the initial prompt. It does not measure processing the entire
  accumulated context from scratch.
- TG is 511 tokens divided by elapsed decode time after the first token of
  a 512-token output. Reasoning is included. Temperature is zero; fixed-length
  speed runs mask the two end markers. No language filters are used.
- Two Russian tasks: a table-based analytical note and Python implementation
  with tests. Separate runs without speculation and with MTP width three.
- Both engines have capacity 73728. Load and warmup are excluded. One run per
  point, 56 points in total; these are not statistical confidence intervals.
- Cold-time estimates include building the prefix. They are distinct from PP
  and from the time to finish a real task with a natural stop.

[All numeric results](benchmarks/tables.md) · [JSON](benchmarks/summary.json).
The measured binary predates GCML support; the tool-calling update changes no
GPU kernels. These are the recorded measurements, not a new speed sweep.

## Russian prose and table

![Prefill and generation versus context, without MTP.](benchmarks/prose-off.png)

![Prefill and generation versus context, MTP=3.](benchmarks/prose-mtp3.png)

## Python and Russian explanation

![Prefill and generation versus context, without MTP.](benchmarks/code-off.png)

![Prefill and generation versus context, MTP=3.](benchmarks/code-mtp3.png)

## Interpretation

RuGufo MTP preserved all 512 ordinary-generation token IDs in all 14 native
pairs. This llama.cpp MTP build changed its own ordinary-generation output,
so its speed is not an exact acceleration of the same continuation.
The llama.cpp SSE stream omitted one ID at 32K/prose while buffering UTF-8;
its engine counter still reported 512 tokens. The unknown ID is recorded as
unknown, never guessed. Speeds use the engine's counters and timings.

At 8K, natural-stop API tasks took 36.21 s / 78.80 s (RuGufo / llama.cpp)
for the note and 77.22 s / 116.21 s for Python. Correctness is assessed
separately in [Quality](QUALITY.md); speed does not establish answer quality.

## Reproduction

Run one GPU engine at a time. The maintained scripts accept explicit paths;
weights and the recommended llama.cpp build are not bundled.

```powershell
python tools/gigachat4/prepare_russian_bench.py --model MODEL.gguf `
  --tokenizer LLAMA-TOKENIZE.exe --output artifacts/giga/inputs
python tools/gigachat4/preview_research.py --engine gufo --mode off `
  --binary GUFO.exe --model MODEL.gguf --inputs artifacts/giga/inputs `
  --output artifacts/giga/results
```

Repeat with `--engine llama` and each engine's `--mode mtp3`; select the
corresponding executable. Use `summarize_preview_research.py --help` to
validate and summarize a completed sweep. Prompt generation, natural-stop
quality runs and answer checks live under `tools/gigachat4/`.

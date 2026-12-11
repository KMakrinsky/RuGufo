# GigaChat4 quality and qualification

Qualification on 11 December 2026 covers the author Q4_K_M on Windows Strix
Halo. It does not establish BF16 equivalence or general research-agent quality.

## Numerical behavior

Independent FP64 component checks cover normalization, routing, quantized
projections, recurrent GDN state, MLA and DSA selection. Stable DSA top-k ties,
all tensor strides, accepted MTP prefixes and erased cache tails are explicit
contracts. The production implementation uses compact sparse MLA: selected
positions are retained, but accumulation order and intermediate probability
rounding differ from the original HIP reference. An earlier HIP attention
parity bound failed; the independent CPU control passed. This remains a
numerical difference, not a claim of exact teacher equivalence.

The 14 final native MTP/off pairs each matched all 512 output IDs. That is
parity with the native target, not with llama.cpp or BF16. See the
[benchmark summary](benchmarks/summary.json) and [implementation notes](EXPERIMENTS.md).

## Finished answers

Two Russian tasks were run with natural stopping and a budget of 8192 tokens
at prepared depth 8K. Both engines obtained the main profit, 129000, correctly.
The native note introduced extra arithmetic errors and referred to four
departments instead of three; the llama.cpp note was more accurate.

The native Python answer failed one of its own assertions and passed 9/13
independent probes; llama.cpp passed its six presented tests and 11/13 probes.
Both accepted NaN/Infinity as amounts. Native output also missed a required
status field and an invalid amount in a superseded version. The extra probes
stress robustness beyond the six examples explicitly requested in the prompt.

No CJK characters were found in these four answers and their recorded
reasoning. This is a small observation, not a language guarantee. Neither the
two tasks nor the numerical checks establish general intelligence parity.

## API and agents

The preview passed text and SSE replies, reasoning boundaries, sampling,
cancellation and subsequent requests. The text frontend matches seven pinned
reference fixtures; GCML adds ten author-template comparisons and streaming
parser boundary checks. [Tool qualification](TOOLS.md) includes an actual
Harness read/execute/write/re-read cycle and independently verified totals.

Images, concurrent sessions and prefix-cache restoration are not qualified
features of this provider. The twelve upstream providers remain selected by
their own architectures; this work does not replace their runners or kernels.

# GigaChat4 development notes

The native GigaChat4 provider targets AMD Strix Halo. User setup and supported
modes are described in the [model guide](../../../models/gigachat4.md).

- [Benchmarks](BENCHMARKS.md): method, four final figures and all 56 measurements.
- [Quality](QUALITY.md): numerical contracts and limits of answer checks.
- [Implementation](EXPERIMENTS.md): retained kernels and state invariants.
- [Tool calling](TOOLS.md): GCML and the tested Harness agent loop.
- [Pinned references](references/manifest.json): author metadata and template provenance.

Only final summaries are versioned. Raw event streams, profiler traces, failed
experiments, copied kernels and machine-specific helper scripts are kept in a
local research archive; they are not required to build or run the provider.

#pragma once
#include <hip/hip_runtime.h>

namespace gufo::models::gigachat4 {
// FP32 GatedNorm with rank 16. gate_up is [16,width], gate_down [width,16].
// No intermediate FP16/BF16 conversion. Returns false for unsupported widths.
// Optional residual is added after F32 materialization; output may alias it.
// Small-batch scratch, when supplied, has tokens * (width + 16) distinct
// floats.
bool GatedNorm(const float* input, const float* gamma, const float* gate_up,
               const float* gate_down, float* output, int tokens, int width,
               float epsilon, hipStream_t stream,
               const float* residual = nullptr, float* scratch = nullptr);
}  // namespace gufo::models::gigachat4

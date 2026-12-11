#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gigachat4 {

// GigaChat4-37B-A4B's routed FFN geometry; tensors are row-major FP32.
inline constexpr int kHidden = 2560;
inline constexpr int kExperts = 192;
inline constexpr int kUsed = 8;
inline constexpr int kIntermediate = 768;

void RouterLogits(const float* input, const float* weight, float* logits,
                  int tokens, hipStream_t stream);
// Correction bias affects selection only. Weights use the original sigmoid,
// normalized over the selected experts and scaled by 2.5.
void SelectExperts(const float* logits, const float* correction,
                   std::int32_t* ids, float* weights, int tokens,
                   hipStream_t stream, std::uint32_t* counts = nullptr);
// Stable prefill routing. counts must describe valid ids [tokens,8]. Bounds
// pad each expert to 16 rows; tile lists use 48/128 rows. tile_counts holds
// two integers. Row-map capacity is tokens*8 + 192*15, lists at least
// tokens*8 + 192 integers. Inactive row-map entries are set to -1.
void PrefillRoutes(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* bounds, std::int32_t* rows_in,
                   std::int32_t* rows_out, std::int32_t* tiles48,
                   std::int32_t* tiles128, std::int32_t* tile_counts,
                   int tokens, hipStream_t stream);
void ClippedSwiGlu(const float* gate, const float* up, float* output,
                   int elements, hipStream_t stream);
// Shared expert has coefficient 1, with no Qwen shared-expert sigmoid gate.
void CombineExperts(const float* routed, const float* weights,
                    const float* shared, float* output, int tokens,
                    hipStream_t stream);
// Consume an already-rounded Q6 prefill result without an F32 expansion pass.
void CombineExperts(const __half* routed, const float* weights,
                    const float* shared, float* output, int tokens,
                    hipStream_t stream);
void ToHalf(const float* input, __half* output, int elements,
            hipStream_t stream);
void ToFloat(const __half* input, float* output, int elements,
             hipStream_t stream);
void AddResidual(const float* residual, const float* branch, float* output,
                 int elements, hipStream_t stream);

}  // namespace gufo::models::gigachat4

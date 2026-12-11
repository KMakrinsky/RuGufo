#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "gigachat_limits.hpp"

namespace gufo::models::gigachat4 {
// gfx1151 wave32 WMMA. Scaled Q and per-16-key unnormalized probabilities
// round to F16; dot products, online normalization and value accumulation F32.
// Optional DsaPositions list [tokens,2049] gathers ascending causal keys.
// Supplying it rounds probabilities in groups of 16 selected keys.
bool MlaPrefillWmma(const float* query, const __half* cache, float* output,
                    int tokens, int cached_tokens, int first_position,
                    float scale, const std::uint8_t* selected,
                    hipStream_t stream, const std::int32_t* list = nullptr);
// Absorbed MLA: query [tokens,32,576] F32; KV [cached_tokens,576] F16,
// with its first 512 channels serving as V. Output [tokens,32,512] F32.
// Exact causal mask. Optional selected [tokens,cached_tokens] bytes restrict
// attention to DSA-selected positions; at least one causal position must be
// set. Beyond 4096 positions, supply [tokens,32,cached_tokens] F32 scratch
// and the ascending [tokens,2049] DsaPositions list; tokens must be <=8.
bool MlaAttention(const float* query, const __half* cache, float* output,
                  int tokens, int cached_tokens, int first_position,
                  float scale, const std::uint8_t* selected, hipStream_t stream,
                  float* scratch = nullptr,
                  const std::int32_t* positions = nullptr);
}  // namespace gufo::models::gigachat4

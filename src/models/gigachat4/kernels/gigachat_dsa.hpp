#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "gigachat_limits.hpp"

namespace gufo::models::gigachat4 {
// Build the attention mask. A context of at most 2048 keys requires no ranking:
// all causal positions are selected. In that case query/keys/weights/scratch
// may be null. Otherwise scratch holds tokens*cached F32 scores.
bool DsaMask(const float* query, const __half* keys, const float* weights,
             float* scratch, std::uint8_t* selected, int tokens, int cached,
             int first_position, hipStream_t stream);
// Query [tokens,64,128] F32, rotated cached keys [cached,128] F16, weights
// [tokens,64] already scaled by 1/sqrt(64*128). Scores [tokens,cached] F32.
// Query rounds to F16 before WMMA, matching the pinned HIP indexer contract;
// dot products and weighted ReLU scores accumulate in F32.
bool DsaScores(const float* query, const __half* keys, const float* weights,
               float* scores, int tokens, int cached, int first_position,
               hipStream_t stream);
// Same scores with queries already rounded to F16 once after RoPE.
bool DsaScoresF16(const __half* query, const __half* keys, const float* weights,
                  float* scores, int tokens, int cached, int first_position,
                  hipStream_t stream);
// Exact top min(2048,visible) with lower-position tie-break and a causal mask.
// selected [tokens,cached] bytes; optional IDs [tokens,2048], unused slots -1.
// Up to kMaxContext cached positions; long contexts use exact radix selection.
bool DsaSelect(const float* scores, std::uint8_t* selected, std::int32_t* ids,
               int tokens, int cached, int first_position, hipStream_t stream);
bool DsaSelectLong(const float* scores, std::uint8_t* selected,
                   std::int32_t* ids, int tokens, int cached, int first,
                   hipStream_t stream);
// Position-ordered selected keys, [tokens,2049]: 2048 IDs and a final count.
// More than 2048 selected positions sets an overflow count; attention rejects
// it.
bool DsaPositions(const std::uint8_t* selected, std::int32_t* positions,
                  int tokens, int cached, hipStream_t stream);
bool DsaScorePositions(const float* scores, std::int32_t* positions, int tokens,
                       int cached, int first, hipStream_t stream,
                       std::uint8_t* mask = nullptr);
}  // namespace gufo::models::gigachat4

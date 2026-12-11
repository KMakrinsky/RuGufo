#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gigachat4 {
void EmbedQ4K(const void* table, const std::int32_t* tokens, float* output,
              int count, int width, hipStream_t stream);
void Scale(float* values, std::size_t count, float scale, hipStream_t stream);
void CopyColumns(const float* input, float* output, int rows, int columns,
                 int input_stride, int output_stride, hipStream_t stream);
void SigmoidGate(const float* input, const float* gate, float* output,
                 std::size_t count, hipStream_t stream);
void LogitSoftcap(float* logits, int count, float cap, hipStream_t stream);
// Exact greedy selection after softcap: first index on ties, -1 if any
// value in the row is nonfinite. scratch needs rows*ceil(width/1024)*16 bytes.
void GreedyArgmax(const float* logits, std::int32_t* indices, void* scratch,
                  int rows, int width, hipStream_t stream);
// Pinned Giga YaRN: 64 rotary channels, theta 100000, factor 32,
// original context 32768, beta_fast/slow 32/1. Last dimension is contiguous.
// Main MLA uses adjacent pairs; indexer uses split-half pairs in its first 64.
void GigaRope(float* data, int tokens, int heads, int width, int rotary_offset,
              int first_position, bool neox, hipStream_t stream);
// Lossless Q5_0 -> Q5_1 block representation: same 5-bit codes, m=-16*d.
// Source blocks have 22 bytes and target blocks 24 bytes. d must allow -16*d
// in finite F16 (verified from original bytes by the binding preparation).
void Q5ZeroToAffine(const void* input, void* output, std::size_t blocks,
                    hipStream_t stream);
}  // namespace gufo::models::gigachat4

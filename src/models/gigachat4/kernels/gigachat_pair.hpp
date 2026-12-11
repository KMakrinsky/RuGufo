#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gigachat4 {
// Each tile is expert | (tile index << 16). Bounds are padded to 16;
// -1 row mappings suppress padded stores. Applies Giga's gate/up clip at 10.
bool ClippedPairQ4F16(const void* gate, const void* up, const __half* input,
                      const std::int32_t* tiles, unsigned count,
                      const std::int32_t* bounds, const std::int32_t* rows_in,
                      const std::int32_t* rows_out, __half* output,
                      std::size_t m, std::size_t k, hipStream_t stream,
                      float* diagnostic_gate = nullptr,
                      float* diagnostic_up = nullptr);
}  // namespace gufo::models::gigachat4

// Adapted from Gufo's Qwen RoutedPairF16Kernel for Giga's clipped SwiGLU.
// Wave32, 128 token rows, paired gate/up, original Q4_K weight bytes.
#include <algorithm>
#include <cmath>

#include "gigachat_pair.hpp"
namespace gufo::models::gigachat4 {
namespace {
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;

using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// Lane i receives lane i ^ 16's value (XorLane(v, 16)) without tying the
/// result to v: every lane is active, so the instruction's old operand is
/// never read and needs no copy of v.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
  std::uint32_t old;
  asm("" : "=v"(old));
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}
__launch_bounds__(256) __global__ void GigaClippedPairKernel(
    const void* __restrict__ w_gate, const void* __restrict__ w_up,
    const __half* __restrict__ x, const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out, __half* __restrict__ out,
    std::size_t m, std::size_t k, float* diagnostic_gate,
    float* diagnostic_up) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage: one nibble group
  constexpr int kTokTiles = BN / 16;
  constexpr int kRows = 64;  // output rows (gate/up pairs) per block
  constexpr std::size_t kBlockBytes = 144;
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kPairStride = kRows + 2;
  constexpr int kEpilogueBytes = BN * kPairStride * 2;
  constexpr int kLdsBytes =
      kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_sb = static_cast<int>(k / 256);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 256) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
  const int row = r_block + (wave_id * 8) + (sub_lane % 8);
  const bool row_live = row < m_i;
  const int f_c = half_id ^ (sub_lane & 1);
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(sub_lane < 8 ? w_gate : w_up) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // A superblock's raw header, high bits and this lane's code chunks,
  // loaded with its first stage's fetch and decoded at that stage's commit.
  uint4 raw_header;
  uint4 raw_codes[4];  ///< chunk f_c of groups 0-3
  // The committed superblock: header, nibble-packed codes per group.
  uint4 header = make_uint4(0u, 0u, 0u, 0u);
  uint4 codes[4];
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);

  const auto fetch_stage = [&]<int G>(int sb) {
    if constexpr (G == 0) {
      const std::uint8_t* blk = w_row + (sb * kBlockBytes);
      const auto* chunks = reinterpret_cast<const uint4*>(blk);
      constexpr int kCodeChunk = 1;
      raw_header = chunks[0];

#pragma unroll
      for (int g = 0; g < 4; ++g)
        raw_codes[g] = chunks[kCodeChunk + (g * 2) + f_c];
    }
    const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  // The committed stage's (scale, bias) for K32 block kb of the group.
  std::uint32_t own_scale = 0;  ///< block 2G + f_c
  const auto commit_stage = [&]<int G>() {
    if constexpr (G == 0) {
      header = raw_header;
#pragma unroll
      for (int g = 0; g < 4; ++g)
        codes[g] = raw_codes[g];
    }
    const int sb32 = (2 * G) + f_c;
    // The first four scale/min bytes live in y/z; the others' low nibbles
    // share w, their high two bits reuse those y/z bytes.
    const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
    const std::uint32_t scale_byte = header.y >> shift;
    const std::uint32_t min_byte = header.z >> shift;
    std::uint32_t sc;
    std::uint32_t mn;
    if (sb32 < 4) {
      sc = scale_byte & 0x3FU;
      mn = min_byte & 0x3FU;
    } else {
      const std::uint32_t packed = header.w >> shift;
      sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
      mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
    }
    const __half2 dm = __builtin_bit_cast(__half2, header.x);
    const float scale =
        row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
    const float offset =
        row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
    own_scale =
        __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));

#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  const __half2 magic = __floats2half2_rn(-1024.0F, -1024.0F);
  const auto compute_stage = [&]<int G>() {
    const uint4 c = codes[G];
    const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
    const std::uint32_t peer_scale = SwapHalves(own_scale);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      const __half2 sb =
          __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
      const __half2 scale2 = __low2half2(sb);
      const __half2 bias2 = __high2half2(sb);
      __half2 h[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
        CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own;
      __builtin_memcpy(&own, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int G>(int sb) {
    commit_stage.template operator()<G>();
    __syncthreads();
    if constexpr (G < 3)
      fetch_stage.template operator()<G + 1>(sb);
    else if (sb + 1 < num_sb)
      fetch_stage.template operator()<0>(sb + 1);
    compute_stage.template operator()<G>();
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int sb = 0; sb < num_sb; ++sb) {
    run_stage.template operator()<0>(sb);
    run_stage.template operator()<1>(sb);
    run_stage.template operator()<2>(sb);
    run_stage.template operator()<3>(sb);
  }

  // Lane (token n, rows 2l + half) holds gate rows in acc[j][l] and the
  // matching up rows in acc[j][l + 4]. SwiGLU in registers, then all F16
  // results are staged once so stores cover the full 64-column output row.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      if (diagnostic_gate) {
        const int t = t_local + j * 16 + sub_lane,
                  r = r_block + wave_id * 8 + 2 * l + half_id;
        const int dst = t < bucket_rows ? rows_out[bucket_begin + t] : -1;
        if (dst >= 0 && r < m_i) {
          diagnostic_gate[std::size_t(dst) * m + r] = acc[j][l];
          diagnostic_up[std::size_t(dst) * m + r] = acc[j][l + 4];
        }
      }
      const float gate = fminf(acc[j][l], 10.0f);
      const float up = fminf(fmaxf(acc[j][l + 4], -10.0f), 10.0f);
      float denominator = 1.0f + expf(-gate);
      asm volatile("" : "+v"(denominator));
      float activation = gate / denominator;
      asm volatile("" : "+v"(activation));
      float value = activation * up;
      asm volatile("" : "+v"(value));
      scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l +
              half_id] = __float2half(value);
    }
  }
  __syncthreads();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 2;
    const int t = t_local + flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows && r < m_i) {
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst >= 0) {
        const auto offset = static_cast<std::size_t>(dst) * m + r;
        const int src = (flat / kRows) * kPairStride + flat % kRows;
        if (m % 2 == 0 && r + 1 < m_i) {
          *reinterpret_cast<__half2*>(out + offset) =
              *reinterpret_cast<const __half2*>(scratch + src);
        } else {
          out[offset] = scratch[src];
          if (r + 1 < m_i)
            out[offset + 1] = scratch[src + 1];
        }
      }
    }
  }
}

}  // namespace
bool ClippedPairQ4F16(const void* gate, const void* up, const __half* input,
                      const std::int32_t* tiles, unsigned count,
                      const std::int32_t* bounds, const std::int32_t* rows_in,
                      const std::int32_t* rows_out, __half* output,
                      std::size_t m, std::size_t k, hipStream_t stream,
                      float* diagnostic_gate, float* diagnostic_up) {
  if (!gate || !up || !input || !output || !count || !m || !k || k % 256)
    return false;
  GigaClippedPairKernel<<<dim3((m + 63) / 64, count), 256, 0, stream>>>(
      gate, up, input, tiles, bounds, rows_in, rows_out, output, m, k,
      diagnostic_gate, diagnostic_up);
  return true;
}
}  // namespace gufo::models::gigachat4

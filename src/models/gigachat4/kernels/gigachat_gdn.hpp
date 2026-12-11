#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gufo::models::gigachat4 {
// Causal convolution with four FP32 taps per channel; history [3,8192] is
// updated only after every input reader finishes. QKV rows are [tokens,8192].
// Results Q/K [tokens,16,128], V [tokens,32,128]; no convolution scratch.
void GdnPrepare(const float* qkv, const float* conv_weight, float* history,
                float* q, float* k, float* v, int tokens, hipStream_t stream,
                float* history_after_each = nullptr);
// Separate alpha/beta projections are [tokens,32]. a is negative exp(A_log).
void GdnGates(const float* alpha, const float* beta_projection, const float* a,
              const float* dt, float* gate_log, float* beta, int tokens,
              hipStream_t stream);
// One sequence, 16 Q/K heads, 32 value heads, width 128. Q/K are already
// L2-normalized: [tokens,16,128]; V/output [tokens,32,128]. Giga repeats each
// Q/K head twice (value head h -> key head h/2), unlike Qwen's modulo mapping.
// gate_log and beta are [tokens,32]. State is [32,value_dim,key_dim] FP32,
// updated in place; Q is scaled by 1/sqrt(128) when producing the output.
// All pointers remain live through stream completion. No cross-request state.
bool GdnRecur(const float* q, const float* k, const float* v,
              const float* gate_log, const float* beta, float* state,
              float* output, int tokens, hipStream_t stream,
              float* state_after_each = nullptr);
// Optional checkpoint outputs above contain one complete post-token history
// [tokens,3,8192] / state [tokens,32,128,128]. They must not alias
// inputs/state. Per-value-head RMSNorm, then sigmoid(z) and coefficient 2;
// norm_weight[128].
void GdnEpilogue(const float* raw, const float* z, const float* norm_weight,
                 float* output, int tokens, float epsilon, hipStream_t stream);
// Prefill interfaces at existing F16 projection boundaries. History and all
// recurrent arithmetic retain their F32 representation.
void GdnPreparePacked(const __half* qkv, const float* weight, float* history,
                      float* q, float* k, float* v, int tokens,
                      hipStream_t stream);
void GdnEpiloguePacked(const float* raw, const float* z, const float* weight,
                       __half* output, int tokens, float epsilon,
                       hipStream_t stream);
}  // namespace gufo::models::gigachat4

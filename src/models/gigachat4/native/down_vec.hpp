#pragma once
#include <hip/hip_runtime.h>

// Giga verification kernels using the public Qwen quantized-dot helpers.
// Each slot has one expert and an independent, already quantized input.
int GigaDownVec(const void* weights, int type, const void* input,
                const int* ids, float* output, int rows, int slots,
                int input_stride, hipStream_t stream);
void GigaVerifyPair(const void* gate, const void* up, const void* input,
                    const int* ids, float* gate_out, float* up_out, int tokens,
                    int input_stride, hipStream_t stream);

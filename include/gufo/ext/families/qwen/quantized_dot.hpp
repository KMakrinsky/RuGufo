#pragma once

// Experimental GPU-only helpers from the vendored quantized matmul library.
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "src/families/qwen/qwen4exp_mmq/common.hpp"
#include "src/families/qwen/qwen4exp_mmq/vecdotq.hpp"
}  // namespace qwen4exp_mmq

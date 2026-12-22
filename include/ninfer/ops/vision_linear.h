#pragma once
#include <stdexcept>
#include "core/tensor.h"
#include <cuda_runtime_api.h>

namespace ninfer::ops {
// SM70 Vision only. Contiguous BF16 [K,T] and [K,N] rounded to FP16,
// FP32 accumulation, BF16 result. Scratch holds T*K + N*K half elements.
#ifdef NINFER_VOLTA_BUILD
void vision_linear(const Tensor& x, const Weight& weight, Tensor& out,
                   Tensor& scratch, cudaStream_t stream);
#else
inline void vision_linear(const Tensor&, const Weight&, Tensor&, Tensor&, cudaStream_t) {
    throw std::runtime_error("TP4 vision projection requires SM70");
}
#endif
}

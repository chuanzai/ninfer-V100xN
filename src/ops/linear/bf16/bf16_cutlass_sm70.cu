#include "ops/linear/bf16/bf16_launch.h"

#include "core/device.h"

#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using Element = cutlass::bfloat16_t;
using Gemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor, Element,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm70>;

} // namespace

void launch_bf16_cutlass_sm70(const Tensor& x, const Weight& weight, Tensor& out,
                              WorkspaceArena*, cudaStream_t stream) {
    const int n = weight.n;
    const int k = weight.k;
    const int t = x.ne[1];
    const cutlass::gemm::GemmCoord shape(t, n, k);
    typename Gemm::Arguments args{
        shape,
        {static_cast<const Element*>(x.data), k},
        {static_cast<const Element*>(weight.qdata), k},
        {static_cast<Element*>(out.data), n},
        {static_cast<Element*>(out.data), n},
        {1.0F, 0.0F},
        1,
    };
    Gemm op;
    cutlass::Status status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("bf16_cutlass_sm70: CUTLASS can_implement failed");
    }
    status = op.initialize(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("bf16_cutlass_sm70: CUTLASS initialize failed");
    }
    status = op(stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("bf16_cutlass_sm70: CUTLASS gemm failed");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail

#include "ninfer/ops/vision_linear.h"
#include <cuda_bf16.h>

namespace ninfer::ops {
namespace {
__global__ void vision_half(const __nv_bfloat16* src, __half* dst, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}
}

void vision_linear(const Tensor& x, const Weight& weight, Tensor& out,
                   Tensor& scratch, cudaStream_t stream) {
    using Half = cutlass::half_t;
    using Result = cutlass::bfloat16_t;
    using Product = cutlass::gemm::device::Gemm<
        Half, cutlass::layout::RowMajor, Half, cutlass::layout::ColumnMajor,
        Result, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm70>;
    const int t=x.ne[1], n=weight.n, k=weight.k;
    if (weight.qtype!=QType::BF16_CTRL || weight.layout!=QuantLayout::Contiguous ||
        x.dtype!=DType::BF16 || out.dtype!=DType::BF16 || scratch.dtype!=DType::FP16 ||
        x.ne[0]!=k || out.ne[0]!=n || out.ne[1]!=t || !x.is_contiguous() ||
        !out.is_contiguous() || !scratch.is_contiguous() || t<=0 || n<=0 || k<=0 ||
        (std::int64_t(t)+n)*k>scratch.numel())
        throw std::invalid_argument("invalid SM70 vision projection");
    auto* a=static_cast<Half*>(scratch.data);
    auto* b=a+t*k;
    auto* c=static_cast<Result*>(out.data);
    auto convert=[&](const void* src, Half* dst, int size) {
        vision_half<<<(size+255)/256,256,0,stream>>>(
            static_cast<const __nv_bfloat16*>(src),reinterpret_cast<__half*>(dst),size);
        CUDA_CHECK(cudaGetLastError());
    };
    convert(x.data,a,t*k);
    convert(weight.qdata,b,n*k);
    Product op;
    typename Product::Arguments args{{t,n,k},{a,k},{b,k},{c,n},{c,n},{1.F,0.F},1};
    if (op.can_implement(args)!=cutlass::Status::kSuccess ||
        op(args,nullptr,stream)!=cutlass::Status::kSuccess)
        throw std::runtime_error("SM70 vision GEMM failed");
    CUDA_CHECK(cudaGetLastError());
}
}

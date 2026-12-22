#include <cstdlib>
#include <string_view>
#include "targets/qwen4_35b_a3b/impl/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/vision_linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/vision_attention.h"
#include "ninfer/ops/vision_pos_embed.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {

using V = VisionConfig;

struct VisionWorkspace {
    Tensor position_ids, interpolation_indices, interpolation_weights;
    Tensor residual, patches, attended, qkv, normalized, projected, up, merger_input, merger_hidden;
    DeviceSpan attention;
};

// All phases reuse one projection buffer and one normalized input. Attention
// scratch is disjoint from the live Q/K/V and result.
template<class Arena>
VisionWorkspace allocate_workspace(Arena& arena, int patches, int tokens, bool host_estimate=false) {
    VisionWorkspace result;
    result.position_ids = arena.alloc(DType::I32, {patches, 2});
    result.interpolation_indices = arena.alloc(DType::I32, {4, patches});
    result.interpolation_weights = arena.alloc(DType::FP32, {4, patches});
    result.residual = arena.alloc(DType::BF16, {V::hidden, patches});
    result.merger_input = arena.alloc(DType::BF16, {V::hidden, patches});
    {
        auto phase = arena.scope();
        result.patches = arena.alloc(DType::BF16, {V::patch_features, patches});
    }
    {
        auto phase = arena.scope();
        result.attended = arena.alloc(DType::BF16, {V::hidden, patches});
        {
            auto qkv = arena.scope();
            result.qkv = arena.alloc(DType::BF16, {V::hidden * 3, patches});
            {
                auto norm = arena.scope();
                result.normalized = arena.alloc(DType::BF16, {V::hidden, patches});
            }
            const auto attention_bytes = ops::vision_attention_workspace_capacity_bytes(
                patches, patches, 1, tokens, host_estimate);
            if (attention_bytes != 0) {
                result.attention = arena.alloc_bytes(attention_bytes);
            }
        }
        result.projected = arena.alloc(DType::BF16, {V::hidden, patches});
    }
    {
        auto phase = arena.scope();
        result.up = arena.alloc(DType::BF16, {V::intermediate, patches});
    }
    {
        auto phase = arena.scope();
        result.merger_hidden = arena.alloc(DType::BF16, {V::merged_hidden, tokens});
    }
    return result;
}

float interpolated_coordinate(int coordinate, int extent) {
    return static_cast<float>(coordinate * (V::position_side - 1)) / static_cast<float>(extent - 1);
}

VisionPositionControls build_positions(int temporal, int height, int width) {
    const int patches = temporal * height * width;
    VisionPositionControls controls;
    controls.axes.resize(static_cast<std::size_t>(patches) * 2);
    controls.corners.reserve(static_cast<std::size_t>(patches) * 4);
    controls.weights.reserve(static_cast<std::size_t>(patches) * 4);
    int row = 0;
    for (int frame = 0; frame < temporal; ++frame) {
        for (int block_y = 0; block_y < height; block_y += V::merge) {
            for (int block_x = 0; block_x < width; block_x += V::merge) {
                for (int patch_y = block_y; patch_y < block_y + V::merge; ++patch_y) {
                    for (int patch_x = block_x; patch_x < block_x + V::merge; ++patch_x) {
                        controls.axes[row] = patch_y;
                        controls.axes[patches + row] = patch_x;
                        ++row;
                        const float yf = interpolated_coordinate(patch_y, height);
                        const float xf = interpolated_coordinate(patch_x, width);
                        const int y0 = static_cast<int>(yf);
                        const int x0 = static_cast<int>(xf);
                        const int y1 = std::min(y0 + 1, V::position_side - 1);
                        const int x1 = std::min(x0 + 1, V::position_side - 1);
                        const float wy = yf - static_cast<float>(y0);
                        const float wx = xf - static_cast<float>(x0);
                        controls.corners.insert(controls.corners.end(),
                            {y0 * V::position_side + x0, y0 * V::position_side + x1,
                             y1 * V::position_side + x0, y1 * V::position_side + x1});
                        controls.weights.insert(controls.weights.end(),
                            {(1.0F - wy) * (1.0F - wx), (1.0F - wy) * wx,
                             wy * (1.0F - wx), wy * wx});
                    }
                }
            }
        }
    }
    return controls;
}

Tensor qkv_plane(const Tensor& qkv, int plane) {
    auto* data = static_cast<std::byte*>(qkv.data) + plane * V::hidden * sizeof(std::uint16_t);
    Tensor view(data, DType::BF16, {V::head_dim, V::heads, qkv.ne[1]});
    view.nb[2] = qkv.nb[1];
    return view;
}

} // namespace

VisionPositionControls vision_position_controls(std::array<int,3> grid) {
    return build_positions(grid[0],grid[1],grid[2]);
}
std::size_t vision_workspace_bytes(int max_merged_tokens,bool parallel,bool host_estimate) {
    if (max_merged_tokens <= 0 || max_merged_tokens > V::maximum_merged_tokens) {
        throw std::invalid_argument("Qwen4 Vision requires 1..32768 merged tokens");
    }
    WorkspaceLayoutBuilder layout;
    if(parallel)(void)layout.alloc(DType::BF16,{3*V::hidden,((max_merged_tokens+3)/4)*V::merge_area});
    if(parallel)(void)layout.alloc(DType::FP16,{V::intermediate,V::hidden+((max_merged_tokens+3)/4)*V::merge_area});
    (void)allocate_workspace(layout, max_merged_tokens * V::merge_area, max_merged_tokens, host_estimate);
    return layout.peak_bytes();
}

std::size_t live_vision_bytes(bool host_estimate){
    const char* enabled=std::getenv("NINFER_QWEN4_LIVE");
    if(!enabled || std::string_view(enabled)!="1")return 0;
    return vision_workspace_bytes(live_frame_limit,true,host_estimate)+
           live_frame_limit*V::output_hidden*sizeof(std::uint16_t);
}

void encode_vision(const VisionWeights& weights, std::span<const std::uint16_t> patches,
                   std::array<int,3> grid, WorkspaceArena& workspace, Tensor& output,
                   cudaStream_t stream,bool small_screen) {
    const auto [temporal, height, width] = grid;
    constexpr int max_patches = V::maximum_merged_tokens * V::merge_area;
    if (temporal <= 0 || height <= 0 || width <= 0 || height % V::merge != 0 ||
        width % V::merge != 0 || height > max_patches / width ||
        temporal > max_patches / (height * width)) {
        throw std::invalid_argument("Qwen4 Vision requires a bounded, merge-aligned patch grid");
    }
    const int count = temporal * height * width;
    const int merged = count / V::merge_area;
    if (patches.size() != static_cast<std::size_t>(count) * V::patch_features ||
        !output.data || output.dtype != DType::BF16 || !output.is_contiguous() ||
        output.ne[0] != V::output_hidden || output.ne[1] != merged ||
        output.ne[2] != 1 || output.ne[3] != 1) {
        throw std::invalid_argument("Qwen4 Vision patch or output extent differs from its grid");
    }

    const auto controls = build_positions(temporal, height, width);
    auto scope = workspace.scope();
    Tensor half;
    if(small_screen){
        if(merged>96)throw std::invalid_argument("live strip exceeds the small tower workspace");
        half=workspace.alloc(DType::FP16,{V::intermediate,V::hidden+count});
    }
    auto scratch = allocate_workspace(workspace, count, merged);
    const auto upload = [stream](const void* source, const Tensor& destination) {
        CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                                  cudaMemcpyHostToDevice, stream));
    };
    upload(controls.axes.data(), scratch.position_ids);
    upload(controls.corners.data(), scratch.interpolation_indices);
    upload(controls.weights.data(), scratch.interpolation_weights);
    upload(patches.data(), scratch.patches);

    auto project=[&](const Tensor& in,const Weight& w,Tensor& out,cudaStream_t stream){
        if(small_screen)ops::vision_linear(in,w,out,half,stream);
        else ops::linear(in,w,out,stream);
    };
    auto& x = scratch.residual;
    project(scratch.patches, weights.patch_embedding, x, stream);
    ops::add_bias(weights.patch_bias, x, stream);
    ops::vision_pos_embed_add(weights.position_embedding, scratch.interpolation_indices,
                              scratch.interpolation_weights, x, stream);
    for (const auto& block : weights.blocks) {
        auto& norm = scratch.normalized;
        auto& qkv = scratch.qkv;
        auto& projected = scratch.projected;
        ops::layer_norm(x, block.norm1_weight, block.norm1_bias, V::norm_epsilon, norm, stream);
        project(norm, block.qkv, qkv, stream);
        ops::add_bias(block.qkv_bias, qkv, stream);
        auto q = qkv_plane(qkv, 0);
        auto k = qkv_plane(qkv, 1);
        auto v = qkv_plane(qkv, 2);
        ops::rope(scratch.position_ids, V::head_dim, V::rope_theta, q, k, stream);
        auto attended = scratch.attended.view({V::head_dim, V::heads, count});
        WorkspaceArena attention(scratch.attention);
        ops::vision_attention(q, k, v, height * width, attention, attended, stream);
        project(scratch.attended, block.projection, projected, stream);
        ops::add_bias(block.projection_bias, projected, stream);
        ops::residual_add(projected, x, stream);

        ops::layer_norm(x, block.norm2_weight, block.norm2_bias,
                        V::norm_epsilon, scratch.merger_input, stream);
        project(scratch.merger_input, block.fc1, scratch.up, stream);
        ops::add_bias(block.fc1_bias, scratch.up, stream);
        ops::gelu(scratch.up, ops::GeluMode::Tanh, stream);
        project(scratch.up, block.fc2, scratch.merger_input, stream);
        ops::add_bias(block.fc2_bias, scratch.merger_input, stream);
        ops::residual_add(scratch.merger_input, x, stream);
    }

    ops::layer_norm(x, weights.merger_norm_weight, weights.merger_norm_bias,
                    V::norm_epsilon, scratch.merger_input, stream);
    auto joined = scratch.merger_input.view({V::merged_hidden, merged});
    ops::linear(joined, weights.merger_fc1, scratch.merger_hidden, stream);
    ops::add_bias(weights.merger_fc1_bias, scratch.merger_hidden, stream);
    ops::gelu(scratch.merger_hidden, ops::GeluMode::Exact, stream);
    ops::linear(scratch.merger_hidden, weights.merger_fc2, output, stream);
    ops::add_bias(weights.merger_fc2_bias, output, stream);

    // The caller may release pageable patches and per-item metadata as soon
    // as this function returns.
    CUDA_CHECK(cudaStreamSynchronize(stream));
}


// Partition complete merger groups. The only cross-rank dependency in
// each block is the full temporal segment needed by local attention queries.
void encode_vision_parallel(const VisionTeam& team,std::span<const std::uint16_t> patches,
                            std::array<int,3> grid,Tensor& output){
    const auto [t,h,w]=grid;
    const int count=t*h*w, merged=count/V::merge_area;
    if(merged<4 || patches.size()!=std::size_t(count)*V::patch_features ||
       output.ne[0]!=V::output_hidden || output.ne[1]!=merged)
        throw std::invalid_argument("invalid TP4 Vision grid");
    const auto controls=build_positions(t,h,w);
    const auto& ec=team.execution;
    std::array<VisionWorkspace,4> work;
    std::array<Tensor,4> local,full,half_scratch;
    std::array<std::optional<DeviceArena::Scope>,4> scopes;
    const auto select=[&](int r){
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        return ec.dev[r]->stream;
    };
    for(int r=0;r<4;++r){
        auto stream=select(r);
        const int rows=((r+1)*merged/4-r*merged/4)*V::merge_area;
        auto& arena=*team.arenas[r];
        scopes[r].emplace(arena.scope());
        local[r]=arena.alloc(DType::BF16,{3*V::hidden,rows});
        half_scratch[r]=arena.alloc(DType::FP16,{V::intermediate,V::hidden+rows});
        auto& a=work[r];
        a=allocate_workspace(arena,count,merged);
        full[r]=a.qkv;
        auto upload=[&](const void* src,Tensor dst){
            CUDA_CHECK(cudaMemcpyAsync(dst.data,src,dst.bytes(),cudaMemcpyHostToDevice,stream));
        };
        upload(controls.axes.data(),a.position_ids);
        // Only the initial patch projection is position-local. Keep both
        // full axes for RoPE after gathering the first layer's Q/K/V.
        const int begin=r*merged/4*V::merge_area;
        auto indices=a.interpolation_indices.slice(1,0,rows);
        auto factors=a.interpolation_weights.slice(1,0,rows);
        auto input=a.patches.slice(1,0,rows);
        auto x=a.residual.slice(1,begin,rows);
        upload(controls.corners.data()+4*begin,indices);
        upload(controls.weights.data()+4*begin,factors);
        upload(patches.data()+V::patch_features*begin,input);
        const auto& weights=*team.weights[r];
        ops::vision_linear(input,weights.patch_embedding,x,half_scratch[r],stream);
        ops::add_bias(weights.patch_bias,x,stream);
        ops::vision_pos_embed_add(weights.position_embedding,indices,factors,x,stream);
    }
    for(int layer=0;layer<V::layers;++layer){
        for(int r=0;r<4;++r){
            auto stream=select(r);
            const auto& b=team.weights[r]->blocks[layer];
            auto& a=work[r];
            const int rows=local[r].ne[1],begin=r*merged/4*V::merge_area;
            auto x=a.residual.slice(1,begin,rows);
            auto norm=a.normalized.slice(1,0,rows);
            ops::layer_norm(x,b.norm1_weight,b.norm1_bias,V::norm_epsilon,norm,stream);
            ops::vision_linear(norm,b.qkv,local[r],half_scratch[r],stream);
            ops::add_bias(b.qkv_bias,local[r],stream);
        }
        ops::allgather_rows(full,local,ec,team.events);
        for(int r=0;r<4;++r){
            auto stream=select(r);
            const auto& b=team.weights[r]->blocks[layer];
            auto& a=work[r];
            const int rows=local[r].ne[1],begin=r*merged/4*V::merge_area;
            auto x=a.residual.slice(1,begin,rows);
            auto query=qkv_plane(a.qkv,0),key=qkv_plane(a.qkv,1),value=qkv_plane(a.qkv,2);
            ops::rope(a.position_ids,V::head_dim,V::rope_theta,query,key,stream);
            auto out=a.attended.view({V::head_dim,V::heads,count});
            WorkspaceArena attention(a.attention);
            ops::vision_attention_rows(query,key,value,h*w,begin,rows,attention,out,stream);
            auto attended=a.attended.slice(1,begin,rows);
            auto projected=a.projected.slice(1,0,rows);
            ops::vision_linear(attended,b.projection,projected,half_scratch[r],stream);
            ops::add_bias(b.projection_bias,projected,stream);
            ops::residual_add(projected,x,stream);
            auto norm=a.merger_input.slice(1,0,rows);
            auto up=a.up.slice(1,0,rows);
            ops::layer_norm(x,b.norm2_weight,b.norm2_bias,V::norm_epsilon,norm,stream);
            ops::vision_linear(norm,b.fc1,up,half_scratch[r],stream);
            ops::add_bias(b.fc1_bias,up,stream);
            ops::gelu(up,ops::GeluMode::Tanh,stream);
            ops::vision_linear(up,b.fc2,norm,half_scratch[r],stream);
            ops::add_bias(b.fc2_bias,norm,stream);
            ops::residual_add(norm,x,stream);
        }
    }
    for(int r=0;r<4;++r){
        auto stream=select(r);
        const auto& weights=*team.weights[r];
        const int begin=r*merged/4,rows=local[r].ne[1],tokens=rows/V::merge_area;
        auto& a=work[r];
        auto x=a.residual.slice(1,begin*V::merge_area,rows);
        auto norm=a.merger_input.slice(1,0,rows);
        auto hidden=a.merger_hidden.slice(1,0,tokens);
        auto dst=output.slice(1,begin,tokens);
        ops::layer_norm(x,weights.merger_norm_weight,weights.merger_norm_bias,V::norm_epsilon,norm,stream);
        auto joined=norm.view({V::merged_hidden,tokens});
        ops::linear(joined,weights.merger_fc1,hidden,stream);
        ops::add_bias(weights.merger_fc1_bias,hidden,stream);
        ops::gelu(hidden,ops::GeluMode::Exact,stream);
        auto result=Tensor(local[r].data,DType::BF16,{V::output_hidden,tokens});
        ops::linear(hidden,weights.merger_fc2,result,stream);
        ops::add_bias(weights.merger_fc2_bias,result,stream);
        if(r)CUDA_CHECK(cudaMemcpyPeerAsync(dst.data,ec.dev[0]->device,result.data,ec.dev[r]->device,dst.bytes(),stream));
        else CUDA_CHECK(cudaMemcpyAsync(dst.data,result.data,dst.bytes(),cudaMemcpyDeviceToDevice,stream));
    }
    for(int r=3;r>=0;--r)CUDA_CHECK(cudaStreamSynchronize(select(r)));
}

} // namespace ninfer::targets::qwen4_35b_a3b

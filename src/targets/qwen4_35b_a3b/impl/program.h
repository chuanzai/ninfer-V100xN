#pragma once

#include "targets/qwen4_35b_a3b/impl/frontend.h"
#include "targets/qwen4_35b_a3b/impl/text_decoder.h"
#include "runtime/contract/transient_region.h"

#include <mutex>

namespace ninfer::targets::qwen4_35b_a3b {

struct RequestPlan {
    runtime::RequestPlanSummary description;
    runtime::ResolvedExecutionOptions execution;
    // Cross-lane prefix reuse: when prefix_source_lane names another lane, the
    // request restores its prefix from that lane's retained path (branch < 0)
    // or archived branch (branch >= 0). UINT32_MAX means no cross-lane source.
    std::uint32_t prefix_source_lane = 0xffffffffu;
    std::int32_t prefix_source_branch = -1;
    const runtime::RequestPlanSummary& summary()const noexcept{return description;}
};
// Lane selection refines the reusable prefix and remaining service quanta.
using RequestBasePlan=RequestPlan;

bool requests_mtp_batch(const EngineOptions& options)noexcept;
bool requests_short_verifier_overlap(const EngineOptions& options,int ranks)noexcept;

class Program {
public:
    Program(std::span<const ModelView> weights,ExecutionContext& execution,
            const EngineOptions& options,std::uint32_t capacity,std::size_t weight_bytes,
            std::shared_ptr<const HostVisionWeights> host_vision={});
    ~Program();
    Program(const Program&)=delete;
    Program& operator=(const Program&)=delete;
    static std::size_t sampling_reservation_bytes();
    LiveDecision advance_live(PreparedPrompt, const Frontend&,std::uint32_t,const std::function<bool()>&);
    double prepare_media(PreparedPrompt&,const PreparationControl&)const;
    RequestBasePlan plan_request_base(const PreparedPrompt& prompt,const runtime::ResolvedExecutionOptions& options);
    RequestPlan plan_request_for_lane(std::uint32_t lane,const PreparedPrompt&,const RequestBasePlan& base);
    bool can_admit_lane(std::uint32_t lane,const RequestPlan& plan)const noexcept;
    bool can_admit_lane_after_retained_eviction(std::uint32_t lane,const RequestPlan& plan)const noexcept{return can_admit_lane(lane,plan);}
    runtime::AdmissionResources admission_capacity()const noexcept;
    runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,PreparedPrompt&& prompt,
                                                RequestPlan&& plan,runtime::TransientRegion transient);
    runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane);
    runtime::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,std::span<const runtime::RoundBudget> budgets);
    void resolve_prefill_lane(std::uint32_t lane,bool terminal);
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,std::span<const std::uint8_t> cancelled);
    void abort_lane(std::uint32_t lane)noexcept;
    bool has_retained_lane(std::uint32_t lane)const noexcept;
    // Mirrors the qwen3_6 Program surface used by the generic ConcurrentExecutor.
    // Qwen4 keeps its prefix state in RAM (checkpoints + branches) and has no
    // disk archive, so the archive methods report "not supported" rather than
    // serializing anything; the service only logs the returned stats.
    [[nodiscard]] std::uint32_t retained_frontier_lane(std::uint32_t lane)const noexcept;
    PrefixArchiveStats save_prefix_archive(const std::string&,std::size_t,
                                           const PrefixArchiveStamp&);
    PrefixArchiveStats load_prefix_archive(const std::string&,const PrefixArchiveStamp&);
    void evict_retained_lane(std::uint32_t lane);
    GenerationTimings generation_timings_lane(std::uint32_t)const noexcept;
    const SpeculativeStats& speculative_stats_lane(std::uint32_t)const noexcept;
    DecoderMemory decoder_memory()const noexcept;
    MemorySummary memory_summary()const noexcept;
    void reset_memory_peaks()noexcept;
    std::span<const std::uint16_t> last_round_logits_bf16()const noexcept;
    void enable_logits_capture(bool enabled);
    // One host owner licenses tokens for all ranks; there is no independently
    // generated peer egress record in this family.
    void enable_peer_egress_check(bool)noexcept{}
    std::uint64_t peer_egress_check_rounds()const noexcept{return 0;}
    std::uint64_t peer_egress_check_mismatches()const noexcept{return 0;}
private:
    class Impl;
    class LiveVision;
    std::unique_ptr<LiveVision> live_;
    // CPU Vision encoding may run on concurrent request threads; the shared
    // host embedding cache is serialized without holding the GPU execution lock.
    mutable std::mutex media_mutex_;
    std::vector<std::unique_ptr<Impl>> lanes_;
    static constexpr std::uint32_t stride=8;
    std::array<TokenId,kMaximumConcurrency*stride> tokens_{};
    std::array<std::int32_t,kMaximumConcurrency> counts_{};
    std::array<std::uint32_t,kMaximumConcurrency> pending_lanes_{};
    std::size_t pending_count_=0;
    bool packed_pending_=false;
};
} // namespace ninfer::targets::qwen4_35b_a3b

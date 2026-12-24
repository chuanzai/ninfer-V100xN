#pragma once

// Read-only data aggregator for the embedded management console. Kept free of
// CUDA / Engine includes on purpose: it can be syntax-checked and unit-tested
// on a non-GPU host, and the HTTP layer feeds it a plain snapshot of engine
// counters gathered from GenerationService's existing getters.

#include "ninfer/types.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer::serve {

// Engine-side values the console needs. HttpServer fills this from
// GenerationService::runtime_stats()/model_residency() on every poll; no CUDA
// type appears in this structure so this file stays host-compilable.
struct ConsoleEngineStats {
    bool attached                    = false;
    std::string model_id;
    std::string residency_state      = "unknown";
    std::uint64_t retained_host_bytes = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint32_t running_requests   = 0;
    std::uint32_t prefilling_requests = 0;
    std::uint32_t decode_ready_requests = 0;
    std::uint32_t waiting_requests   = 0;

    struct LaneStats {
        bool occupied                  = false;
        bool prefilling                = false;
        bool decode_ready              = false;
        std::uint32_t prompt_tokens    = 0;
        std::uint32_t generated_tokens = 0;
        std::uint32_t retained_tokens  = 0;
        std::uint64_t request_id       = 0; // executor request id (not HTTP request_id)
    };
    std::vector<LaneStats> lanes;
    // Maps executor request id -> HTTP request_id from the JSONL log for in-flight requests.
    std::map<std::uint64_t, std::uint64_t> engine_to_http_requests;
};

class ConsoleApi {
public:
    explicit ConsoleApi(std::string log_path);

    // Full view model consumed by app.js renderMonitor(). Never throws: any
    // failing collector degrades to null/empty fields so the console stays up.
    [[nodiscard]] nlohmann::json overview(const ServeOptions& options,
                                          const ConsoleEngineStats& engine);

    // Last JSONL lines for the raw-log panel.
    [[nodiscard]] nlohmann::json log_tail(int lines) const;

private:
    struct HostSample {
        double at                = 0;
        double gpu_util          = 0;
        double gpu_mem_used      = 0;
        double gpu_mem_total     = 0;
        double gpu_temp          = 0;
        double gpu_power         = 0;
        double cpu_pct           = 0;
        double ram_pct           = 0;
        double disk_read_mb      = 0;
        double disk_write_mb     = 0;
        double pcie_rx_mb        = 0; // summed GPU PCIe receive, MB/s
        double pcie_tx_mb        = 0; // summed GPU PCIe transmit, MB/s
    };

    struct RequestRow {
        std::string id;
        double at                = 0;
        std::string protocol;
        int prompt_tokens        = 0;
        int reused_tokens        = 0;
        int output_tokens        = 0;
        double ttft_ms           = 0;
        double prefill_ms        = 0;
        double decode_ms         = 0;
        double total_s           = 0;
        double decode_tps        = 0;
        double prefill_tps       = 0;
        double accept_rate       = 0;
        std::string finish;
        int lane                 = 0;
        double resident_frontier = 0;
    };

    struct InFlightRow {
        double at               = 0;
        std::string protocol;
        bool stream             = false;
        int max_output_tokens   = 0;
        int media_items         = 0;
    };

    struct LaneSummary {
        double resident_frontier = 0;
        int last_prompt          = 0;
        int last_output          = 0;
        double last_at           = 0;
        bool known               = false;
        std::string reuse_path;
    };

    struct LogTotals {
        double requests      = 0;
        double errors        = 0;
        double prompt_tokens = 0;
        double reused        = 0;
        double output_tokens = 0;
        double prefill_ms    = 0;
        double decode_ms     = 0;
        double since         = 0;
    };

    void refresh_log();
    void sample_host();
    [[nodiscard]] nlohmann::json machine_json() const;
    [[nodiscard]] nlohmann::json history_json() const;

    std::string log_path_;
    mutable std::mutex mutex_;
    std::size_t log_size_       = 0;
    bool log_loaded_            = false;
    std::string server_instance_;
    std::deque<RequestRow> requests_;
    LogTotals totals_;
    std::map<std::int64_t, InFlightRow> in_flight_;
    std::array<LaneSummary, 16> lanes_{};
    double last_tp_at_           = 0;
    double last_tp_decode_       = 0;
    double last_tp_prefill_      = 0;
    double last_tp_batch_        = 0;
    double last_tp_batch_at_     = 0;
    // Monotonic RuntimeStats snapshot used to compute live aggregate tok/s
    // between overview polls without attributing per-request averages to the engine.
    double stats_sample_at_      = 0;
    std::uint64_t stats_decode_tokens_  = 0;
    std::uint64_t stats_prefill_tokens_ = 0;
    bool stats_sample_valid_     = false;
    std::array<std::uint32_t, 16> prev_lane_gen_{};
    std::array<bool, 16> prev_lane_occ_{};
    std::array<bool, 16> prev_lane_pref_{};
    std::deque<HostSample> history_;
    // Cumulative disk byte counters from the previous sample. Keeping them here
    // lets the disk rate average over the whole polling interval instead of a
    // short slice that misses bursts.
    double disk_prev_at_          = 0;
    double disk_prev_read_bytes_  = 0;
    double disk_prev_write_bytes_ = 0;
    std::vector<double> throughput_decode_;
    std::vector<double> throughput_prefill_;
    std::vector<double> throughput_batch_;
};

} // namespace ninfer::serve

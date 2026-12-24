#include "serve/console_api.h"

#include <httplib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <fstream>
#include <limits>
#include <sstream>

// Supplied by CMake at configure time. Defaults keep this file compilable
// outside the project build (syntax checks, standalone host tools).
#ifndef NINFER_BUILD_VERSION
#define NINFER_BUILD_VERSION "unknown"
#endif
#ifndef NINFER_BUILD_COMMIT
#define NINFER_BUILD_COMMIT "unknown"
#endif
#ifndef NINFER_BUILD_TIME
#define NINFER_BUILD_TIME "unknown"
#endif

namespace ninfer::serve {
namespace {

// Run a shell command and capture stdout. Console telemetry is deliberately
// shell-based: nvidia-smi/free/awk are already on the GPU host and keep this
// module independent of NVML and CUDA. Never call with user-supplied input.
std::string capture(const std::string& command) {
    std::array<char, 256> buffer{};
    std::string output;
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        return output;
    }
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    pclose(pipe);
    return output;
}

double to_double(const std::string& text) {
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used == 0) {
            return 0.0;
        }
        return std::isfinite(value) ? value : 0.0;
    } catch (...) {
        return 0.0;
    }
}

double json_number(const nlohmann::json& object, const char* key) {
    if (!object.contains(key) || !object.at(key).is_number()) {
        return 0.0;
    }
    return object.at(key).get<double>();
}

int json_int(const nlohmann::json& object, const char* key) {
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        return 0;
    }
    return object.at(key).get<int>();
}

std::string json_string(const nlohmann::json& object, const char* key) {
    if (!object.contains(key) || !object.at(key).is_string()) {
        return {};
    }
    return object.at(key).get<std::string>();
}

// PCIe throughput (KB/s per GPU) is already sampled by gpu-monitor.service on
// 127.0.0.1:80 via NVML. Read it rather than duplicate NVML here; a failure just
// leaves the two rates at zero and the console stays usable.
void read_pcie_throughput(double& rx_mb, double& tx_mb) {
    rx_mb = tx_mb = 0;
    try {
        httplib::Client client("127.0.0.1", 80);
        client.set_connection_timeout(0, 300000); // 300 ms
        client.set_read_timeout(0, 500000);        // 500 ms
        const auto response = client.Get("/api/data");
        if (!response || response->status != 200) {
            return;
        }
        const auto data = nlohmann::json::parse(response->body);
        if (!data.contains("gpus") || !data.at("gpus").is_array()) {
            return;
        }
        for (const auto& gpu : data.at("gpus")) {
            if (!gpu.is_object()) {
                continue;
            }
            const auto rx = gpu.value("pcie_rx", nlohmann::json());
            const auto tx = gpu.value("pcie_tx", nlohmann::json());
            if (rx.is_number()) {
                rx_mb += rx.get<double>() / 1024.0; // KB/s -> MB/s
            }
            if (tx.is_number()) {
                tx_mb += tx.get<double>() / 1024.0;
            }
        }
    } catch (...) {
        // monitor service down or payload changed: keep zero, do not fail overview.
    }
}

double now_seconds() {
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string shell_quote(const std::string& value) {
    std::string quoted = "'";
    for (char c : value) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted += c;
        }
    }
    quoted += "'";
    return quoted;
}

} // namespace

ConsoleApi::ConsoleApi(std::string log_path) : log_path_(std::move(log_path)) {}

void ConsoleApi::refresh_log() {
    if (log_path_.empty()) {
        return;
    }
    std::ifstream probe(log_path_, std::ios::binary | std::ios::ate);
    if (!probe.good()) {
        return;
    }
    const std::size_t size = static_cast<std::size_t>(probe.tellg());
    std::lock_guard<std::mutex> lock(mutex_);
    if (log_loaded_ && size == log_size_) {
        return;
    }
    const bool full_scan = !log_loaded_ || size < log_size_;
    const std::size_t offset = full_scan ? 0 : log_size_;
    if (full_scan) {
        requests_.clear();
        totals_ = LogTotals{};
        in_flight_.clear();
        lanes_ = {};
        throughput_decode_.clear();
        throughput_prefill_.clear();
        throughput_batch_.clear();
        last_tp_at_ = last_tp_decode_ = last_tp_prefill_ = 0;
        last_tp_batch_ = last_tp_batch_at_ = 0;
        server_instance_.clear();
    }
    probe.close();

    std::ifstream input(log_path_, std::ios::binary);
    if (!input.good()) {
        return;
    }
    input.seekg(static_cast<std::streamoff>(offset));
    std::string line;
    std::size_t committed = offset;
    while (std::getline(input, line)) {
        if (input.eof()) {
            // Trailing bytes are not newline-terminated yet (writer mid-flush). Do not
            // process or commit them; re-read from the same offset once complete.
            break;
        }
        committed += line.size() + 1; // binary mode: one '\n' byte per complete line
        if (line.empty()) {
            continue;
        }
        nlohmann::json event;
        try {
            event = nlohmann::json::parse(line);
        } catch (...) {
            continue;
        }
        const std::string inst = json_string(event, "server_instance_id");
        if (!server_instance_.empty() && !inst.empty() && inst != server_instance_) {
            // A new server process starts request_id numbering fresh; none of the old
            // process's in-flight requests can still be running.
            in_flight_.clear();
        }
        if (!inst.empty()) { server_instance_ = inst; }
        const std::string kind = json_string(event, "event");
        const auto req = event.value("request", nlohmann::json::object());
        const double at_s = json_number(event, "timestamp_unix_ms") / 1000.0;
        std::int64_t req_id = -1;
        if (req.contains("request_id") && req.at("request_id").is_number_integer()) {
            req_id = req.at("request_id").get<std::int64_t>();
        }

        if (kind == "throughput") {
            const auto rates = event.value("throughput_tokens_per_second", nlohmann::json::object());
            const double decode_rate = json_number(rates, "decode");
            const double prefill_rate = json_number(rates, "prefill");
            throughput_decode_.push_back(decode_rate);
            throughput_prefill_.push_back(prefill_rate);
            last_tp_at_      = at_s;
            last_tp_decode_  = decode_rate;
            last_tp_prefill_ = prefill_rate;
            double batch = 0;
            const auto decode_batch = event.value("decode_batch", nlohmann::json::object());
            if (decode_batch.contains("average_size") && decode_batch.at("average_size").is_number()) {
                batch = decode_batch.at("average_size").get<double>();
            }
            throughput_batch_.push_back(batch);
            if (batch > 0) {
                last_tp_batch_    = batch;
                last_tp_batch_at_ = at_s;
            }
            if (throughput_decode_.size() > 120) {
                throughput_decode_.erase(throughput_decode_.begin());
                throughput_prefill_.erase(throughput_prefill_.begin());
                throughput_batch_.erase(throughput_batch_.begin());
            }
            continue;
        }
        if (kind == "request_start") {
            if (req_id >= 0) {
                InFlightRow inf;
                inf.at                = at_s;
                inf.protocol          = json_string(req, "protocol");
                inf.stream            = req.value("stream", false);
                inf.max_output_tokens = json_int(req, "requested_output_tokens");
                inf.media_items       = json_int(req, "media_item_count");
                in_flight_[req_id]    = std::move(inf);
                while (in_flight_.size() > 64) {
                    in_flight_.erase(in_flight_.begin());
                }
            }
            continue;
        }
        if (kind == "request_error" || kind == "request_rejected") {
            if (req_id >= 0) { in_flight_.erase(req_id); }
            totals_.errors += 1;
            continue;
        }
        if (kind != "request_done") {
            continue;
        }

        if (req_id >= 0) { in_flight_.erase(req_id); }
        const auto res = event.value("result", nlohmann::json::object());
        const auto timings = event.value("timings_seconds", nlohmann::json::object());
        const auto spec = event.value("speculative", nlohmann::json::object());

        RequestRow row;
        row.id       = req_id >= 0 ? std::to_string(req_id) : std::to_string(json_int(event, "request_id"));
        row.at       = at_s;
        row.lane     = json_int(res, "admission_lane");
        row.resident_frontier = json_number(res, "resident_frontier_tokens");
        if (row.lane >= 1 && row.lane <= static_cast<int>(lanes_.size())) {
            auto& ls = lanes_[row.lane - 1];
            ls.resident_frontier = row.resident_frontier;
            ls.last_prompt       = json_int(res, "prompt_tokens");
            ls.last_output       = json_int(res, "completion_tokens");
            ls.last_at           = row.at;
            ls.known             = true;
            ls.reuse_path        = json_string(res, "prefix_reuse_path");
        }
        row.protocol = json_string(req, "protocol");
        row.prompt_tokens  = json_int(res, "prompt_tokens");
        row.reused_tokens  = json_int(res, "prefix_cache_hit_tokens");
        row.output_tokens  = json_int(res, "completion_tokens");
        row.ttft_ms        = json_number(timings, "ttft") * 1000.0;
        row.prefill_ms     = json_number(timings, "prefill") * 1000.0;
        row.decode_ms      = json_number(timings, "decode") * 1000.0;
        row.total_s        = json_number(timings, "total");
        row.decode_tps     = row.decode_ms > 0 ? row.output_tokens * 1000.0 / row.decode_ms : 0.0;
        const int fresh    = std::max(0, row.prompt_tokens - row.reused_tokens);
        row.prefill_tps    = row.prefill_ms > 0 ? fresh * 1000.0 / row.prefill_ms : 0.0;
        row.accept_rate    = json_int(spec, "drafted_tokens") > 0
                                 ? static_cast<double>(json_int(spec, "accepted_tokens")) /
                                       static_cast<double>(json_int(spec, "drafted_tokens"))
                                 : 0.0;
        row.finish         = json_string(res, "finish_reason");

        if (totals_.requests == 0 && totals_.since == 0) {
            totals_.since = row.at;
        }
        totals_.requests += 1;
        totals_.prompt_tokens += row.prompt_tokens;
        totals_.reused += row.reused_tokens;
        totals_.output_tokens += row.output_tokens;
        totals_.prefill_ms += row.prefill_ms;
        totals_.decode_ms += row.decode_ms;
        requests_.push_back(std::move(row));
        if (requests_.size() > 500) {
            requests_.pop_front();
        }
    }
    log_size_  = committed;
    log_loaded_ = true;
}

void ConsoleApi::sample_host() {
    // Throttle: capture() spawns several shells (with a 200 ms sleep for CPU
    // deltas). Polling the console every 3 s must not fork that storm per call.
    // Called without the lock held.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!history_.empty() && now_seconds() - history_.back().at < 2.0) {
            return;
        }
    }

    HostSample sample;
    sample.at = now_seconds();

    // nvidia-smi: index,name,mem.used,mem.total,util,temp,power.draw,power.limit
    const std::string smi = capture(
        "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,"
        "power.draw,power.limit --format=csv,noheader,nounits 2>/dev/null");
    double used = 0, total = 0, power = 0;
    std::istringstream gpu_lines(smi);
    std::string gpu_line;
    while (std::getline(gpu_lines, gpu_line)) {
        std::vector<std::string> parts;
        std::istringstream split(gpu_line);
        std::string part;
        while (std::getline(split, part, ',')) {
            parts.push_back(part);
        }
        if (parts.size() < 6) {
            continue;
        }
        const double card_used  = to_double(parts[1]);
        const double card_total = to_double(parts[2]);
        used += card_used;
        total += card_total;
        power += to_double(parts[5]);
        sample.gpu_util = std::max(sample.gpu_util, to_double(parts[3]));
        sample.gpu_temp = std::max(sample.gpu_temp, to_double(parts[4]));
    }
    sample.gpu_mem_used  = used;
    sample.gpu_mem_total = total;
    sample.gpu_power     = power;

    // free -b: Mem: total used free ...
    const std::string memory = capture("free -b 2>/dev/null | awk '/^Mem:/{print $2, $3}'");
    std::istringstream mem_stream(memory);
    double mem_total = 0, mem_used = 0;
    mem_stream >> mem_total >> mem_used;
    sample.ram_pct = mem_total > 0 ? mem_used * 100.0 / mem_total : 0;

    // CPU needs a sub-second window, so /proc/stat is read twice around a short
    // sleep. /proc is Linux-only: on other hosts this stays at zero rather than
    // failing the whole overview.
    const std::string cpu_before = capture("awk '/^cpu /{t=0;for(i=2;i<=NF;i++)t+=$i;print t,$5+$6}' /proc/stat 2>/dev/null");
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const std::string cpu_after = capture("awk '/^cpu /{t=0;for(i=2;i<=NF;i++)t+=$i;print t,$5+$6}' /proc/stat 2>/dev/null");

    std::istringstream c0(cpu_before), c1(cpu_after);
    double t0 = 0, i0 = 0, t1 = 0, i1 = 0;
    c0 >> t0 >> i0;
    c1 >> t1 >> i1;
    if (t1 > t0) {
        sample.cpu_pct = 100.0 * (1.0 - (i1 - i0) / (t1 - t0));
    }

    // Disk counters are cumulative, so one read per sample diffed against the
    // previous sample covers the whole polling interval. A 200 ms slice used to
    // sit inside a 3 s poll and missed every burst, which rendered as a constant
    // 0 MB/s. /sys/block lists whole disks only (no partitions) and loop/dm/md
    // stacking layers are skipped, so the same I/O is not counted twice.
    const double disk_at = now_seconds();
    const std::string disk_stat = capture(
        "awk 'FILENAME ~ /\\/(loop|ram|zram|dm-|md)/{next}{r+=$3;w+=$7}"
        "END{printf \"%.0f %.0f\\n\", r*512, w*512}' /sys/block/*/stat 2>/dev/null");
    double r1 = 0, w1 = 0;
    {
        std::istringstream disk_stream(disk_stat);
        disk_stream >> r1 >> w1;
    }
    read_pcie_throughput(sample.pcie_rx_mb, sample.pcie_tx_mb);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        // A concurrent poll may have finished while this one was collecting;
        // drop this sample instead of pushing a duplicate with a near-zero
        // interval, which would show up as a rate spike.
        if (!history_.empty() && disk_at - history_.back().at < 2.0) {
            return;
        }
        const double elapsed = disk_at - disk_prev_at_;
        if (disk_prev_at_ > 0 && elapsed > 0.1 &&
            r1 >= disk_prev_read_bytes_ && w1 >= disk_prev_write_bytes_) {
            sample.disk_read_mb  = (r1 - disk_prev_read_bytes_) / 1048576.0 / elapsed;
            sample.disk_write_mb = (w1 - disk_prev_write_bytes_) / 1048576.0 / elapsed;
        }
        disk_prev_at_          = disk_at;
        disk_prev_read_bytes_  = r1;
        disk_prev_write_bytes_ = w1;
        history_.push_back(sample);
        if (history_.size() > 90) {
            history_.pop_front();
        }
    }
}

// Callers hold mutex_. These helpers must not lock it again: std::mutex is
// non-recursive, and overview() already owns the lock while assembling fields.
nlohmann::json ConsoleApi::machine_json() const {
    const HostSample latest = history_.empty() ? HostSample{} : history_.back();
    const std::string host = capture("hostname 2>/dev/null");
    const std::string threads = capture("nproc 2>/dev/null");
    // CPU model is static for the lifetime of the process; read /proc once.
    static const std::string cpu_model = capture(
        "awk -F: '/^model name/{sub(/^[[:space:]]+/, \"\", $2); "
        "sub(/[[:space:]]+$/, \"\", $2); printf \"%s\", $2; exit}' "
        "/proc/cpuinfo 2>/dev/null");
    // Physical cores = unique (physical id, core id) pairs; HT siblings collapse.
    static const std::string cpu_cores = capture(
        "awk -F: '/^physical id/{p=$2} /^core id/{k=(p+0) \":\" ($2+0); "
        "if(!seen[k]++) n++} END{printf \"%d\", n+0}' /proc/cpuinfo 2>/dev/null");
    const bool cores_ok = !cpu_cores.empty() && to_double(cpu_cores) > 0;
    const std::string gpus = capture(
        "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,"
        "temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max --format=csv,noheader,nounits 2>/dev/null");

    nlohmann::json gpu_array = nlohmann::json::array();
    std::istringstream lines(gpus);
    std::string line;
    while (std::getline(lines, line)) {
        std::vector<std::string> parts;
        std::istringstream split(line);
        std::string part;
        while (std::getline(split, part, ',')) {
            parts.push_back(part);
        }
        if (parts.size() < 11) {
            continue;
        }
        gpu_array.push_back({
            {"index", to_double(parts[0])},
            {"name", parts.size() > 1 ? parts[1] : ""},
            {"vram_used_mib", to_double(parts[1 + 1])},
            {"vram_total_mib", to_double(parts[2 + 1])},
            {"util_pct", to_double(parts[3 + 1])},
            {"temp_c", to_double(parts[4 + 1])},
            {"power_w", to_double(parts[5 + 1])},
            {"power_limit_w", to_double(parts[6 + 1])},
            {"pcie_gen", static_cast<int>(to_double(parts[7 + 1]))},
            {"pcie_gen_max", static_cast<int>(to_double(parts[8 + 1]))},
            {"pcie_width", static_cast<int>(to_double(parts[9 + 1]))},
            {"pcie_width_max", static_cast<int>(to_double(parts[10 + 1]))},
        });
    }

    double pcie_gen = 0, pcie_gen_max = 0, pcie_width = 0, pcie_width_max = 0;
    if (!gpu_array.empty()) {
        const auto& first = gpu_array.front();
        pcie_gen       = json_number(first, "pcie_gen");
        pcie_gen_max   = json_number(first, "pcie_gen_max");
        pcie_width     = json_number(first, "pcie_width");
        pcie_width_max = json_number(first, "pcie_width_max");
    }

    std::string mem_line = capture("free -b 2>/dev/null | awk '/^Mem:/{print $2, $3}'");
    std::istringstream mem_stream(mem_line);
    double mem_total = 0, mem_used = 0;
    mem_stream >> mem_total >> mem_used;

    return {
        {"host", host.empty() ? "local" : host},
        {"gpus", gpu_array},
        {"ram", {{"total_bytes", mem_total}, {"used_bytes", mem_used}}},
        {"gpu_util", latest.gpu_util},
        {"gpu_mem_used", latest.gpu_mem_used},
        {"gpu_mem_total", latest.gpu_mem_total},
        {"gpu_temp", latest.gpu_temp},
        {"gpu_power", latest.gpu_power},
        {"gpu_power_limit", gpu_array.empty() ? 0 : json_number(gpu_array.front(), "power_limit_w")},
        {"gpu_pcie_gen", pcie_gen},
        {"gpu_pcie_gen_max", pcie_gen_max},
        {"gpu_pcie_width", pcie_width},
        {"gpu_pcie_width_max", pcie_width_max},
        {"gpu_pcie_rx_mb", latest.pcie_rx_mb},
        {"gpu_pcie_tx_mb", latest.pcie_tx_mb},
        {"gpu_pcie_bottleneck", gpu_array.empty() ? nlohmann::json() : gpu_array.front()},
        {"pcie", gpu_array.empty() ? nlohmann::json() : gpu_array.front()},
        {"cores", cores_ok ? nlohmann::json(static_cast<int>(to_double(cpu_cores))) : nlohmann::json(nullptr)},
        {"threads", threads.empty() ? nullptr : nlohmann::json(threads)},
        {"cpu_model", cpu_model.empty() ? nlohmann::json(nullptr) : nlohmann::json(cpu_model)},
    };
}

nlohmann::json ConsoleApi::history_json() const {
    nlohmann::json result;
    auto push = [&](const char* key, auto extractor) {
        nlohmann::json values = nlohmann::json::array();
        for (const auto& sample : history_) {
            values.push_back(extractor(sample));
        }
        result[key] = std::move(values);
    };
    push("gpu_util", [](const HostSample& s) { return s.gpu_util; });
    push("gpu_mem_used", [](const HostSample& s) { return s.gpu_mem_used; });
    push("gpu_mem_total", [](const HostSample& s) { return s.gpu_mem_total; });
    push("gpu_temp", [](const HostSample& s) { return s.gpu_temp; });
    push("gpu_power", [](const HostSample& s) { return s.gpu_power; });
    push("cpu_pct", [](const HostSample& s) { return s.cpu_pct; });
    push("ram_pct", [](const HostSample& s) { return s.ram_pct; });
    push("disk_read_mb", [](const HostSample& s) { return s.disk_read_mb; });
    push("disk_write_mb", [](const HostSample& s) { return s.disk_write_mb; });
    push("pcie_rx_mb", [](const HostSample& s) { return s.pcie_rx_mb; });
    push("pcie_tx_mb", [](const HostSample& s) { return s.pcie_tx_mb; });
    result["tok_s"] = throughput_decode_;
    result["prefill_tok_s_mean"] = throughput_prefill_;
    return result;
}

nlohmann::json ConsoleApi::overview(const ServeOptions& options,
                                    const ConsoleEngineStats& engine) {
    refresh_log();
    sample_host();

    std::lock_guard<std::mutex> lock(mutex_);

    nlohmann::json requests = nlohmann::json::array();
    for (auto it = requests_.rbegin(); it != requests_.rend(); ++it) {
        const auto& r = *it;
        requests.push_back({
            {"id", r.id}, {"at", r.at}, {"time", r.at}, {"protocol", r.protocol},
            {"prompt_tokens", r.prompt_tokens}, {"reused_tokens", r.reused_tokens},
            {"reused", r.reused_tokens}, {"output_tokens", r.output_tokens},
            {"ttft_ms", r.ttft_ms}, {"prefill_ms", r.prefill_ms}, {"prompt_ms", r.prefill_ms},
            {"decode_ms", r.decode_ms}, {"total_s", r.total_s}, {"duration_s", r.total_s},
            {"decode_tps", r.decode_tps}, {"decode_tok_s", r.decode_tps},
            {"prefill_tps", r.prefill_tps}, {"accept_rate", r.accept_rate},
            {"finish", r.finish}, {"hit_rate", nullptr}, {"pcie_share", nullptr},
            {"lane", r.lane > 0 ? nlohmann::json(r.lane) : nlohmann::json(nullptr)},
            {"resident_frontier", r.resident_frontier},
        });
    }

    nlohmann::json totals = {
        {"requests", totals_.requests}, {"errors", totals_.errors},
        {"prompt_tokens", totals_.prompt_tokens}, {"reused", totals_.reused},
        {"output_tokens", totals_.output_tokens}, {"prefill_ms", totals_.prefill_ms},
        {"prompt_ms", totals_.prefill_ms}, {"decode_ms", totals_.decode_ms},
        {"since", totals_.since},
    };

    const auto last = requests_.empty() ? RequestRow{} : requests_.back();
    const double now = now_seconds();
    const int max_concurrency = std::max(1, std::min(16, static_cast<int>(options.max_concurrency)));
    const bool has_engine_lanes = !engine.lanes.empty() && engine.attached && engine.residency_state == "gpu";
    // Prefer exact per-lane snapshots from the executor over aggregate running counts.
    int active_lanes  = 0;
    int prefill_lanes = 0;
    if (has_engine_lanes) {
        for (int i = 0; i < max_concurrency && i < static_cast<int>(engine.lanes.size()); ++i) {
            if (engine.lanes[i].occupied) { ++active_lanes; }
            if (engine.lanes[i].prefilling) { ++prefill_lanes; }
        }
    } else {
        active_lanes  = std::min(max_concurrency, static_cast<int>(engine.running_requests));
        prefill_lanes = std::min(active_lanes, static_cast<int>(engine.prefilling_requests));
    }
    const int decode_lanes = std::max(0, active_lanes - prefill_lanes);
    const int free_lanes   = std::max(0, max_concurrency - active_lanes);
    const bool active = active_lanes > 0 || prefill_lanes > 0;
    const std::string state = !engine.attached ? "error"
                              : engine.residency_state != "gpu" ? "unloaded"
                              : decode_lanes == 0 && prefill_lanes > 0 ? "reading"
                              : active ? "generating" : "idle";

    // Live aggregate tok/s from monotonic engine counters over the wall time between
    // overview polls (browser polls ~3 s). Falls back to the last 1 s log throughput
    // sample when it is fresh. Never reuses last request's per-request average.
    const bool delta_ok = stats_sample_valid_ && now - stats_sample_at_ >= 0.5;
    const double stats_dt = delta_ok ? (now - stats_sample_at_) : 0.0;
    double rate_decode  = -1.0;
    double rate_prefill = -1.0;
    if (delta_ok &&
        engine.committed_decode_tokens >= stats_decode_tokens_ &&
        engine.computed_prefill_tokens >= stats_prefill_tokens_) {
        rate_decode  = static_cast<double>(engine.committed_decode_tokens - stats_decode_tokens_) / stats_dt;
        rate_prefill = static_cast<double>(engine.computed_prefill_tokens - stats_prefill_tokens_) / stats_dt;
    }
    stats_sample_at_         = now;
    stats_decode_tokens_     = engine.committed_decode_tokens;
    stats_prefill_tokens_    = engine.computed_prefill_tokens;
    stats_sample_valid_      = true;

    const bool tp_fresh = last_tp_at_ > 0 && now - last_tp_at_ < 3.5;
    if (rate_decode < 0.0 && tp_fresh) { rate_decode = last_tp_decode_; }
    if (rate_prefill < 0.0 && tp_fresh) { rate_prefill = last_tp_prefill_; }

    // Exact HTTP request_id -> 1-based lane number from live slot snapshots. Requests still
    // waiting in the engine FIFO are not in any slot yet and keep lane 0 (shown as queued).
    std::map<std::int64_t, int> lane_by_http_id;
    for (std::size_t i = 0; i < engine.lanes.size(); ++i) {
        const auto& el = engine.lanes[i];
        if (!el.occupied || el.request_id == 0) { continue; }
        const auto map_it = engine.engine_to_http_requests.find(el.request_id);
        if (map_it != engine.engine_to_http_requests.end()) {
            lane_by_http_id[static_cast<std::int64_t>(map_it->second)] = static_cast<int>(i) + 1;
        }
    }

    nlohmann::json active_requests = nlohmann::json::array();
    for (auto it = in_flight_.begin(); it != in_flight_.end();) {
        if (now - it->second.at > 7200.0) { it = in_flight_.erase(it); continue; }
        const auto& inf = it->second;
        int req_lane = 0;
        if (const auto lane_it = lane_by_http_id.find(it->first); lane_it != lane_by_http_id.end()) {
            req_lane = lane_it->second;
        }
        active_requests.push_back({
            {"id", std::to_string(it->first)}, {"lane", req_lane}, {"at", inf.at},
            {"elapsed_s", std::max(0.0, now - inf.at)},
            {"protocol", inf.protocol}, {"stream", inf.stream},
            {"max_output_tokens", inf.max_output_tokens}, {"media_items", inf.media_items},
        });
        ++it;
    }

    nlohmann::json lanes_json = nlohmann::json::array();
    for (int i = 0; i < max_concurrency; ++i) {
        const auto& ls = lanes_[i];
        ConsoleEngineStats::LaneStats el;
        if (has_engine_lanes && i < static_cast<int>(engine.lanes.size())) { el = engine.lanes[i]; }
        bool lane_rate_ok = false;
        double lane_rate  = 0.0;
        if (has_engine_lanes) {
            if (delta_ok && el.occupied && !el.prefilling && prev_lane_occ_[i] &&
                !prev_lane_pref_[i] && el.generated_tokens >= prev_lane_gen_[i]) {
                lane_rate_ok = true;
                lane_rate    = static_cast<double>(el.generated_tokens - prev_lane_gen_[i]) / stats_dt;
            }
            prev_lane_gen_[i]  = el.generated_tokens;
            prev_lane_occ_[i]  = el.occupied;
            prev_lane_pref_[i] = el.prefilling;
        }
        const bool occupied = has_engine_lanes && el.occupied;
        const std::string lane_state = !occupied ? "idle" : el.prefilling ? "prefilling" : "generating";
        lanes_json.push_back({
            {"index", i + 1}, {"occupied", occupied}, {"state", lane_state},
            {"prefilling", el.prefilling}, {"decode_ready", el.decode_ready},
            {"prompt_tokens", occupied ? el.prompt_tokens : 0},
            {"generated_tokens", occupied ? el.generated_tokens : 0},
            {"context_tokens", occupied ? static_cast<std::uint64_t>(el.prompt_tokens) + el.generated_tokens : el.retained_tokens},
            {"retained_tokens", el.retained_tokens},
            {"tok_s", lane_rate_ok ? nlohmann::json(lane_rate) : nlohmann::json(nullptr)},
            {"known", ls.known},
            {"last_prompt_tokens", ls.last_prompt}, {"last_output_tokens", ls.last_output},
            {"last_at", ls.last_at}, {"reuse_path", ls.reuse_path},
        });
    }

    nlohmann::json live = {
        {"state", state}, {"running", engine.running_requests},
        {"active_lanes", active_lanes}, {"decode_lanes", decode_lanes},
        {"prefill_lanes", prefill_lanes}, {"free_lanes", free_lanes},
        {"max_concurrency", max_concurrency},
        {"prefilling", prefill_lanes}, {"waiting", engine.waiting_requests},
        {"queued", engine.waiting_requests},
        {"prompt_tokens", active ? last.prompt_tokens : 0},
        {"prompt_total", active ? last.prompt_tokens : 0},
        {"reused", active ? last.reused_tokens : 0},
        {"prompt_read", active ? std::max(0, last.prompt_tokens - last.reused_tokens) : 0},
        {"generated", 0},
        {"tok_s", decode_lanes > 0 && rate_decode >= 0.0 ? nlohmann::json(rate_decode) : nlohmann::json(nullptr)},
        {"prefill_tok_s_mean", prefill_lanes > 0 && rate_prefill >= 0.0 ? nlohmann::json(rate_prefill) : nlohmann::json(nullptr)},
        {"batch_size", active && now - last_tp_batch_at_ < 15.0 ? nlohmann::json(last_tp_batch_) : nlohmann::json(nullptr)},
        {"last_decode_tps", last.decode_tps > 0 ? nlohmann::json(last.decode_tps) : nlohmann::json(nullptr)},
        {"active_requests", std::move(active_requests)},
    };

    const int max_context = static_cast<int>(options.max_context);
    nlohmann::json health = {
        {"service", "ninfer"}, {"model", engine.model_id},
        {"max_context", options.max_context}, {"images", options.enable_vision},
        {"api_key", !options.api_key.empty()}, {"loaded", engine.attached},
        {"residency", engine.residency_state}, {"max_concurrency", options.max_concurrency},
        {"tp", options.tp},
    };
    nlohmann::json residency = {
        {"state", engine.residency_state}, {"retained_host_bytes", engine.retained_host_bytes},
    };
    nlohmann::json engine_json = {
        {"model", engine.model_id}, {"max_context", options.max_context},
        {"images", options.enable_vision},
        {"kv", options.kv_cache == KvCacheStorage::Int8Group64 ? "int8" : "bf16"},
        {"tp", options.tp}, {"max_concurrency", max_concurrency},
        {"ram_kv_window", options.ram_kv.gpu_tokens},
        {"ram_kv_budget_bytes", options.ram_kv.budget_bytes},
        {"max_pending", options.max_pending_requests},
        {"spec", options.speculative.backend == SpeculativeBackend::Mtp ? nlohmann::json("mtp") : nlohmann::json(nullptr)},
        {"draft_tokens", options.speculative.draft_tokens},
    };

    nlohmann::json cache = {
        {"enabled", options.prefix_cache_tokens > 0},
        {"budget_tokens", options.prefix_cache_tokens},
        {"archive", options.prefix_archive_path},
        {"archive_max_mib", options.prefix_archive_max_bytes / (1024ULL * 1024ULL)},
        {"requests", totals_.requests}, {"reused_tokens", totals_.reused},
        {"prompt_tokens", totals_.prompt_tokens},
        {"note", "ninfer 使用前缀缓存与磁盘归档；这里展示提示词复用统计，没有 Strata 的会话停车槽位概念。"},
    };

    nlohmann::json context = {
        {"last_prompt_tokens", last.prompt_tokens}, {"last_reused_tokens", last.reused_tokens},
        {"last_output_tokens", last.output_tokens}, {"max_tokens", max_context},
        {"pct", max_context > 0 ? std::min(100.0, (last.prompt_tokens + last.output_tokens) * 100.0 / max_context) : 0},
        {"cached", last.prompt_tokens + last.output_tokens}, {"reading", 0}, {"answering", 0},
        {"free", max_context > 0 ? std::max(0.0, static_cast<double>(max_context) - last.prompt_tokens - last.output_tokens) : 0},
    };

    nlohmann::json version = {
        {"string", NINFER_BUILD_VERSION},
        {"commit", NINFER_BUILD_COMMIT},
        {"built", NINFER_BUILD_TIME},
    };

    return {
        {"ts", now_seconds()}, {"upstream_ok", engine.attached}, {"base_url", ""},
        {"version", version},
        {"health", health}, {"residency", residency}, {"engine", engine_json},
        {"service", {{"flags", nlohmann::json::object()}}},
        {"machine", machine_json()}, {"history", history_json()},
        {"live", live}, {"lanes", std::move(lanes_json)},
        {"series", {{"decode", throughput_decode_}, {"prefill", throughput_prefill_}, {"batch", throughput_batch_}}},
        {"requests", requests}, {"requests_kept", requests_.size()},
        {"totals", totals}, {"speed_window", nlohmann::json::object()},
        {"conversation_cache", cache}, {"context", context},
    };
}

nlohmann::json ConsoleApi::log_tail(int lines) const {
    nlohmann::json result = nlohmann::json::array();
    if (log_path_.empty()) {
        return {{"lines", result}};
    }
    std::ifstream input(log_path_);
    if (!input.good()) {
        return {{"lines", result}};
    }
    std::vector<std::string> window;
    std::string line;
    while (std::getline(input, line)) {
        window.push_back(line);
        if (static_cast<int>(window.size()) > lines) {
            window.erase(window.begin());
        }
    }
    for (const auto& entry : window) {
        result.push_back(entry);
    }
    return {{"lines", result}};
}

} // namespace ninfer::serve

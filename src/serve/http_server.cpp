#include "serve/http_server.h"

#include "serve/anthropic_schema.h"
#include "serve/console_log.h"
#include "serve/http_body.h"
#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::serve {
namespace {

struct StreamingRequest {
    explicit StreamingRequest(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

void write_stream_item(httplib::DataSink& sink, StreamingRequest& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

void write_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_error_body(error), "application/json");
}

// Anthropic-shaped error body ({"type":"error","error":{...}}), used by the
// /v1/messages endpoints so Claude clients see the error format they expect.
void write_messages_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_messages_error_body(error), "application/json");
}

void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_error(res, error);
}

std::string sse_error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .speculative_drafted_tokens =
            current.speculative_drafted_tokens - previous.speculative_drafted_tokens,
        .speculative_accepted_tokens =
            current.speculative_accepted_tokens - previous.speculative_accepted_tokens,
        .scheduler         = current,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.scheduler.running_requests != 0 ||
           report.scheduler.waiting_requests != 0;
}

std::string_view unstreamed_content(const GenerationOutcome& outcome) {
    if (outcome.streamed_content_bytes > outcome.text.size()) {
        throw std::logic_error("streamed content exceeds terminal content");
    }
    return std::string_view(outcome.text).substr(outcome.streamed_content_bytes);
}

} // namespace

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    if (response.status != 413 || !response.body.empty()) {
        return httplib::Server::HandlerResponse::Unhandled;
    }

    ApiError error;
    error.status  = 413;
    error.type    = "invalid_request_error";
    error.code    = "request_too_large";
    error.message = "request body exceeds the configured payload limit of " +
                    std::to_string(options.max_request_bytes) + " bytes";
    if (request.path.rfind("/v1/messages", 0) == 0) {
        write_messages_error(response, error);
    } else {
        write_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

HttpServer::HttpServer(ServeOptions options)
    : options_(std::move(options)),
      response_store_(options_.response_store_max_records, options_.response_store_max_bytes),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path),
      console_api_(options_.request_log_jsonl) {
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    server_.new_task_queue         = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, queued_requests);
    };
    // SSE sends headers and small token frames separately. Nagle can hold the first
    // frame behind a delayed ACK on a reused connection, adding about 40 ms to TTFT.
    server_.set_tcp_nodelay(true);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

void HttpServer::log_line(const std::string& line) {
    write_console_log(ConsoleLogLevel::Info, line);
}

namespace {
void erase_engine_request_mapping(std::map<std::uint64_t, std::uint64_t>& mapping,
                                  std::uint64_t http_request_id) {
    for (auto it = mapping.begin(); it != mapping.end();) {
        if (it->second == http_request_id) {
            it = mapping.erase(it);
        } else {
            ++it;
        }
    }
}
} // namespace

void HttpServer::log_request_start(const RequestLogContext& context,
                                   std::uint64_t engine_request_id) {
    {
        std::lock_guard lock(engine_req_mutex_);
        if (engine_request_id != 0) {
            engine_to_http_req_[engine_request_id] = context.id;
            while (engine_to_http_req_.size() > 512) {
                engine_to_http_req_.erase(engine_to_http_req_.begin());
            }
        }
    }
    log_line(format_request_start(context));
    request_jsonl_.write_request_start(context);
}

void HttpServer::log_request_rejected(const RequestRejectionLogContext& context) {
    log_line(format_request_rejected(context));
    request_jsonl_.write_request_rejected(context);
}

void HttpServer::log_request_done(const RequestLogContext& context,
                                  const GenerationOutcome& outcome) {
    log_line(format_request_done(context, outcome));
    request_jsonl_.write_request_done(context, outcome);
    std::lock_guard lock(engine_req_mutex_);
    erase_engine_request_mapping(engine_to_http_req_, context.id);
}

void HttpServer::log_request_error(const RequestLogContext& context, const std::string& message) {
    log_line(format_request_error(context, message));
    request_jsonl_.write_request_error(context, message);
    std::lock_guard lock(engine_req_mutex_);
    erase_engine_request_mapping(engine_to_http_req_, context.id);
}

void HttpServer::log_throughput(const ThroughputReport& report) {
    log_line(format_throughput(report));
    request_jsonl_.write_throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    ninfer::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) { break; }
        }

        const ninfer::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const ThroughputReport report      = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count());
        if (report_has_activity(report)) { log_throughput(report); }
        previous      = current;
        previous_time = now;
    }

    const ninfer::RuntimeStats current = service_->runtime_stats();
    const Clock::time_point now        = Clock::now();
    const ThroughputReport tail        = make_throughput_report(
        previous, current, std::chrono::duration<double>(now - previous_time).count());
    if (tail.computed_prefill_tokens != 0 || tail.committed_decode_tokens != 0 ||
        tail.decode_rounds != 0) {
        log_throughput(tail);
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    // Embedded console: static files under /console/ and two read-only JSON
    // endpoints. Mounted on a sub-path so the GET API routes below are not
    // shadowed (httplib serves mounted files before regular routes).
    if (!options_.console_dir.empty()) {
        server_.set_mount_point("/console", options_.console_dir);

        // Make the base URL open the console directly. A redirect (rather than a
        // mount at "/") keeps the static-file handler from shadowing the JSON
        // API routes registered below.
        server_.Get("/", [](const httplib::Request&, httplib::Response& res) {
            res.status = 302;
            res.set_header("Location", "/console/");
        });

        server_.Get("/console/api/overview",
                    [this](const httplib::Request& req, httplib::Response& res) {
                        handle_console_overview(req, res);
                    });
        server_.Get("/console/api/log",
                    [this](const httplib::Request& req, httplib::Response& res) {
                        handle_console_log(req, res);
                    });
    }

    register_live();
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        // The console is a read-only local dashboard: its static files, overview
        // and log tail carry no generation capability and stay reachable without
        // the API key, mirroring /health. Model load/offload still require auth
        // through /ninfer/model/*.
        const bool console_read =
            req.method == "GET" &&
            (req.path == "/" || req.path == "/console" || req.path.rfind("/console/", 0) == 0);
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS" ||
            console_read) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Accept both the OpenAI-style bearer token and the Anthropic-style
        // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
        // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
        const bool bearer_ok =
            req.get_header_value("Authorization") == ("Bearer " + options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            // Render the 401 in the shape the target endpoint speaks.
            if (req.path.rfind("/v1/messages", 0) == 0) {
                write_messages_error(res, error);
            } else {
                write_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                write_error(res, e.error());
            } catch (const std::exception& e) { write_exception(res, e); } catch (...) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                write_error(res, error);
            }
        });

    // Liveness probe that doubles as capability discovery: a client that holds only the base URL
    // must be able to size its prompt (max_context), learn the public model id, and decide whether
    // images are accepted. Key set mirrors the Strata /health this deployment is benchmarked
    // against, plus the two run-shape fields a dual-card host cannot otherwise infer. `api_key` is
    // deliberately a flag, never the value.
    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json body{{"status", "ok"}};
        if (service_ != nullptr) {
            const ModelResidency residency = service_->model_residency();
            body["service"]                 = "ninfer";
            body["model"]                   = public_model_id_;
            body["max_context"]             = options_.max_context;
            body["images"]                  = options_.enable_vision;
            body["image_generation"]        = false;
            body["api_key"]                 = !options_.api_key.empty();
            // The route is only reachable after attach() and warmup, so the weights are loaded;
            // `residency` separates GPU-resident service from a deliberate offload to host RAM.
            body["loaded"]          = true;
            body["residency"]       = residency.state;
            body["max_concurrency"] = options_.max_concurrency;
            body["tp"]              = options_.tp;
        }
        res.set_content(body.dump(), "application/json");
    });
    // Only the owning launcher receives this per-process capability. Ordinary
    // inference clients cannot change the defaults for other requests.
    if (const char* key = std::getenv("NINFER_LAUNCHER_TOKEN"); key && *key) {
        server_.Post("/ninfer/model/defaults", [this, token = std::string(key)](
                         const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("X-NInfer-Launcher") != token) {
                res.status = 403;
                return;
            }
            try {
                auto args = nlohmann::json::parse(req.body).get<std::vector<std::string>>();
                if (args.size() > 24) throw std::invalid_argument("Too many default options");
                for (const auto& arg : args) {
                    if (arg.find('\0') != std::string::npos) throw std::invalid_argument("Invalid option");
                    if (!arg.starts_with("--")) continue;
                    static constexpr std::string_view allowed[] = {
                        "--default-max-tokens", "--thinking-budget", "--no-thinking", "--preserve-thinking",
                        "--no-prefix-reuse", "--greedy", "--temperature", "--top-p", "--top-k",
                        "--min-p", "--presence-penalty", "--frequency-penalty", "--seed"};
                    if (std::find(std::begin(allowed), std::end(allowed), arg) == std::end(allowed))
                        throw std::invalid_argument("Option requires restart");
                }
                args.insert(args.begin(), {"ninfer-serve", "model.ninfer"});
                std::vector<char*> argv;
                for (auto& arg : args) argv.push_back(arg.data());
                const auto values = parse_serve_options(static_cast<int>(argv.size()), argv.data());
                if (options_.max_output_tokens && values.default_max_tokens > options_.max_output_tokens)
                    throw std::invalid_argument("Output default exceeds hard limit");
                auto next = std::make_shared<ServeOptions>(options_);
                next->default_max_tokens = values.default_max_tokens;
                next->thinking_budget = values.thinking_budget;
                next->enable_thinking = values.enable_thinking;
                next->preserve_thinking = values.preserve_thinking;
                next->greedy = values.greedy;
                next->allow_prefix_reuse = values.allow_prefix_reuse;
                next->sampling_overrides = values.sampling_overrides;
                defaults_.store(std::move(next));
                res.set_content("{}", "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(nlohmann::json({{"error", e.what()}}).dump(), "application/json");
            }
        });
    }
    const auto residency_response = [this](httplib::Response& res) {
        const auto state = service_->model_residency();
        res.set_content(nlohmann::json{
            {"state", state.state}, {"retained_host_bytes", state.retained_host_bytes},
            {"phase", state.phase}, {"done", state.done}, {"total", state.total},
            {"active_requests", state.active_requests}, {"cache_preserved", false}
        }.dump(), "application/json");
    };
    server_.Get("/ninfer/model", [residency_response](const httplib::Request&, httplib::Response& res) {
        residency_response(res);
    });
    server_.Post("/ninfer/model/offload", [this, residency_response](const httplib::Request&, httplib::Response& res) {
        service_->offload_to_memory();
        residency_response(res);
    });
    server_.Post("/ninfer/model/load", [this, residency_response](const httplib::Request&, httplib::Response& res) {
        service_->load_from_memory();
        residency_response(res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/ninfer/visual-preread", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/ninfer/visual-choice", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res);
    });
}

ConsoleEngineStats HttpServer::console_engine_stats() const {
    ConsoleEngineStats snapshot;
    snapshot.attached  = service_ != nullptr;
    snapshot.model_id  = public_model_id_;
    if (service_ == nullptr) {
        return snapshot;
    }
    const ModelResidency residency = service_->model_residency();
    const ninfer::RuntimeStats stats = service_->runtime_stats();
    snapshot.residency_state         = residency.state;
    snapshot.retained_host_bytes     = residency.retained_host_bytes;
    snapshot.computed_prefill_tokens = stats.computed_prefill_tokens;
    snapshot.committed_decode_tokens = stats.committed_decode_tokens;
    snapshot.running_requests        = stats.running_requests;
    snapshot.prefilling_requests     = stats.prefilling_requests;
    snapshot.decode_ready_requests   = stats.decode_ready_requests;
    snapshot.waiting_requests        = stats.waiting_requests;
    for (const auto& lane : service_->lane_stats()) {
        ConsoleEngineStats::LaneStats ls;
        ls.occupied          = lane.occupied;
        ls.prefilling        = lane.prefilling;
        ls.decode_ready      = lane.decode_ready;
        ls.prompt_tokens     = lane.prompt_tokens;
        ls.generated_tokens  = lane.generated_tokens;
        ls.retained_tokens   = lane.retained_tokens;
        ls.request_id        = lane.request_id;
        snapshot.lanes.push_back(ls);
    }
    {
        std::lock_guard lock(engine_req_mutex_);
        snapshot.engine_to_http_requests = engine_to_http_req_;
    }
    return snapshot;
}

void HttpServer::handle_console_overview(const httplib::Request&, httplib::Response& res) {
    const nlohmann::json body = console_api_.overview(options_, console_engine_stats());
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_console_log(const httplib::Request&, httplib::Response& res) const {
    const nlohmann::json body = console_api_.log_tail(80);
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now()), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_error(res, error);
        return;
    }
    res.set_content(make_model_object(public_model_id_, unix_time_now()), "application/json");
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    nlohmann::ordered_json body;
    try {
        body = nlohmann::ordered_json::parse(json_payload(req.body));
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        // Diagnostics: a rejected parse never reaches the request log, which left the hermes
        // 400 unexplained on 2026-11-02. Print size and both ends so NaN/Infinity literals or a
        // truncated body are identifiable from journalctl alone.
        std::fprintf(stderr, "[ninfer-serve] chat body is invalid JSON, %zu bytes\n",
                     req.body.size());
        std::fprintf(stderr, "  head: %.400s\n", req.body.c_str());
        if (req.body.size() > 400) {
            std::fprintf(stderr, "  tail: %s\n", req.body.c_str() + req.body.size() - 300);
        }
        // Diagnostics 2026-12-09: dump the full rejected body so a corrupted
        // (header-prepended / truncated) payload can be inspected byte-for-byte.
        // Hex-escaped head so CR/LF and other control bytes are visible in journalctl.
        {
            std::string dbg;
            const size_t n = std::min<size_t>(req.body.size(), 160);
            for (size_t i = 0; i < n; ++i) {
                const unsigned char ch = static_cast<unsigned char>(req.body[i]);
                if (ch == '\r') dbg += "\\r";
                else if (ch == '\n') dbg += "\\n";
                else if (ch >= 0x20 && ch < 0x7f) dbg += static_cast<char>(ch);
                else { char b[5]; std::snprintf(b, sizeof(b), "\\x%02x", ch); dbg += b; }
            }
            std::fprintf(stderr, "  head_esc: %s\n", dbg.c_str());
        }
        write_error(res, error);
        return;
    }

    const auto defaults = defaults_.load();
    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = defaults->default_max_tokens;
        limits.max_output_tokens = options_.max_output_tokens;
        request                   = parse_chat_completion_request(body, limits);
        if (request.model != public_model_id_) {
            ApiError error;
            error.status  = 404;
            error.type    = "invalid_request_error";
            error.code    = "model_not_found";
            error.message = "model '" + request.model + "' not found";
            throw ApiException(std::move(error));
        }
    } catch (const ApiException& e) {
        const ApiError& err = e.error();
        // Diagnostics: same gap as the JSON path -- schema rejections on the Chat Completions
        // endpoint were answered with a 400 but never logged, so the client's "Error code: 400"
        // with no body had no server-side trace.
        std::fprintf(stderr,
                     "[ninfer-serve] chat request rejected: status=%d param=%s code=%s "
                     "message=%s messages=%zu tools=%zu body=%zu bytes\n",
                     err.status, err.param.c_str(), err.code.c_str(), err.message.c_str(),
                     body.contains("messages") && body.at("messages").is_array()
                         ? body.at("messages").size()
                         : static_cast<std::size_t>(0),
                     body.contains("tools") && body.at("tools").is_array()
                         ? body.at("tools").size()
                         : static_cast<std::size_t>(0),
                     req.body.size());
        write_error(res, err);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); }, defaults.get());
    } catch (const ApiException& e) {
        log_request_rejected(make_request_rejection_log_context(req_id, "openai_chat_completions",
                                                                request, e.error()));
        write_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        log_request_rejected(
            make_request_rejection_log_context(req_id, "openai_chat_completions", request, error));
        write_error(res, error);
        return;
    }

    const std::string id       = new_chat_completion_id();
    const std::int64_t created = unix_time_now();
    const std::string model    = request.model;

    const RequestLogContext log_context =
        make_request_log_context(req_id, "openai_chat_completions", request, prepared);
    log_request_start(log_context, prepared.generation.engine_request_id());

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage = outcome.usage();
            std::string response_body;
            if (!outcome.tool_calls.empty()) {
                response_body = make_chat_completion_tool_response(
                    id, model, created, outcome.text, outcome.reasoning, outcome.tool_calls, usage);
            } else {
                response_body = make_chat_completion_response(
                    id, model, created, outcome.text, outcome.reasoning,
                    finish_reason_wire(outcome.finish_reason), usage);
            }
            set_owned_content(res, std::move(response_body), prepared.lifetime);
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            throw;
        }
        return;
    }

    auto stream              = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool include_usage = stream->prepared.include_usage;
    const bool tool_capable  = stream->prepared.tool_capable;

    // SSE hints: disable client/proxy caching and reverse-proxy response buffering
    // so tokens flush immediately. Content-Type is set by the chunked provider.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, created, model, include_usage, tool_capable,
         log_context](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            try {
                write_stream_item(sink, *stream,
                                  make_chat_chunk_role(id, model, created, include_usage));
                StreamSink output;
                output.on_content = [&](const std::string& text) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_content(id, model, created, text, include_usage));
                };
                output.on_reasoning = [&](const std::string& text) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_reasoning(id, model, created, text, include_usage));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                const std::string_view remaining = unstreamed_content(outcome);
                if (!outcome.tool_calls.empty()) {
                    if (!remaining.empty()) {
                        write_stream_item(sink, *stream,
                                          make_chat_chunk_content(id, model, created,
                                                                  std::string(remaining),
                                                                  include_usage));
                    }
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_tool_calls(
                                          id, model, created, outcome.tool_calls, include_usage));
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_final(id, model, created, "tool_calls", include_usage));
                } else {
                    if (tool_capable && !remaining.empty()) {
                        write_stream_item(sink, *stream,
                                          make_chat_chunk_content(id, model, created,
                                                                  std::string(remaining),
                                                                  include_usage));
                    }
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_final(id, model, created,
                                              finish_reason_wire(outcome.finish_reason),
                                              include_usage));
                }
                if (include_usage) {
                    const CompletionUsage usage = outcome.usage();
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_usage(id, model, created, usage));
                }
                write_stream_item(sink, *stream, sse_done());
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error().message);
                try {
                    write_stream_item(sink, *stream, sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                try {
                    write_stream_item(sink, *stream, sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(json_payload(req.body));
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }
    try {
        RequestLimits limits;
        const auto defaults = defaults_.load();
        limits.default_max_tokens       = defaults->default_max_tokens;
        limits.max_output_tokens = options_.max_output_tokens;
        const GenerationRequest request = parse_messages_request(body, limits);
        const int input_tokens          = service_->count_prompt_tokens(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); }, defaults.get());
        res.set_content(make_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& e) {
        write_messages_error(res, e.error());
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        write_messages_error(res, error);
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(json_payload(req.body));
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }

    const auto defaults = defaults_.load();
    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = defaults->default_max_tokens;
        limits.max_output_tokens = options_.max_output_tokens;
        // The Anthropic endpoint accepts any `model` string (Claude Code sends real
        // Claude model names) and echoes it back; it never 404s on model id.
        request = parse_messages_request(body, limits);
    } catch (const ApiException& e) {
        write_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        write_messages_error(res, error);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); }, defaults.get());
    } catch (const ApiException& e) {
        log_request_rejected(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, e.error()));
        write_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        log_request_rejected(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, error));
        write_messages_error(res, error);
        return;
    }

    const std::string id    = new_message_id();
    const std::string model = request.model; // echo the requested model
    const int input_tokens  = prepared.prompt_tokens;

    const RequestLogContext log_context =
        make_request_log_context(req_id, "anthropic_messages", request, prepared);
    log_request_start(log_context, prepared.generation.engine_request_id());

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage = outcome.usage();
            const char* stop_reason =
                messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
            set_owned_content(res,
                              make_messages_response(id, model, outcome.text, outcome.reasoning,
                                                     outcome.tool_calls, stop_reason, usage),
                              prepared.lifetime);
        } catch (const ApiException& e) {
            log_request_error(log_context, e.error().message);
            write_messages_error(res, e.error());
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            ApiError error;
            error.status  = 500;
            error.type    = "internal_error";
            error.message = e.what();
            write_messages_error(res, error);
        }
        return;
    }

    auto stream             = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool tool_capable = stream->prepared.tool_capable;

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, model, input_tokens, tool_capable,
         log_context](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;

            int next_index     = 0;
            bool thinking_open = false;
            int thinking_index = -1;
            bool text_open     = false;
            int text_index     = -1;
            try {
                write_stream_item(sink, *stream, make_message_start(id, model, input_tokens));

                StreamSink output;
                output.on_reasoning = [&](const std::string& text) {
                    if (!thinking_open) {
                        thinking_index = next_index++;
                        thinking_open  = true;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_thinking(thinking_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_thinking(thinking_index, text));
                };
                output.on_content = [&](const std::string& text) {
                    if (thinking_open) {
                        write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                        thinking_open = false;
                    }
                    if (!text_open) {
                        text_index = next_index++;
                        text_open  = true;
                        write_stream_item(sink, *stream, make_content_block_start_text(text_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_text(text_index, text));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                const std::string_view remaining = unstreamed_content(outcome);

                if (thinking_open) {
                    write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                    thinking_open = false;
                }
                if (text_open) {
                    write_stream_item(sink, *stream, make_content_block_stop(text_index));
                    text_open = false;
                }

                if (tool_capable) {
                    if (!remaining.empty()) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream, make_content_block_start_text(idx));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_text(idx, std::string(remaining)));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                    for (const ToolCall& call : outcome.tool_calls) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_tool_use(idx, call));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_tool_json(idx, call.arguments_json));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                }

                if (next_index == 0) {
                    const int idx = next_index++;
                    write_stream_item(sink, *stream, make_content_block_start_text(idx));
                    write_stream_item(sink, *stream, make_content_block_stop(idx));
                }

                const char* stop_reason =
                    messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
                write_stream_item(sink, *stream,
                                  make_message_delta(stop_reason, outcome.usage()));
                write_stream_item(sink, *stream, make_message_stop());
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error().message);
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const ninfer::LoadSummary load = service.load_summary();
    public_model_id_               = resolve_public_model_id(options_, load.model_id);
    service_                       = &service;
    request_jsonl_.write_server_start(options_, service.sampling_defaults(), public_model_id_, load,
                                      service.memory_summary());
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace ninfer::serve

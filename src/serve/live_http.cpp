#include "serve/http_server.h"
#include <nlohmann/json.hpp>
#include <optional>

namespace ninfer::serve {
namespace {
using Json = nlohmann::json;
using namespace std::chrono_literals;

struct Observation {
    std::uint64_t id;
    std::string image, feedback;
    bool executing;
};

struct Decision {
    Observation frame;
    GenerationRequest input;
    ninfer::PreparedPrompt prepared;
    double stage_ms = 0;
    std::string failure;
};

ChatTurn message(ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.text = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}
} // namespace

struct HttpServer::Live {
    std::mutex lock;
    std::condition_variable changed;
    std::atomic<bool> closed{false};
    std::atomic<std::uint64_t> latest{0};
    std::optional<Observation> pending;
    std::unique_ptr<Decision> staged;

    std::string id, system, task;
    std::chrono::steady_clock::time_point touched = std::chrono::steady_clock::now();

    void close() {
        closed = true;
        changed.notify_all();
    }
};

void HttpServer::register_live() {
    server_.Post("/v1/ninfer/live/frame", [this](const httplib::Request& req,
                                                 httplib::Response& res) {
        std::shared_ptr<Live> s;
        {
            std::lock_guard guard(live_lock_);
            s = live_.lock();
        }
        if (!s || s->closed || req.get_header_value("X-Live-Session") != s->id) {
            res.status = 410;
            return;
        }
        if (req.body.size() > 8 * 1024 * 1024) {
            res.status = 413;
            return;
        }
        try {
            const auto body = Json::parse(req.body);
            if (body.value("close", false)) {
                s->close();
                res.status = 204;
                return;
            }
            if (!body.at("frame").is_number_unsigned()) {
                res.status = 400;
                return;
            }
            Observation obs{body.at("frame").get<std::uint64_t>(),
                            body.at("image").get<std::string>(),
                            body.at("feedback").get<std::string>(), body.value("executing", false)};
            if (!obs.image.starts_with("data:image/webp;base64,") || obs.feedback.size() > 16384) {
                res.status = 400;
                return;
            }
            std::lock_guard guard(s->lock);
            if (obs.id <= s->latest) {
                res.status = 409;
                return;
            }
            s->touched = std::chrono::steady_clock::now();
            s->latest  = obs.id;
            s->pending = std::move(obs);
            s->changed.notify_all();
            res.status = 202;
        } catch (const Json::exception&) { res.status = 400; }
    });
    server_.Post("/v1/ninfer/live", [this](const httplib::Request& req, httplib::Response& res) {
        auto settings = defaults_.load();
        if (!settings->enable_vision || settings->vision_device != VisionDevice::GpuTP4 ||
            !settings->allow_prefix_reuse || !settings->max_pending_requests) {
            res.status = 422;
            return;
        }
        auto s = std::make_shared<Live>();
        try {
            auto config = Json::parse(req.body);
            if (config.at("model") != public_model_id_) {
                res.status = 404;
                return;
            }
            s->id     = config.at("session").get<std::string>();
            s->task   = config.at("task").get<std::string>();
            s->system = config.at("system").get<std::string>();
            if (s->id.size() != 32 || s->task.empty() ||
                s->task.size() + s->system.size() > 32768) {
                res.status = 400;
                return;
            }
        } catch (const Json::exception&) {
            res.status = 400;
            return;
        }
        {
            std::lock_guard guard(live_lock_);
            if (auto active = live_.lock(); active && !active->closed) {
                res.status = 409;
                return;
            }
            live_ = s;
        }
        std::shared_ptr<GenerationService::Live> live;
        try {
            live = std::make_shared<GenerationService::Live>(service_->open_live());
        } catch (const std::exception&) {
            s->close();
            res.status = 409;
            return;
        }
        res.set_header("Cache-Control", "no-store");
        res.set_chunked_content_provider(
            "application/x-ndjson",
            [this, s, settings, live](size_t, httplib::DataSink& sink) {
                auto emit = [&](const Json& obj) {
                    auto line = obj.dump() + "\n";
                    return sink.write(line.data(), line.size());
                };
                if (!emit({{"event", "ready"}, {"resident", true}})) {
                    s->close();
                    return false;
                }
                // Separate GPU ingress from the consumer of generated tokens.
                // Bound work to one generation, one staged handle and the latest image.
                std::jthread producer([this, s, settings, live](std::stop_token stop) {
                    while (!stop.stop_requested() && !s->closed) {
                        auto next = std::make_unique<Decision>();
                        {
                            std::unique_lock guard(s->lock);
                            s->changed.wait_for(guard, 100ms, [&] {
                                return s->closed || (s->pending && !s->staged);
                            });
                            if (s->closed || !s->pending || s->staged) continue;
                            next->frame = std::move(*s->pending);
                            s->pending.reset();
                        }
                        auto& input = next->input;
                        auto& obs   = next->frame;
                        try {
                            input.model                = public_model_id_;
                            input.enable_thinking      = false;
                            input.sampling.temperature = 0;
                            input.max_tokens_set       = true;
                            input.max_tokens     = settings->max_output_tokens
                                                       ? std::min(96, settings->max_output_tokens)
                                                       : 96;
                            input.visual_preread = true;
                            if (input.messages.empty())
                                input.messages.push_back(message(ChatRole::System, s->system));
                            ChatTurn turn =
                                message(ChatRole::User, "任务：" + s->task + "\n" + obs.feedback +
                                                            "\n只根据最新画面返回一行。");
                            ContentPart picture;
                            picture.kind              = ContentKind::Image;
                            picture.source.kind       = product::media_acquire::SourceKind::Data;
                            picture.source.value      = std::move(obs.image);
                            picture.source.media_type = "image/webp";
                            turn.content.insert(turn.content.begin(), std::move(picture));
                            input.messages.push_back(std::move(turn));
                            auto start     = std::chrono::steady_clock::now();
                            next->prepared = service_->stage_live(*live, input, *settings,
                                                                  [s] { return s->closed.load(); });
                            next->stage_ms = std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() - start)
                                                 .count();
                        } catch (const std::exception& e) { next->failure = e.what(); }
                        std::lock_guard guard(s->lock);
                        s->staged = std::move(next);
                        s->changed.notify_all();
                    }
                });
                bool connected = true;
                while (server_.is_running() && !s->closed && connected) {
                    std::unique_ptr<Decision> current;
                    {
                        std::unique_lock guard(s->lock);
                        s->changed.wait_for(guard, 1s, [&] { return s->closed || s->staged; });
                        if (s->closed || std::chrono::steady_clock::now() - s->touched > 120s)
                            break;
                        current = std::move(s->staged);
                        s->changed.notify_all();
                    }
                    if (!current) {
                        connected = emit({{"event", "heartbeat"}});
                        continue;
                    }
                    const auto id = current->frame.id;
                    try {
                        if (!current->failure.empty()) throw std::runtime_error(current->failure);
                        if (id != s->latest) continue;
                        auto outcome = live->session.advance(
                            std::move(current->prepared), current->input.max_tokens,
                            [s, id] { return s->closed || s->latest.load() > id; });
                        if (outcome.interrupted || id != s->latest || s->closed) continue;
                        if (outcome.text.empty()) throw std::runtime_error("empty live decision");
                        connected = emit({{"event", "action"},
                                          {"frame", id},
                                          {"text", outcome.text},
                                          {"executing", current->frame.executing},
                                          {"cached", outcome.resident},
                                          {"tokens", outcome.prompt},
                                          {"stage_ms", current->stage_ms},
                                          {"rounds", outcome.rounds},
                                          {"appended", outcome.prompt - outcome.resident}});
                    } catch (const std::exception& e) {
                        if (!s->closed) {
                            emit({{"event", "error"}, {"frame", id}, {"message", e.what()}});
                            break;
                        }
                    }
                }
                s->close();
                if (connected) sink.done();
                return connected;
            },
            [s](bool) { s->close(); });
    });
}
} // namespace ninfer::serve

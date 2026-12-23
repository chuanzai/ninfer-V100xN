#include "serve/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

std::string trim_ascii(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return std::string(text.substr(begin, end - begin));
}

std::string parameter_text(std::string_view text) {
    if (!text.starts_with('\n') && !text.starts_with("\r\n")) { return trim_ascii(text); }
    if (text.ends_with('\n')) {
        text.remove_prefix(text.starts_with("\r\n") ? 2 : 1);
        if (text.ends_with("\r\n")) { text.remove_suffix(2); }
        else if (text.ends_with('\n')) { text.remove_suffix(1); }
        return std::string(text);
    }
    return trim_ascii(text);
}

std::string rtrim_ascii(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return std::string(text.substr(0, end));
}

void skip_ws(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    if (name.empty() || name.size() > max_name_length) { return false; }
    for (const unsigned char c : name) {
        if (std::isalnum(c) == 0 && c != '_' && c != '-') { return false; }
    }
    return true;
}

std::string parameter_key(std::string_view tool, std::string_view parameter) {
    std::string key(tool);
    key.push_back('\x1f');
    key.append(parameter);
    return key;
}

// An absent or untyped declaration is treated as string-admitting: that keeps
// the historical behaviour for schemas NInfer cannot read.
bool schema_admits_string(const Json& property) {
    if (!property.is_object()) { return true; }
    const auto type = property.find("type");
    if (type == property.end()) { return true; }
    if (type->is_string()) { return type->get<std::string>() == "string"; }
    if (type->is_array()) {
        for (const Json& entry : *type) {
            if (entry.is_string() && entry.get<std::string>() == "string") { return true; }
        }
        return false;
    }
    return true;
}

Json parse_parameter_value(const std::string& raw, bool admits_string) {
    Json parsed = Json::parse(raw, nullptr, false);
    if (!parsed.is_discarded()) { return parsed; }
    // Qwen3.8 sometimes spells typed scalars in Python style. JSON has no such
    // literals, so the strict decode above rejects them; forwarding the text as
    // a string is what makes a boolean parameter fail the client's schema check.
    // A string-admitting parameter keeps its raw text unchanged.
    if (!admits_string) {
        if (raw == "True") { return true; }
        if (raw == "False") { return false; }
        if (raw == "None") { return nullptr; }
    }
    return Json(raw);
}

std::string new_tool_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "call_%016llx",
                  static_cast<unsigned long long>(dist(rng)));
    return std::string(buf.data());
}

constexpr std::string_view kToolOpen      = "<tool_call>";
constexpr std::string_view kToolClose     = "</tool_call";
constexpr std::string_view kFunctionOpen  = "<function=";
constexpr std::string_view kFunctionClose = "</function";
constexpr std::string_view kParamOpen     = "<parameter=";
constexpr std::string_view kParamClose    = "</parameter";

// Qwen4 偶尔在并行的第二个调用块里丢掉 "<function" / "<parameter" 前缀：
//   <tool_call>=bash>
//   <command>
//   ...</parameter>
//   <parameter=description>...</parameter></function></tool_call>
// 修复模式（repair）只在严格解析失败后重试，接受这种残缺拼写。
std::size_t call_open_name_begin(std::string_view text, std::size_t pos, bool repair) {
    if (!starts_with_at(text, pos, kToolOpen)) { return 0; }
    pos += kToolOpen.size();
    skip_ws(text, pos);
    if (starts_with_at(text, pos, kFunctionOpen)) { return pos + kFunctionOpen.size(); }
    if (repair && pos < text.size() && text[pos] == '=') { return pos + 1; }
    return 0;
}

bool is_call_open(std::string_view text, std::size_t pos, bool repair = false) {
    return call_open_name_begin(text, pos, repair) != 0;
}

bool match_param_open(std::string_view text, std::size_t pos, bool repair, std::string& key,
                      std::size_t& value_begin) {
    if (starts_with_at(text, pos, kParamOpen)) {
        const std::size_t key_begin = pos + kParamOpen.size();
        const std::size_t key_end   = text.find('>', key_begin);
        if (key_end == std::string_view::npos || key_end == key_begin) { return false; }
        key.assign(text.substr(key_begin, key_end - key_begin));
        value_begin = key_end + 1;
        return true;
    }
    if (!repair || pos >= text.size() || text[pos] != '<') { return false; }
    std::size_t cursor                  = pos + 1;
    const std::size_t key_begin         = cursor;
    while (cursor < text.size() &&
           (std::isalnum(static_cast<unsigned char>(text[cursor])) != 0 || text[cursor] == '_' ||
            text[cursor] == '-')) {
        ++cursor;
    }
    if (cursor == key_begin || cursor >= text.size() || text[cursor] != '>') { return false; }
    key.assign(text.substr(key_begin, cursor - key_begin));
    value_begin = cursor + 1;
    return true;
}

// 关闭标签偶尔丢 '>'（Qwen4 实际退化：`</parameter</function>`）。只有紧跟
// 下一个标签、空白或文本结尾时才接受缺 '>' 的拼写。
std::size_t tag_close_end(std::string_view text, std::size_t pos, std::string_view base) {
    if (!starts_with_at(text, pos, base)) { return 0; }
    std::size_t after = pos + base.size();
    if (after < text.size() && text[after] == '>') { return after + 1; }
    if (after == text.size() || text[after] == '<' ||
        std::isspace(static_cast<unsigned char>(text[after])) != 0) {
        return after;
    }
    return 0;
}

bool consume_call_close(std::string_view text, std::size_t& pos) {
    std::size_t after = tag_close_end(text, pos, kFunctionClose);
    if (after == 0) { return false; }
    skip_ws(text, after);
    after = tag_close_end(text, after, kToolClose);
    if (after == 0) { return false; }
    pos = after;
    return true;
}

struct ParseContext {
    // A malformed nested example can be encountered from several enclosing values.
    // Remember its result instead of repeatedly parsing the same suffix.
    std::unordered_map<std::size_t, std::size_t> nested_ends;
    bool nesting_limit = false;
};

bool parse_call_at(std::string_view text, std::size_t& pos, std::size_t max_name_length,
                   ToolCall& out, ParseContext& context, const ToolParameterEncodings& encodings,
                   unsigned nesting = 0, bool repair = false) {
    if (nesting == 64) {
        context.nesting_limit = true;
        return false;
    }
    const std::size_t name_begin = call_open_name_begin(text, pos, repair);
    if (name_begin == 0) { return false; }
    const std::size_t name_end = text.find('>', name_begin);
    if (name_end == std::string_view::npos || name_end == name_begin) { return false; }
    const std::string name = std::string(text.substr(name_begin, name_end - name_begin));
    if (!valid_function_name(name, max_name_length)) { return false; }
    pos = name_end + 1;

    Json args = Json::object();
    for (;;) {
        skip_ws(text, pos);
        if (consume_call_close(text, pos)) { break; }
        std::string key;
        std::size_t value_begin = 0;
        if (!match_param_open(text, pos, repair, key, value_begin)) { return false; }
        pos = value_begin;
        for (;;) {
            pos = text.find('<', pos);
            if (pos == std::string_view::npos) { return false; }
            // Only a complete nested call is structural. A lone quoted opener
            // must not hide the actual parameter/function terminators.
            if (is_call_open(text, pos)) {
                auto cached = context.nested_ends.find(pos);
                if (cached == context.nested_ends.end()) {
                    std::size_t end = pos;
                    ToolCall nested;
                    if (!parse_call_at(text, end, max_name_length, nested, context, encodings,
                                       nesting + 1)) {
                        if (context.nesting_limit) { return false; }
                        end = std::string_view::npos;
                    }
                    cached = context.nested_ends.emplace(pos, end).first;
                }
                const std::size_t nested_end = cached->second;
                if (nested_end != std::string_view::npos) {
                    pos = nested_end;
                    continue;
                }
            }
            const std::size_t param_close = tag_close_end(text, pos, kParamClose);
            if (param_close != 0) {
                std::size_t after = param_close;
                skip_ws(text, after);
                std::size_t call_end = after;
                std::string sibling_key;
                std::size_t sibling_value_begin = 0;
                // Tag spellings inside code/regex strings are data unless the
                // surrounding grammar can continue with a sibling or call end.
                if (starts_with_at(text, after, kParamOpen) ||
                    match_param_open(text, after, repair, sibling_key, sibling_value_begin) ||
                    consume_call_close(text, call_end)) {
                    // Keep the quoted-tag-aware extraction from upstream (fix #9), then apply
                    // our schema-aware decoder so Python-style typed scalars (True/False/None)
                    // are not forwarded as strings. parse_parameter_value already tries strict
                    // JSON first, so this is a superset of the upstream behaviour.
                    const std::string raw = parameter_text(text.substr(value_begin, pos - value_begin));
                    args[key] = parse_parameter_value(raw, encodings.admits_string(name, key));
                    pos = after;
                    break;
                }
            }
            ++pos;
        }
    }

    out.name           = name;
    out.arguments_json = args.dump();
    return true;
}

ParsedToolCallOutput fallback(const std::string& text) {
    ParsedToolCallOutput out;
    out.content = text;
    return out;
}

} // namespace

void ToolParameterEncodings::add(const ToolDefinition& tool) {
    if (tool.name.empty()) { return; }
    const Json definition = Json::parse(tool.definition_json, nullptr, false);
    if (definition.is_discarded() || !definition.is_object()) { return; }

    const Json* parameters = nullptr;
    const auto function    = definition.find("function");
    if (function != definition.end() && function->is_object()) {
        const auto found = function->find("parameters");
        if (found != function->end()) { parameters = &*found; }
    } else {
        const auto found = definition.find("parameters");
        if (found != definition.end()) { parameters = &*found; }
    }
    if (parameters == nullptr || !parameters->is_object()) { return; }

    const auto properties = parameters->find("properties");
    if (properties == parameters->end() || !properties->is_object()) { return; }
    for (auto it = properties->begin(); it != properties->end(); ++it) {
        admits_string_.emplace(parameter_key(tool.name, it.key()),
                               schema_admits_string(it.value()));
    }
}

bool ToolParameterEncodings::admits_string(std::string_view tool,
                                           std::string_view parameter) const {
    const auto found = admits_string_.find(parameter_key(tool, parameter));
    return found == admits_string_.end() ? true : found->second;
}

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolParameterEncodings& encodings) {
    std::size_t first = text.find(kToolOpen);
    while (first != std::string::npos && !is_call_open(text, first, true)) {
        first = text.find(kToolOpen, first + kToolOpen.size());
    }
    if (first == std::string::npos) { return fallback(text); }

    ParsedToolCallOutput out;
    out.content = rtrim_ascii(std::string_view(text).substr(0, first));

    std::size_t pos = first;
    while (pos < text.size()) {
        skip_ws(text, pos);
        if (pos >= text.size()) { break; }
        ToolCall call;
        std::size_t end = pos;
        ParseContext strict_context;
        bool parsed = parse_call_at(text, end, max_tool_name_length, call, strict_context, encodings,
                                    0, false);
        if (!parsed) {
            ParseContext repair_context;
            end    = pos;
            parsed = parse_call_at(text, end, max_tool_name_length, call, repair_context, encodings,
                                   0, true);
        }
        if (!parsed) {
            // 后续调用块残缺时不能把整条回复退回纯文本——那会让已经解析出的
            // tool_calls 一起消失，客户端只看到 stop，agent 循环提前收尾。
            // 调用之后的普通文字仍按原语义整体回退为文本。
            const bool at_call_marker =
                starts_with_at(text, pos, kToolOpen);
            if (!at_call_marker || out.tool_calls.empty()) { return fallback(text); }
            break;
        }
        pos     = end;
        call.id = new_tool_call_id();
        out.tool_calls.push_back(std::move(call));
    }

    if (out.tool_calls.empty()) { return fallback(text); }
    out.is_tool_call_response = true;
    return out;
}

std::string ToolCallStreamFilter::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call stream filter is already finished"); }
    if (text.empty()) { return {}; }
    if (saw_tool_marker_) { return {}; }

    pending_.append(text);
    const std::size_t marker = pending_.find(kToolOpen);
    if (marker != std::string::npos) {
        std::size_t safe_end = marker;
        while (safe_end != 0 &&
               std::isspace(static_cast<unsigned char>(pending_[safe_end - 1])) != 0) {
            --safe_end;
        }
        std::string visible = pending_.substr(0, safe_end);
        pending_.clear();
        saw_tool_marker_ = true;
        emitted_bytes_ += visible.size();
        return visible;
    }

    const std::size_t prefix = longest_suffix_prefix(pending_, kToolOpen);
    std::size_t safe_end     = pending_.size() - prefix;
    while (safe_end != 0 && std::isspace(static_cast<unsigned char>(pending_[safe_end - 1])) != 0) {
        --safe_end;
    }
    std::string visible = pending_.substr(0, safe_end);
    pending_.erase(0, safe_end);
    emitted_bytes_ += visible.size();
    return visible;
}

std::string ToolCallStreamFilter::finish(std::string_view final_content) {
    if (finished_) { throw std::logic_error("tool-call stream filter is already finished"); }
    finished_ = true;
    if (emitted_bytes_ > final_content.size()) {
        throw std::logic_error("streamed tool-call prefix exceeds terminal content");
    }
    // The first literal marker may precede the real call (e.g. a regex in prose).
    // Publish all remaining parsed content, or all raw content on parse failure.
    std::string tail(final_content.substr(emitted_bytes_));
    pending_.clear();
    emitted_bytes_ += tail.size();
    return tail;
}

} // namespace ninfer::serve

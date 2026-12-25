#pragma once

// Recover a JSON payload when an HTTP client or intermediary accidentally
// delivers a whole HTTP request message (request line + headers + blank line +
// body) as the request body. Observed 2026-12-09 with WorkBuddy's sandboxed
// OpenAI SDK: large tool-call turns arrived at ninfer-serve with the absolute-URI
// request line and headers prepended, so nlohmann::json::parse rejected the body
// with "request body is not valid JSON" before inference ever started.
//
// The stripping is deliberately narrow: only a body that starts with an HTTP
// request line (METHOD SP ... SP HTTP/x.y) AND contains a header terminator is
// considered wrapped. Ordinary JSON bodies are returned byte-for-byte.

#include <string>
#include <string_view>

namespace ninfer::serve {
namespace detail {

inline bool looks_like_http_request_line(std::string_view line) {
    static constexpr std::string_view methods[] = {"GET ", "POST ", "PUT ", "PATCH ", "DELETE ", "HEAD ", "OPTIONS "};
    bool has_method = false;
    for (const auto m : methods) {
        if (line.size() >= m.size() && line.substr(0, m.size()) == m) {
            has_method = true;
            break;
        }
    }
    if (!has_method) return false;
    // Must end with an HTTP/x.y token.
    const auto pos = line.rfind(" HTTP/");
    return pos != std::string_view::npos && pos + 6 < line.size();
}

} // namespace detail

// Return the JSON payload portion of `body`, stripping an accidentally wrapped
// HTTP request message if present. Never mutates the input.
inline std::string_view json_payload(std::string_view body) {
    // Some intermediaries rebuild the wrapped message with bare LF instead of
    // CRLF, so accept both line endings for the request line and header block.
    const auto crlf = body.find("\r\n");
    const auto lf   = body.find('\n');
    std::size_t first_break = std::string_view::npos;
    std::size_t break_len   = 0;
    if (crlf != std::string_view::npos) { first_break = crlf; break_len = 2; }
    if (lf != std::string_view::npos && lf < crlf) {
        first_break = lf;
        break_len   = 1;
    }
    if (first_break == std::string_view::npos) {
        return body;
    }
    if (!detail::looks_like_http_request_line(body.substr(0, first_break))) {
        return body;
    }
    // Find the blank line ending the header block in whichever style it used.
    const auto crlf_end = body.find("\r\n\r\n", first_break);
    const auto lf_end   = body.find("\n\n", first_break);
    std::size_t header_end = std::string_view::npos;
    std::size_t header_sep = 0;
    if (crlf_end != std::string_view::npos) { header_end = crlf_end; header_sep = 4; }
    if (lf_end != std::string_view::npos && lf_end < crlf_end) {
        header_end = lf_end;
        header_sep = 2;
    }
    if (header_end == std::string_view::npos) {
        return body; // truncated wrapper; let the caller report the parse error
    }
    (void)break_len;
    return body.substr(header_end + header_sep);
}

} // namespace ninfer::serve

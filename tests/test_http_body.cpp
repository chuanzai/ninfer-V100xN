#include "serve/http_body.h"

#include <iostream>
#include <string>
#include <string_view>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using ninfer::serve::json_payload;
    int failures = 0;

    const std::string plain = R"({"model":"qwen4-35b-a3b","messages":[]})";
    failures += check(json_payload(plain) == plain, "plain JSON body was altered");

    const std::string crlf_wrapped =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 192.168.11.6:8080\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 42\r\n\r\n"
        R"({"model":"qwen4-35b-a3b","messages":[]})";
    failures += check(json_payload(crlf_wrapped) == plain,
                      "CRLF-wrapped HTTP request did not expose its JSON payload");

    const std::string lf_wrapped =
        "POST http://192.168.11.6:8080/v1/chat/completions HTTP/1.1\n"
        "Host: 192.168.11.6:8080\n"
        "Content-Type: application/json\n\n"
        R"({"model":"qwen4-35b-a3b","messages":[]})";
    failures += check(json_payload(lf_wrapped) == plain,
                      "LF-wrapped absolute-URI HTTP request did not expose its JSON payload");

    const std::string truncated = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n";
    failures += check(json_payload(truncated) == truncated,
                      "truncated HTTP wrapper should be returned unchanged");

    const std::string ordinary_multiline = "hello\nworld";
    failures += check(json_payload(ordinary_multiline) == ordinary_multiline,
                      "ordinary multiline body should be returned unchanged");

    const std::string headers_only = "Host: example\nContent-Type: text/plain\n\nbody";
    failures += check(json_payload(headers_only) == headers_only,
                      "header block without an HTTP request line should be returned unchanged");

    const std::string not_http = "GET /health\r\n\r\n{}";
    failures += check(json_payload(not_http) == not_http,
                      "request line without an HTTP/ version should be returned unchanged");

    return failures == 0 ? 0 : 1;
}

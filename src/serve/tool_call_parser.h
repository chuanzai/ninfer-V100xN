#pragma once

#include "serve/request.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::serve {

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// The Qwen tool syntax carries every top-level argument as untyped text between
// <parameter> tags. Only the request's own schema can tell a genuine literal
// (True/False/None, a number) from a string whose value happens to spell it.
// A parameter the schema lets admit a string keeps its raw text; any other
// declared parameter is decoded as JSON. Unknown parameters stay conservative
// and keep the historical string behaviour.
class ToolParameterEncodings {
public:
    void add(const ToolDefinition& tool);
    [[nodiscard]] bool admits_string(std::string_view tool, std::string_view parameter) const;

private:
    std::unordered_map<std::string, bool> admits_string_;
};

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolParameterEncodings& encodings = {});

// Incrementally publishes text that is provably outside a possible Qwen
// <tool_call> suffix. Finish against the parser's terminal content so quoted
// markers in prose and malformed markup are published without losing bytes.
class ToolCallStreamFilter {
public:
    std::string feed(std::string_view text);
    std::string finish(std::string_view final_content);

    [[nodiscard]] std::size_t emitted_bytes() const noexcept { return emitted_bytes_; }

private:
    std::string pending_;
    std::size_t emitted_bytes_ = 0;
    bool saw_tool_marker_      = false;
    bool finished_             = false;
};

} // namespace ninfer::serve

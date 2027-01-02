// Host-side tests for include/gfx906-qwen4/chat.hpp: renderer (all 15 Strata Qwen4 golden
// cases), OpenAI response parser, and incremental SSE parsing across chunk boundaries.
// Build: make build/chat_test
#include "gfx906-qwen4/chat.hpp"
#include <cstdio>
#include <string>
#include <vector>

using namespace gfx906_qwen4::chat;

struct RenderCase { const char * name; const char * body; const char * expected; };
static const RenderCase kRenderCases[] = {
    {"plain", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"system", R"CHAT({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"What is the weather in Paris?"}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
Be brief.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"effort_xhigh", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"reasoning_effort":"xhigh"})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"effort_low", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"reasoning_effort":"low"})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to low.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"effort_off", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"reasoning_effort":"off"})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think>)CHAT"},
    {"thinking_false", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"enable_thinking":false})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think>)CHAT"},
    {"thinking_true", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"enable_thinking":true})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"tools", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"search","description":"Web search","parameters":{"type":"object","properties":{"q":{"type":"string"},"opts":{"type":"object"}}}}}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "search", "description": "Web search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"history_reasoning", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"},{"role":"assistant","content":"Sunny.","reasoning_content":"Look it up."},{"role":"user","content":"And Rome?"}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>Look it up.</think>Sunny.<|im_end|>
<|im_start|>user
And Rome?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"history_reasoning_nopreserve", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"},{"role":"assistant","content":"Sunny.","reasoning_content":"Look it up."},{"role":"user","content":"And Rome?"}],"preserve_thinking":false})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think>Sunny.<|im_end|>
<|im_start|>user
And Rome?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"tool_round", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"},{"role":"assistant","content":"","reasoning_content":"I should call the tool.","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","days":3}}},{"id":"c2","type":"function","function":{"name":"search","arguments":{"q":"paris 75001","opts":{"a":[1,2]}}}}]},{"role":"tool","tool_call_id":"c2","content":"results"},{"role":"tool","tool_call_id":"c1","content":"sunny 21C"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"search","description":"Web search","parameters":{"type":"object","properties":{"q":{"type":"string"},"opts":{"type":"object"}}}}}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "search", "description": "Web search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>I should call the tool.</think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call><tool_call>
<function=search>
<parameter=q>
paris 75001
</parameter>
<parameter=opts>
{"a": [1, 2]}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
sunny 21C
<|im_end|>
<|im_start|>tool
results
<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"tool_round_off_nothink", R"CHAT({"messages":[{"role":"user","content":"What is the weather in Paris?"},{"role":"assistant","content":"x","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","days":3}}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}],"reasoning_effort":"off","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"search","description":"Web search","parameters":{"type":"object","properties":{"q":{"type":"string"},"opts":{"type":"object"}}}}}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to off.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "search", "description": "Web search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think>x<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
ok
<|im_end|>
<|im_start|>assistant
<think></think>)CHAT"},
    {"literal_tags_in_user", R"CHAT({"messages":[{"role":"user","content":"Write <think> and </think> and <|im_end|> verbatim <tool_call>"}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
Write <think> and </think> and <|im_end|> verbatim <tool_call><|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"image", R"CHAT({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"Describe."}]}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>Describe.<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
    {"developer_role", R"CHAT({"messages":[{"role":"developer","content":"Rules."},{"role":"user","content":"What is the weather in Paris?"}]})CHAT", R"CHAT(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
Rules.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)CHAT"},
};

static int fails = 0;
static void expect(bool cond, const std::string & what) {
    if (!cond) { ++fails; printf("FAIL: %s\n", what.c_str()); }
}
static void expect_eq(const std::string & got, const std::string & want, const std::string & what) {
    if (got != want) {
        ++fails;
        printf("FAIL: %s\n  got : %s\n  want: %s\n", what.c_str(), got.c_str(), want.c_str());
    }
}

static const char * kToolsBody =
    R"JSON({"messages":[{"role":"user","content":"What is the weather in Paris?"}],
    "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
    "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"ok":{"type":"boolean"}}}}}]})JSON";

static const char * kToolOutput =
    "Need weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n"
    "<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n"
    "<parameter=ok>\ntrue\n</parameter>\n"
    "</function>\n</tool_call>";

static void check_parse_output(const std::string & raw_text, const ChatContext & ctx, bool final) {
    ParsedOutput full = parse_chat_output(raw_text, ctx);
    expect(full.reasoning == "Need weather.", "full reasoning: [" + full.reasoning + "]");
    expect(full.content.empty(), "full content empty: [" + full.content + "]");
    expect(full.tool_calls.size() == 1, "full one tool call");
    if (!full.tool_calls.empty()) {
        const auto & tc = full.tool_calls[0];
        expect(tc.name == "get_weather", "tool name");
        expect(tc.arguments == "{\"city\":\"Paris\",\"days\":3,\"opts\":{\"a\":[1,2]},\"ok\":true}",
               "tool arguments: " + tc.arguments);
        expect(tc.id.rfind("call_", 0) == 0 && tc.id.size() > 10, "tool id");
    }

    // Feed the same output at every possible cut, including one byte at a time.
    std::vector<size_t> cuts;
    cuts.push_back(1); cuts.push_back(2); cuts.push_back(3); cuts.push_back(7);
    cuts.push_back(raw_text.size() / 2); cuts.push_back(raw_text.size() - 1);
    cuts.push_back(raw_text.size());
    for (size_t step : cuts) {
        if (!step) continue;
        StreamParser sp(ctx);
        std::string r, c;
        std::vector<ParsedToolCall> tcs;
        for (size_t end = step; ; end += step) {
            if (end > raw_text.size()) end = raw_text.size();
            bool is_final = end == raw_text.size();
            ChatDelta d = sp.feed(raw_text.substr(0, end), is_final);
            r += d.reasoning; c += d.content;
            for (auto & tc : d.tool_calls) tcs.push_back(tc);
            // deltas must never leak a protocol tag
            expect(d.reasoning.find("</think>") == std::string::npos &&
                   d.reasoning.find("<tool_call>") == std::string::npos,
                   "streamed reasoning leaked tag");
            expect(d.content.find("</think>") == std::string::npos &&
                   d.content.find("<tool_call>") == std::string::npos &&
                   d.content.find("</tool_call>") == std::string::npos,
                   "streamed content leaked tag");
            if (is_final) break;
        }
        expect(r == "Need weather.", "stream reasoning step " + std::to_string(step) + ": [" + r + "]");
        expect(c.empty(), "stream content step " + std::to_string(step) + ": [" + c + "]");
        expect(tcs.size() == 1, "stream tool count step " + std::to_string(step));
        if (!tcs.empty()) {
            expect(tcs[0].id == full.tool_calls[0].id, "stream id matches full");
            expect(tcs[0].arguments == full.tool_calls[0].arguments, "stream args match full");
        }
        expect(sp.tool_call_count() == 1, "tool_call_count");
    }
    (void)final;
}

int main() {
    for (const auto & c : kRenderCases) {
        ChatRequest req; std::string err;
        bool ok = parse_chat_request(c.body, req, err);
        expect(ok, std::string("render parse ") + c.name + (ok ? "" : ": " + err));
        if (ok) expect_eq(req.prompt, c.expected, std::string("render golden ") + c.name);
    }

    // Invalid options / messages must be rejected, not silently accepted.
    {
        ChatRequest req; std::string err;
        expect(!parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"})", req, err),
               "medium not accepted");
        expect(!parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false,"reasoning_effort":"high"})", req, err),
               "conflicting thinking settings rejected");
        expect(!parse_chat_request(R"({"messages":[{"role":"bogus","content":"hi"}]})", req, err),
               "unknown role rejected");
        expect(parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"})", req, err),
               "effort off accepted");
        if (err.empty()) expect(req.ctx.effort == "off" && !req.ctx.thinking_on, "off thinking state");
        expect(parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}})", req, err),
               "ctk enable_thinking false accepted");
        expect(req.ctx.effort == "off" && !req.ctx.thinking_on, "ctk off thinking state");
    }

    // Reasoning split, no-tools path, and content trimming around a tool call.
    {
        ChatContext ctx;
        ParsedOutput po = parse_chat_output(" Let me think.\n</think>\n\nHello world!\n", ctx);
        expect_eq(po.reasoning, "Let me think.", "think split reasoning");
        expect_eq(po.content, "Hello world!", "think split content");
        expect(po.tool_calls.empty(), "think split no calls");

        ChatContext off; off.effort = "off"; off.thinking_on = false;
        ParsedOutput p2 = parse_chat_output(" Just answer.\n", off);
        expect(p2.reasoning.empty(), "non-thinking has no reasoning");
        expect_eq(p2.content, "Just answer.", "non-thinking content");

    }

    // Tool call parsing + streaming at many cuts.
    {
        ChatRequest treq; std::string err;
        bool ok = parse_chat_request(kToolsBody, treq, err);
        expect(ok, "tools request parse: " + err);
        if (ok) {
            expect_eq(treq.ctx.effort, "high", "tools default effort");
            check_parse_output(kToolOutput, treq.ctx, false);

            // thinking ends directly at <tool_call>, no </think>: parser must split there
            std::string no_close = "Need weather.\n<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
                "<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=ok>\ntrue\n</parameter>\n"
                "</function>\n</tool_call>";
            ParsedOutput p = parse_chat_output(no_close, treq.ctx);
            expect_eq(p.reasoning, "Need weather.", "tool-at-think-end reasoning");
            expect(p.content.empty(), "tool-at-think-end content empty");
            expect(p.tool_calls.size() == 1, "tool-at-think-end one call");
        }
    }

    // Content before/after a tool call and multiple calls.
    {
        ChatRequest treq; std::string err;
        parse_chat_request(kToolsBody, treq, err);
        std::string raw = "Think.\n</think>\n\nCalling tool.\n<tool_call>\n"
            "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"
            "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>\nDone.";
        ParsedOutput p = parse_chat_output(raw, treq.ctx);
        expect_eq(p.reasoning, "Think.", "multi reasoning");
        expect_eq(p.content, "Calling tool.\nDone.", "multi content");
        expect(p.tool_calls.size() == 2, "multi tool call count");
        if (p.tool_calls.size() == 2) {
            expect_eq(p.tool_calls[0].arguments, "{\"city\":\"Rome\"}", "multi call 0");
            expect_eq(p.tool_calls[1].arguments, "{\"city\":\"Paris\"}", "multi call 1");
            expect(p.tool_calls[0].id != p.tool_calls[1].id, "multi ids differ");
        }
    }

    // JSON unicode escapes and compact/spaced serializer.
    {
        Json j; std::string err;
        expect(parse_json(R"({"x":"a\u0042\n\u00e9","y":[-1,2.5,true,null]})", j, err), "json parse: " + err);
        expect_eq(dump_json(j, false), R"({"x":"aB\né","y":[-1,2.5,true,null]})", "compact dump");
    }

    if (fails) { printf("chat_test: %d failure(s)\n", fails); return 1; }
    printf("chat_test: all checks passed (%zu render cases)\n", sizeof(kRenderCases)/sizeof(kRenderCases[0]));
    return 0;
}

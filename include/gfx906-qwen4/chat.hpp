// Qwen4-35B-A3B chat protocol (the pack's tokenizer/chat_template.jinja, tool calls and
// reasoning) for the OpenAI-compatible server.  Host-only, no HIP dependency: the server
// includes it, and tools/chat_test.cpp exercises it without loading the model.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace gfx906_qwen4 {
namespace chat {

// ------------------------------------------------------------------------------------ JSON
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0;
    std::string str;                 // string value, or the original number token
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    static Json make_null() { return Json(); }
    static Json make_bool(bool v) { Json j; j.type = Bool; j.b = v; return j; }
    static Json make_number(double v, const std::string & raw = std::string()) {
        Json j; j.type = Number; j.num = v; j.str = raw; return j;
    }
    static Json make_string(const std::string & v) {
        Json j; j.type = String; j.str = v; return j;
    }
    static Json make_array() { Json j; j.type = Array; return j; }
    static Json make_object() { Json j; j.type = Object; return j; }

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }
    const Json * get(const std::string & k) const {
        if (type != Object) return nullptr;
        for (const auto & kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    Json * get_mut(const std::string & k) {
        if (type != Object) return nullptr;
        for (auto & kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    void set(const std::string & k, Json v) {
        if (type != Object) { type = Object; obj.clear(); }
        for (auto & kv : obj) if (kv.first == k) { kv.second = std::move(v); return; }
        obj.emplace_back(k, std::move(v));
    }
};

inline void append_json_escaped(const std::string & s, std::string & o) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) {
                    o += "\\u00";
                    o.push_back(hex[c >> 4]);
                    o.push_back(hex[c & 15]);
                } else o.push_back((char)c);
        }
    }
}

// Python json.dumps(ensure_ascii=False) style: ", " and ": " when spaced, matching Jinja's
// `| tojson` output used by the pack's template.
inline void dump_json_to(const Json & j, std::string & o, bool spaced = true) {
    switch (j.type) {
        case Json::Null: o += "null"; break;
        case Json::Bool: o += j.b ? "true" : "false"; break;
        case Json::Number:
            if (!j.str.empty()) o += j.str;
            else {
                char buf[64];
                snprintf(buf, sizeof buf, "%.17g", j.num);
                o += buf;
            }
            break;
        case Json::String:
            o.push_back('"'); append_json_escaped(j.str, o); o.push_back('"');
            break;
        case Json::Array:
            o.push_back('[');
            for (size_t i = 0; i < j.arr.size(); ++i) {
                if (i) o += spaced ? ", " : ",";
                dump_json_to(j.arr[i], o, spaced);
            }
            o.push_back(']');
            break;
        case Json::Object:
            o.push_back('{');
            for (size_t i = 0; i < j.obj.size(); ++i) {
                if (i) o += spaced ? ", " : ",";
                o.push_back('"'); append_json_escaped(j.obj[i].first, o); o.push_back('"');
                o += spaced ? ": " : ":";
                dump_json_to(j.obj[i].second, o, spaced);
            }
            o.push_back('}');
            break;
    }
}
inline std::string dump_json(const Json & j, bool spaced = true) {
    std::string o; dump_json_to(j, o, spaced); return o;
}

struct JsonParser {
    const std::string & s;
    size_t p = 0;
    std::string err;
    explicit JsonParser(const std::string & text) : s(text) {}
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p; }
    bool parse(Json & out) {
        ws();
        if (!value(out)) return false;
        ws();
        if (p != s.size()) { err = "trailing data after JSON"; return false; }
        return true;
    }
    bool value(Json & out) {
        ws();
        if (p >= s.size()) { err = "unexpected end of JSON"; return false; }
        char c = s[p];
        if (c == '{') return object(out);
        if (c == '[') return array(out);
        if (c == '"') { out = Json::make_string(std::string()); return string(out.str, false); }
        if (c == 't') { if (s.compare(p, 4, "true") == 0) { p += 4; out = Json::make_bool(true); return true; } err = "bad token"; return false; }
        if (c == 'f') { if (s.compare(p, 5, "false") == 0) { p += 5; out = Json::make_bool(false); return true; } err = "bad token"; return false; }
        if (c == 'n') { if (s.compare(p, 4, "null") == 0) { p += 4; out = Json::make_null(); return true; } err = "bad token"; return false; }
        if (c == '-' || (c >= '0' && c <= '9')) return number(out);
        err = "unexpected character in JSON"; return false;
    }
    bool number(Json & out) {
        const size_t start = p;
        if (p < s.size() && s[p] == '-') ++p;
        if (p >= s.size() || !isdigit((unsigned char)s[p])) { err = "bad number"; return false; }
        if (s[p] == '0') ++p;
        else while (p < s.size() && isdigit((unsigned char)s[p])) ++p;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || !isdigit((unsigned char)s[p])) { err = "bad number"; return false; }
            while (p < s.size() && isdigit((unsigned char)s[p])) ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || !isdigit((unsigned char)s[p])) { err = "bad number"; return false; }
            while (p < s.size() && isdigit((unsigned char)s[p])) ++p;
        }
        const std::string raw = s.substr(start, p - start);
        out = Json::make_number(strtod(raw.c_str(), nullptr), raw);
        return true;
    }
    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char)cp);
        else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 63)));
            out.push_back((char)(0x80 | (cp & 63)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 63)));
            out.push_back((char)(0x80 | ((cp >> 6) & 63)));
            out.push_back((char)(0x80 | (cp & 63)));
        }
    }
    bool hex4(uint32_t & v) {
        if (p + 4 > s.size()) { err = "short \\u escape"; return false; }
        v = 0;
        for (int i = 0; i < 4; ++i) {
            char h = s[p++]; v <<= 4;
            if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
            else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
            else { err = "bad \\u escape"; return false; }
        }
        return true;
    }
    bool string(std::string & out, bool /*key*/) {
        if (p >= s.size() || s[p] != '"') { err = "expected string"; return false; }
        ++p;
        out.clear();
        while (p < s.size()) {
            unsigned char c = (unsigned char)s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) { err = "truncated escape"; return false; }
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t v; if (!hex4(v)) return false;
                        if (v >= 0xD800 && v <= 0xDBFF) {
                            if (p + 2 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                                p += 2;
                                uint32_t lo; if (!hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF)
                                    v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                                else { append_utf8(out, v); v = lo; }
                            }
                        }
                        append_utf8(out, v);
                        break;
                    }
                    default: err = "bad escape"; return false;
                }
            } else out.push_back((char)c);
        }
        err = "unterminated string"; return false;
    }
    bool array(Json & out) {
        ++p; out = Json::make_array();
        ws();
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        for (;;) {
            Json v;
            if (!value(v)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (p >= s.size()) { err = "unterminated array"; return false; }
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') { err = "expected , or ]"; return false; }
            ++p;
        }
    }
    bool object(Json & out) {
        ++p; out = Json::make_object();
        ws();
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        for (;;) {
            ws();
            std::string k;
            if (!string(k, true)) return false;
            ws();
            if (p >= s.size() || s[p] != ':') { err = "expected :"; return false; }
            ++p;
            Json v;
            if (!value(v)) return false;
            out.set(k, std::move(v));
            ws();
            if (p >= s.size()) { err = "unterminated object"; return false; }
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') { err = "expected , or }"; return false; }
            ++p;
        }
    }
};

inline bool parse_json(const std::string & text, Json & out, std::string & err) {
    err.clear();
    JsonParser p(text);
    if (!p.parse(out)) { err = p.err.empty() ? "bad JSON" : p.err; return false; }
    return true;
}

// ------------------------------------------------------------------------------------ template
struct ChatParamType {
    std::string name;
    std::string type;         // declared JSON type, or "" when the schema does not say
    bool string_only = false;
};
struct ChatToolSpec {
    std::string name;
    std::vector<ChatParamType> params;
    const ChatParamType * find(const std::string & p) const {
        for (const auto & x : params) if (x.name == p) return &x;
        return nullptr;
    }
};
struct ChatContext {
    std::string effort = "high";     // xhigh / high / low / off
    bool thinking_on = true;
    std::vector<ChatToolSpec> tools;
};
struct ChatRequest {
    std::string prompt;
    ChatContext ctx;
};

inline std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) ++a;
    while (b > a && isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}
inline void trim_ws_inplace(std::string & s) { s = trim_ws(s); }
inline bool is_space_char(char c) { return isspace((unsigned char)c) != 0; }

inline std::string content_to_text(const Json * content, bool reasoning, std::string & err) {
    if (!content || content->is_null()) return std::string();
    if (content->is_string()) return content->str;
    if (content->is_array()) {
        std::string o;
        for (const auto & item : content->arr) {
            if (item.is_string()) { o += item.str; continue; }
            if (!item.is_object()) { o += dump_json(item, true); continue; }
            const Json * type = item.get("type");
            std::string ty = (type && type->is_string()) ? type->str : std::string();
            if (!reasoning) {
                if (ty == "text") {
                    const Json * t = item.get("text");
                    if (t && t->is_string()) o += t->str;
                    else if (t && !t->is_null()) o += dump_json(*t, true);
                } else if (ty == "image" || ty == "image_url") {
                    o += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if (ty == "video" || ty == "video_url") {
                    o += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (ty == "audio" || ty == "audio_url") {
                    o += "<|audio_start|><|audio_pad|><|audio_end|>";
                } else {
                    err = "Unexpected content part type " + ty +
                          ". Supported types are text, image, image_url, video, video_url, audio and audio_url.";
                    return std::string();
                }
            } else {
                if (ty.empty() || ty == "text") {
                    const Json * t = item.get("text");
                    if (t && t->is_string()) o += t->str;
                    else if (t && !t->is_null()) o += dump_json(*t, true);
                } else o += dump_json(item, true);
            }
        }
        return o;
    }
    return dump_json(*content, true);
}

inline bool tool_to_display(const Json & tool, Json & out, std::string & err) {
    if (!tool.is_object()) { err = "Unexpected tool spec: expected a function schema dict."; return false; }
    const Json * ty = tool.get("type");
    const Json * fn = tool.get("function");
    if (ty && ty->is_string() && ty->str == "function" && fn) {
        out = tool; return true;
    }
    out = Json::make_object();
    out.set("type", Json::make_string("function"));
    if (fn) out.set("function", *fn);
    else out.set("function", tool);
    return true;
}

inline bool render_assistant_tool_calls(const Json & calls, std::string & out, std::string & err) {
    if (!calls.is_array()) { err = "tool_calls must be an array"; return false; }
    for (const auto & tc : calls.arr) {
        if (!tc.is_object()) { err = "tool_call must be an object"; return false; }
        const Json * f = tc.get("function");
        std::string name;
        const Json * args = nullptr;
        if (f && f->is_object()) {
            const Json * n = f->get("name");
            if (n && n->is_string()) name = n->str;
            args = f->get("arguments");
        } else {
            const Json * n = tc.get("name");
            if (n && n->is_string()) name = n->str;
            args = tc.get("arguments");
        }
        Json parsed_args;
        if (args && !args->is_null()) {
            if (args->is_string()) {
                const std::string a = trim_ws(args->str);
                if (!a.empty()) {
                    std::string perr;
                    if (!parse_json(a, parsed_args, perr) || !parsed_args.is_object()) {
                        err = "Unexpected argument types. Expected dict.";
                        return false;
                    }
                }
            } else if (args->is_object()) parsed_args = *args;
            else { err = "Unexpected argument types. Expected dict."; return false; }
        }
        out += "<tool_call>\n<function=" + name + ">\n";
        if (parsed_args.is_object()) {
            for (const auto & kv : parsed_args.obj) {
                out += "<parameter=" + kv.first + ">\n";
                if (kv.second.is_string()) out += kv.second.str;
                else out += dump_json(kv.second, true);
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
    return true;
}

inline bool render_chat_prompt(const Json & body, Json & messages, const Json * tools_arr,
                               ChatContext & ctx, std::string & prompt, std::string & err) {
    err.clear();
    // options: top-level, then chat_template_kwargs overrides
    const Json * ctk = body.get("chat_template_kwargs");
    if (ctk && ctk->is_null()) ctk = nullptr;
    if (ctk && !ctk->is_object()) { err = "chat_template_kwargs must be an object"; return false; }
    auto opt = [&](const char * key) -> const Json * {
        if (ctk) { const Json * v = ctk->get(key); if (v) return v; }
        return body.get(key);
    };
    bool enable_present = false, enable = true;
    if (const Json * v = opt("enable_thinking")) {
        if (!v->is_null()) {
            if (!v->is_bool()) { err = "Unexpected enable_thinking. Expected true, false or none."; return false; }
            enable_present = true; enable = v->b;
        }
    }
    std::string effort_arg;
    bool effort_present = false;
    if (const Json * v = opt("reasoning_effort")) {
        if (!v->is_null()) {
            if (!v->is_string()) { err = "Unexpected reasoning_effort. Expected a string."; return false; }
            std::string e = v->str;
            for (char & c : e) c = (char)tolower((unsigned char)c);
            if (!e.empty()) { effort_present = true; effort_arg = e; }
        }
    }
    bool preserve_thinking = true;
    if (const Json * v = opt("preserve_thinking")) {
        if (!v->is_null()) {
            if (!v->is_bool()) { err = "Unexpected preserve_thinking. Expected true, false or none."; return false; }
            preserve_thinking = v->b;
        }
    }
    if (effort_arg == "none") { enable_present = true; enable = false; effort_present = false; effort_arg.clear(); }
    if (effort_present && effort_arg != "off" && effort_arg != "low" &&
        effort_arg != "high" && effort_arg != "xhigh") {
        err = "Unexpected reasoning_effort '" + effort_arg +
              "'. Supported efforts are xhigh, high, low and off.";
        return false;
    }
    if (enable_present) {
        if (!enable) {
            if (effort_present && effort_arg != "off") {
                err = "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + effort_arg + ".";
                return false;
            }
            ctx.effort = "off";
        } else {
            if (effort_present && effort_arg == "off") {
                err = "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.";
                return false;
            }
            ctx.effort = effort_present ? effort_arg : "high";
        }
    } else {
        ctx.effort = effort_present ? effort_arg : "high";
    }
    ctx.thinking_on = ctx.effort != "off";

    // tools: parse declarations and the render form
    std::string tools_render;
    if (tools_arr && !tools_arr->is_null()) {
        if (!tools_arr->is_array()) { err = "tools must be an array"; return false; }
        if (!tools_arr->arr.empty()) {
            tools_render = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const auto & tool : tools_arr->arr) {
                Json disp;
                if (!tool_to_display(tool, disp, err)) return false;
                tools_render += dump_json(disp, true);
                tools_render += "\n";
                // build a tool spec for response coercion
                const Json * f = disp.get("function");
                if (f && f->is_object()) {
                    const Json * n = f->get("name");
                    if (n && n->is_string()) {
                        ChatToolSpec ts;
                        ts.name = n->str;
                        const Json * params = f->get("parameters");
                        if (params && params->is_object()) {
                            const Json * props = params->get("properties");
                            if (props && props->is_object()) {
                                for (const auto & pr : props->obj) {
                                    if (!pr.second.is_object()) continue;
                                    ChatParamType pt; pt.name = pr.first;
                                    const Json * t = pr.second.get("type");
                                    if (t && t->is_string()) pt.type = t->str;
                                    else if (t && t->is_array()) {
                                        for (const auto & tt : t->arr)
                                            if (tt.is_string()) {
                                                if (pt.type.empty()) pt.type = tt.str;
                                                else if (pt.type != tt.str && tt.str != "null") {
                                                    pt.type.clear(); // union of non-null types: try JSON unless all string
                                                    break;
                                                }
                                            }
                                        if (pt.type == "null") pt.type.clear();
                                        bool all_str = !t->arr.empty();
                                        for (const auto & tt : t->arr)
                                            if (!tt.is_string() || tt.str != "string") all_str = false;
                                        if (all_str) pt.type = "string";
                                    }
                                    pt.string_only = (pt.type == "string");
                                    ts.params.push_back(pt);
                                }
                            }
                        }
                        ctx.tools.push_back(std::move(ts));
                    }
                }
            }
            tools_render += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                           "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                           "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
    }

    if (!messages.is_array()) { err = "messages must be an array"; return false; }
    if (messages.arr.empty()) { err = "messages must not be empty"; return false; }

    // Jinja's text-only tool-result ordering: pending tool messages are sorted by the call order
    // of the preceding assistant's tool_calls when every explicit tool_call_id resolves.
    std::vector<Json> ordered;
    struct Pending { long position = -1; Json msg; };
    std::vector<Pending> pending;
    std::vector<std::string> call_ids;
    bool unresolved = false;
    auto flush_pending = [&]() {
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const Pending & a, const Pending & b) { return a.position < b.position; });
        }
        for (auto & e : pending) ordered.push_back(std::move(e.msg));
        pending.clear();
        unresolved = false;
    };
    for (const auto & raw_msg : messages.arr) {
        if (!raw_msg.is_object()) { err = "message must be an object"; return false; }
        const Json * rv = raw_msg.get("role");
        std::string role = (rv && rv->is_string()) ? rv->str : "user";
        if (role == "tool") {
            bool text_only = true;
            const Json * content = raw_msg.get("content");
            if (content && !content->is_null()) {
                if (content->is_string()) {}
                else if (content->is_array()) {
                    for (const auto & part : content->arr) {
                        if (part.is_string()) continue;
                        if (part.is_object()) {
                            const Json * pt = part.get("type");
                            if (pt && pt->is_string() && pt->str == "text") continue;
                        }
                        text_only = false; break;
                    }
                } else text_only = false;
            }
            const Json * cidv = raw_msg.get("tool_call_id");
            long pos = -1;
            if (text_only && cidv && cidv->is_string()) {
                for (size_t i = 0; i < call_ids.size(); ++i)
                    if (call_ids[i] == cidv->str) { pos = (long)i; break; }
            }
            if (!text_only || pos < 0) unresolved = true;
            pending.push_back(Pending{pos, raw_msg});
        } else {
            flush_pending();
            if (role == "assistant") {
                call_ids.clear();
                const Json * tcs = raw_msg.get("tool_calls");
                if (tcs && tcs->is_array()) {
                    for (const auto & tc : tcs->arr) {
                        if (!tc.is_object()) continue;
                        const Json * id = tc.get("id");
                        if (id && id->is_string()) call_ids.push_back(id->str);
                        else if (id && id->is_number()) call_ids.push_back(id->str);
                    }
                }
            }
            ordered.push_back(raw_msg);
        }
    }
    flush_pending();

    long last_user = -1;
    if (!preserve_thinking) {
        for (size_t i = 0; i < ordered.size(); ++i) {
            const Json * rv = ordered[i].get("role");
            if (rv && rv->is_string() && rv->str == "user") last_user = (long)i;
        }
    }

    prompt.clear();
    prompt += "<|im_start|>system\nReasoning effort is set to " + ctx.effort + ".";
    if (!tools_render.empty()) { prompt += "\n\n"; prompt += tools_render; }
    prompt += "<|im_end|>\n";

    for (size_t i = 0; i < ordered.size(); ++i) {
        const Json & msg = ordered[i];
        const Json * rv = msg.get("role");
        std::string role = (rv && rv->is_string()) ? rv->str : "user";
        if (role == "developer") role = "system";
        if (role == "system" || role == "user") {
            std::string content = content_to_text(msg.get("content"), false, err);
            if (!err.empty()) return false;
            prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve_thinking && (long)i < last_user) reasoning.clear();
            else {
                const Json * rc = msg.get("reasoning_content");
                const Json * rr = rc ? rc : msg.get("reasoning");
                reasoning = content_to_text(rr, true, err);
                if (!err.empty()) return false;
                trim_ws_inplace(reasoning);
            }
            std::string content = content_to_text(msg.get("content"), false, err);
            if (!err.empty()) return false;
            trim_ws_inplace(content);
            prompt += "<|im_start|>assistant\n<think>";
            if (ctx.effort == "off" && reasoning.empty()) prompt += "</think>";
            else prompt += reasoning + "</think>";
            prompt += content;
            const Json * tcs = msg.get("tool_calls");
            if (tcs && !tcs->is_null()) {
                if (!render_assistant_tool_calls(*tcs, prompt, err)) return false;
            }
            prompt += "<|im_end|>\n";
        } else if (role == "tool") {
            std::string content = content_to_text(msg.get("content"), false, err);
            if (!err.empty()) return false;
            prompt += "<|im_start|>tool\n" + content + "\n<|im_end|>\n";
        } else {
            err = "Unexpected message role " + role +
                  ". Supported roles are system, developer, user, assistant and tool.";
            return false;
        }
    }
    prompt += "<|im_start|>assistant\n<think>";
    if (ctx.effort == "off") prompt += "</think>";
    return true;
}

inline bool parse_chat_request(const std::string & body, ChatRequest & out, std::string & err) {
    err.clear();
    Json root;
    if (!parse_json(body, root, err)) return false;
    if (!root.is_object()) { err = "request body must be a JSON object"; return false; }
    Json * messages = root.get_mut("messages");
    if (!messages) { err = "missing messages"; return false; }
    const Json * tools = root.get("tools");
    out.ctx = ChatContext();
    if (!render_chat_prompt(root, *messages, tools, out.ctx, out.prompt, err)) return false;
    return true;
}

// ------------------------------------------------------------------------------------ output parser
struct ParsedToolCall {
    std::string id, name, arguments; // arguments is the JSON string OpenAI expects
    Json args;
};
struct ParsedOutput {
    std::string reasoning, content;
    std::vector<ParsedToolCall> tool_calls;
};
struct ChatDelta {
    std::string reasoning, content;
    std::vector<ParsedToolCall> tool_calls;
};

inline uint64_t fnv1a(const std::string & s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
inline std::string make_tool_call_id(int index, const std::string & name, const std::string & args) {
    char buf[48];
    uint64_t h = fnv1a(name + "\x1f" + args + "\x1f" + std::to_string(index));
    snprintf(buf, sizeof buf, "call_%016llx%08x", (unsigned long long)h,
             (unsigned)((h >> 32) ^ (unsigned)index));
    return buf;
}

inline bool parse_tool_call_block(const std::string & block, const ChatContext & ctx,
                                  ParsedToolCall & call, std::string & err) {
    err.clear();
    const size_t ot = block.find("<tool_call>");
    const size_t ct = block.rfind("</tool_call>");
    if (ot == std::string::npos || ct == std::string::npos || ct < ot) {
        err = "malformed tool_call block"; return false;
    }
    std::string body = block.substr(ot + 11, ct - (ot + 11));
    size_t p = 0;
    while (p < body.size() && isspace((unsigned char)body[p])) ++p;
    if (body.compare(p, 10, "<function=") != 0) { err = "missing <function= in tool_call"; return false; }
    p += 10;
    size_t gt = body.find('>', p);
    if (gt == std::string::npos) { err = "missing > after function name"; return false; }
    call.name = trim_ws(body.substr(p, gt - p));
    if (call.name.empty()) { err = "empty function name"; return false; }
    p = gt + 1;
    size_t fn_end = body.find("</function>", p);
    if (fn_end == std::string::npos) fn_end = body.size();
    std::string args_body = body.substr(p, fn_end - p);
    Json args = Json::make_object();
    const ChatToolSpec * spec = nullptr;
    for (const auto & t : ctx.tools) if (t.name == call.name) { spec = &t; break; }
    size_t q = 0;
    while (true) {
        size_t op = args_body.find("<parameter=", q);
        if (op == std::string::npos) break;
        size_t og = args_body.find('>', op + 11);
        if (og == std::string::npos) { err = "missing > in parameter"; return false; }
        std::string pname = trim_ws(args_body.substr(op + 11, og - (op + 11)));
        size_t vs = og + 1;
        if (vs < args_body.size() && args_body[vs] == '\r') ++vs;
        if (vs < args_body.size() && args_body[vs] == '\n') ++vs;
        size_t pe = args_body.find("</parameter>", vs);
        if (pe == std::string::npos) { err = "missing </parameter>"; return false; }
        std::string val = args_body.substr(vs, pe - vs);
        if (!val.empty() && val[val.size() - 1] == '\n') val.pop_back();
        if (!val.empty() && val[val.size() - 1] == '\r') val.pop_back();
        q = pe + 12;
        Json jv;
        const ChatParamType * pt = spec ? spec->find(pname) : nullptr;
        bool string_only = pt && pt->string_only;
        if (string_only) {
            jv = Json::make_string(val);
        } else {
            std::string perr;
            if (!val.empty() && parse_json(val, jv, perr)) {
                // parsed value; if the tool declared a specific scalar type keep it as-is
                if (pt && pt->type == "boolean" && !jv.is_bool()) jv = Json::make_string(val);
            } else {
                std::string tr = trim_ws(val);
                std::string low = tr;
                for (char & c : low) c = (char)tolower((unsigned char)c);
                if (pt && pt->type == "boolean" && (low == "true" || low == "false"))
                    jv = Json::make_bool(low == "true");
                else jv = Json::make_string(val);
            }
        }
        args.set(pname, std::move(jv));
    }
    call.args = args;
    call.arguments = dump_json(args, false);
    return true;
}

// Incremental parser for generated text. feed(raw, final) is called with the cumulative
// decoded text; it returns only newly stable deltas. Reasoning is split out from content
// and complete <tool_call> blocks are converted into OpenAI tool calls.
class StreamParser {
public:
    explicit StreamParser(const ChatContext & ctx) : ctx_(ctx), thinking_on_(ctx.thinking_on) {
        if (!thinking_on_) { phase_ = Content; content_pos_ = 0; }
    }

    ChatDelta feed(const std::string & raw, bool final) {
        ChatDelta d;
        if (raw.size() > last_raw_size_) last_raw_size_ = raw.size();
        if (phase_ == Think) process_think(raw, final, d);
        if (phase_ == Content) process_content(raw, final, d);
        return d;
    }
    int tool_call_count() const { return next_tool_; }
    size_t raw_size() const { return last_raw_size_; }

private:
    enum Phase { Think, Content };
    ChatContext ctx_;
    bool thinking_on_ = true;
    Phase phase_ = Think;

    std::string pending_r_, pending_c_;
    bool r_started_ = false, c_started_ = false;
    size_t think_pos_ = 0;
    size_t content_pos_ = 0;
    int next_tool_ = 0;
    size_t last_raw_size_ = 0;

    static bool is_ws(const std::string & s, size_t i) { return is_space_char(s[i]); }
    // trim leading ws if not started, emit up to the last non-ws, keep trailing ws
    void emit_pending(std::string & pending, bool & started, std::string & out, bool final) {
        if (!started) {
            size_t a = 0;
            while (a < pending.size() && is_ws(pending, a)) ++a;
            if (a == pending.size()) { pending.clear(); return; }
            pending.erase(0, a);
            started = true;
        }
        size_t last = pending.size();
        while (last > 0 && is_ws(pending, last - 1)) --last;
        if (last > 0) {
            out.append(pending, 0, last);
            pending.erase(0, last);
        }
        if (final) pending.clear();
    }

    void process_think(const std::string & raw, bool final, ChatDelta & d) {
        const std::string end_think = "</think>";
        const std::string tool_tag = "<tool_call>";
        size_t close = std::string::npos, close_len = 0;
        bool close_tool = false;
        size_t p1 = raw.find(end_think, think_pos_);
        size_t p2 = raw.find(tool_tag, think_pos_);
        if (p1 != std::string::npos && (p2 == std::string::npos || p1 <= p2)) {
            close = p1; close_len = end_think.size();
        } else if (p2 != std::string::npos) {
            close = p2; close_len = tool_tag.size(); close_tool = true;
        }
        size_t avail = raw.size();
        if (close == std::string::npos) {
            // hold a partial closing tag suffix
            for (const std::string & tag : {end_think, tool_tag}) {
                size_t span = raw.size() - think_pos_;
                size_t maxk = std::min(tag.size() - 1, span);
                for (size_t k = maxk; k > 0; --k) {
                    if (raw.compare(raw.size() - k, k, tag, 0, k) == 0) {
                        avail = std::min(avail, raw.size() - k);
                        break;
                    }
                }
            }
            if (avail < think_pos_) avail = think_pos_;
        } else {
            avail = close;
        }
        if (avail > think_pos_) {
            pending_r_.append(raw, think_pos_, avail - think_pos_);
            think_pos_ = avail;
        }
        emit_pending(pending_r_, r_started_, d.reasoning, final && close == std::string::npos);
        if (close != std::string::npos) {
            pending_r_.clear();
            phase_ = Content;
            content_pos_ = close_tool ? close : close + close_len;
            pending_c_.clear();
            c_started_ = false;
        } else if (final) {
            pending_r_.clear();
        }
    }

    void process_content(const std::string & raw, bool final, ChatDelta & d) {
        const std::string tool_tag = "<tool_call>";
        const std::string tool_end = "</tool_call>";
        while (content_pos_ <= raw.size()) {
            size_t tag = raw.find(tool_tag, content_pos_);
            size_t text_end = raw.size();
            if (tag != std::string::npos) text_end = tag;
            else if (!final) {
                size_t span = raw.size() - content_pos_;
                size_t maxk = std::min(tool_tag.size() - 1, span);
                for (size_t k = maxk; k > 0; --k) {
                    if (raw.compare(raw.size() - k, k, tool_tag, 0, k) == 0) {
                        text_end = raw.size() - k; break;
                    }
                }
            }
            if (text_end > content_pos_) {
                pending_c_.append(raw, content_pos_, text_end - content_pos_);
                content_pos_ = text_end;
                emit_pending(pending_c_, c_started_, d.content, final && tag == std::string::npos);
            }
            if (tag == std::string::npos) break;
            // content_pos_ is at <tool_call>; wait for the complete block
            size_t end = raw.find(tool_end, tag + tool_tag.size());
            if (end == std::string::npos) {
                if (final) {
                    // incomplete call at end of generation: keep it as content
                    pending_c_.append(raw, content_pos_, std::string::npos);
                    content_pos_ = raw.size();
                    emit_pending(pending_c_, c_started_, d.content, true);
                }
                break;
            }
            size_t block_end = end + tool_end.size();
            std::string block = raw.substr(tag, block_end - tag);
            ParsedToolCall call;
            std::string perr;
            if (parse_tool_call_block(block, ctx_, call, perr)) {
                pending_c_.clear(); // trim whitespace before the call
                call.id = make_tool_call_id(next_tool_, call.name, call.arguments);
                ++next_tool_;
                d.tool_calls.push_back(std::move(call));
                content_pos_ = block_end;
                continue;
            }
            // malformed block: emit it as ordinary content
            pending_c_.append(raw, tag, block_end - tag);
            content_pos_ = block_end;
            emit_pending(pending_c_, c_started_, d.content, final && content_pos_ >= raw.size());
        }
        if (final && phase_ == Content) {
            emit_pending(pending_c_, c_started_, d.content, true);
            pending_c_.clear();
        }
    }
};

inline ParsedOutput parse_chat_output(const std::string & raw, const ChatContext & ctx) {
    StreamParser sp(ctx);
    ChatDelta d = sp.feed(raw, true);
    ParsedOutput out;
    out.reasoning = std::move(d.reasoning);
    out.content = std::move(d.content);
    out.tool_calls = std::move(d.tool_calls);
    return out;
}

// Qwen4 stop ids: <|im_end|> and <|endoftext|> (qwen4_dialect.py EOS_IDS).
inline bool is_stop_token(int32_t id) { return id == 248046 || id == 248044; }

} // namespace chat
} // namespace gfx906_qwen4

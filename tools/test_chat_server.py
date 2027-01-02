#!/usr/bin/env python3
"""Live OpenAI-surface checks for the native gfx906 Qwen4 server.

Runs against an already-running server (GFX906_SERVER_URL, default
http://127.0.0.1:8080).  It exercises the chat template, reasoning split,
tool-call parsing (non-streaming and SSE), a tool-result round trip and the
error path for an unsupported reasoning effort.  No model is launched here.
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("GFX906_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
URL = BASE + "/v1/chat/completions"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}]
TOOL_PROMPT = ("Use the get_weather tool to check the weather in Paris for 3 days. "
               "Call the tool now; do not answer in prose.")


def post(body, stream=False):
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            if not stream:
                return r.status, json.loads(r.read())
            frames = []
            for line in r:
                line = line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                frames.append(json.loads(payload))
            return r.status, frames
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)


def stream_summary(frames, job_id=None):
    content, reasoning = "", ""
    calls = {}
    finish = None
    for f in frames:
        if job_id is not None:
            check(f.get("id") == job_id, "stream ids differ: %r vs %r" % (f.get("id"), job_id))
        ch = f["choices"][0]
        delta = ch.get("delta") or {}
        if delta.get("content"):
            content += delta["content"]
        if delta.get("reasoning_content"):
            reasoning += delta["reasoning_content"]
        for tc in delta.get("tool_calls") or []:
            idx = tc.get("index", 0)
            cur = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc.get("id"):
                cur["id"] = tc["id"]
            fn = tc.get("function") or {}
            cur["name"] += fn.get("name") or ""
            cur["arguments"] += fn.get("arguments") or ""
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    return content, reasoning, calls, finish


def main():
    # 1. Non-thinking plain completion: EOS becomes finish_reason "stop".
    st, r = post({"model": "qwen4", "messages": [{"role": "user", "content": "Reply with exactly: hello"}],
                  "max_tokens": 16, "temperature": 0, "reasoning_effort": "off"})
    check(st == 200, "simple status %r" % st)
    ch = r["choices"][0]
    check(ch["message"]["role"] == "assistant", "simple role")
    check(ch["message"].get("content", "").strip().lower() == "hello", "simple content: %r" % ch["message"])
    check(ch["finish_reason"] == "stop", "simple finish: %r" % ch["finish_reason"])
    check("usage" in r and r["usage"]["completion_tokens"] >= 1, "simple usage")

    # 2. Thinking is split into reasoning_content; streaming uses delta.reasoning_content.
    think_req = {"model": "qwen4", "messages": [
        {"role": "user", "content": "What is 17*23? Think briefly, then answer."}],
        "max_tokens": 128, "temperature": 0}
    st, r = post(think_req)
    check(st == 200, "reasoning status %r" % st)
    msg = r["choices"][0]["message"]
    check(bool(msg.get("reasoning_content")), "reasoning_content missing: %r" % msg)
    check("</think>" not in msg["reasoning_content"] and "<tool_call>" not in msg["reasoning_content"],
          "reasoning leaked tag")
    check(bool(msg.get("content")), "reasoning content missing: %r" % msg)
    check("</think>" not in msg["content"], "content contains </think>")
    st, frames = post(dict(think_req, stream=True), stream=True)
    check(st == 200, "reasoning stream status %r" % st)
    content, reasoning, calls, finish = stream_summary(frames)
    check(bool(reasoning) and not calls, "stream reasoning missing")
    check("</think>" not in reasoning and "</think>" not in content, "stream reasoning leaked tag")
    check(finish in ("stop", "length"), "stream reasoning finish %r" % finish)

    # 3. Tool calling, non-streaming.
    tool_req = {"model": "qwen4", "messages": [{"role": "user", "content": TOOL_PROMPT}],
                "tools": TOOLS, "tool_choice": "auto", "max_tokens": 128,
                "temperature": 0, "reasoning_effort": "off"}
    st, r = post(tool_req)
    check(st == 200, "tool status %r" % st)
    ch = r["choices"][0]
    msg = ch["message"]
    check(ch["finish_reason"] == "tool_calls", "tool finish %r" % ch["finish_reason"])
    check(len(msg.get("tool_calls") or []) == 1, "tool_calls missing: %r" % msg)
    tc = msg["tool_calls"][0]
    check(tc["type"] == "function" and tc["function"]["name"] == "get_weather", "tool name: %r" % tc)
    args = json.loads(tc["function"]["arguments"])
    check(args.get("city") == "Paris" and args.get("days") == 3, "tool args: %r" % args)
    check(bool(tc.get("id")), "tool id missing")

    # 4. Tool calling over SSE: one delta carries the complete call, finish "tool_calls".
    st, frames = post(dict(tool_req, stream=True), stream=True)
    check(st == 200, "tool stream status %r" % st)
    content, reasoning, calls, finish = stream_summary(frames)
    check(finish == "tool_calls", "tool stream finish %r" % finish)
    check(len(calls) == 1, "tool stream calls %r" % calls)
    call = calls[0]
    check(call["name"] == "get_weather", "tool stream name %r" % call)
    args = json.loads(call["arguments"])
    check(args.get("city") == "Paris" and args.get("days") == 3, "tool stream args %r" % args)
    check(bool(call["id"]), "tool stream id missing")

    # 5. Tool-result round trip (assistant tool_calls + role=tool) -> final text answer.
    round_req = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "Use the get_weather tool to check the weather in Paris for 3 days."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_abc", "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps(args, separators=(",", ":"))}}]},
            {"role": "tool", "tool_call_id": "call_abc", "content": "Paris: sunny, 21C, light wind"},
        ],
        "tools": TOOLS, "max_tokens": 64, "temperature": 0, "reasoning_effort": "off",
    }
    st, r = post(round_req)
    check(st == 200, "tool round status %r" % st)
    ch = r["choices"][0]
    check(ch["finish_reason"] == "stop" and not (ch["message"].get("tool_calls") or []),
          "tool round finish %r" % ch)
    check("21" in ch["message"].get("content", "") or "sunny" in ch["message"].get("content", "").lower(),
          "tool round content %r" % ch["message"])

    # 6. Unsupported reasoning_effort is rejected by the template semantics.
    st, r = post({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"})
    check(st == 400, "medium effort status %r" % st)

    print("test_chat_server: all checks passed (server %s)" % BASE)


if __name__ == "__main__":
    main()

"""Stage 2: the Backend contract. Each backend against a recorded stream from a local fake server: what goes on
the wire (think switch, num_ctx, tools, images, schema) and what comes back (text, thinking, tool calls, usage)."""
import http.server
import json
import threading

import pytest

import app

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32


class Fake:
    """A local HTTP server: replies[path] = list of (status, body bytes) served in turn; requests are recorded."""

    def __init__(self):
        self.replies: dict[str, list] = {}
        self.seen: list[tuple[str, dict, dict]] = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                path = self.path.split("?")[0]
                outer.seen.append((path, body, dict(self.headers)))
                queue = outer.replies.get(path) or [(404, b'{"error": "no route"}')]
                status, data = queue.pop(0) if len(queue) > 1 else queue[0]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def _lines(*objs):
    return "\n".join(json.dumps(o) for o in objs).encode() + b"\n"


def _sse(*objs):
    return "".join(f"data: {json.dumps(o)}\n\n" for o in objs).encode() + b"data: [DONE]\n\n"


def _collect(it):
    out = {"content": "", "thinking": "", "calls": [], "done": None}
    for d in it:
        if d.kind == "content":
            out["content"] += d.text
        elif d.kind == "thinking":
            out["thinking"] += d.text
        elif d.kind == "tool_calls":
            out["calls"] = d.tool_calls
        elif d.kind == "done":
            out["done"] = d
    return out


TOOLS = [{"name": "search", "description": "Search the manuals.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]
MSGS = [{"role": "system", "content": "You are a repair assistant."},
        {"role": "user", "content": "Caliper torque?", "images": [PNG]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "search", "arguments": {"query": "caliper"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "[1] (Brakes.pdf, p.40) 35 Nm", "images": [PNG]}]


def test_ollama_stream_thinking_tools_and_timings(fake):
    fake.replies["/api/chat"] = [(200, _lines(
        {"message": {"role": "assistant", "thinking": "Look it up."}, "done": False},
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "search", "arguments": {"query": "caliper bolt"}}}]}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 120, "eval_count": 30,
         "prompt_eval_duration": 1_000_000_000, "eval_duration": 2_000_000_000, "load_duration": 500_000_000}))]
    b = app.OllamaBackend(fake.url, num_ctx=16384)
    got = _collect(b.chat("qwen3:8b", MSGS, TOOLS, think=True, fmt=None, options={"temperature": 0}))
    assert got["thinking"] == "Look it up."
    assert got["calls"] == [{"id": "call_1", "name": "search", "arguments": {"query": "caliper bolt"}}]
    d = got["done"]
    assert d.usage == {"tokens_in": 120, "tokens_out": 30}
    assert d.timings["gen_tps"] == 15 and d.timings["prompt_tps"] == 120 and d.timings["load_s"] == 0.5
    _, body, _ = fake.seen[0]
    assert body["think"] is True and body["keep_alive"] == -1
    assert body["options"] == {"num_ctx": 16384, "temperature": 0}
    assert body["tools"][0]["function"]["name"] == "search"
    assert body["messages"][1]["images"] and body["messages"][3]["role"] == "tool"
    assert body["messages"][3]["tool_name"] == "search" and body["messages"][3]["images"]
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"query": "caliper"}


def test_ollama_think_off_schema_and_no_think_model(fake):
    fake.replies["/api/chat"] = [
        (400, b'{"error": "\\"gemma3\\" does not support thinking"}'),
        (200, _lines({"message": {"content": '{"kind": "look"}'}, "done": False}, {"done": True}))]
    b = app.OllamaBackend(fake.url)
    got = _collect(b.chat("gemma3", [{"role": "user", "content": "x"}], None, think=False, fmt={"type": "object"}))
    assert got["content"] == '{"kind": "look"}'
    first, second = fake.seen[0][1], fake.seen[1][1]
    assert first["think"] is False and "think" not in second and second["format"] == {"type": "object"}


def test_ollama_retries_then_raises(fake):
    fake.replies["/api/chat"] = [(503, b'{"error": "busy"}')]
    slept = []
    b = app.OllamaBackend(fake.url, sleep=slept.append)
    with pytest.raises(app.BackendError, match="busy"):
        list(b.chat("m", [{"role": "user", "content": "x"}]))
    assert slept == [1, 2, 4] and len(fake.seen) == 4
    fake.replies["/api/chat"] = [(404, b'{"error": "model not found"}')]
    with pytest.raises(app.BackendError) as ei:
        list(b.chat("m", [{"role": "user", "content": "x"}]))
    assert ei.value.status_code == 404 and len(fake.seen) == 5  # no retry on a 404


def test_openai_stream_tool_call_pieces_and_images(fake):
    fake.replies["/v1/chat/completions"] = [(200, _sse(
        {"choices": [{"delta": {"content": "Checking. "}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "search", "arguments": '{"que'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'ry": "pads"}'}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 9}}))]
    b = app.OpenAIBackend("sk-test", fake.url)
    got = _collect(b.chat("gpt-5-mini", MSGS, TOOLS, think=True, fmt=None))
    assert got["content"] == "Checking. " and got["calls"] == [{"id": "t1", "name": "search", "arguments": {"query": "pads"}}]
    assert got["done"].usage == {"tokens_in": 50, "tokens_out": 9}
    _, body, headers = fake.seen[0]
    assert headers["Authorization"] == "Bearer sk-test" and body["reasoning_effort"] == "high"
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]  # tool images follow in a user message
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert json.loads(body["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"query": "caliper"}


def test_anthropic_thinking_tool_use_and_replay(fake):
    fake.replies["/v1/messages"] = [(200, _sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 77}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Need the page."}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig=="}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu1", "name": "search", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"query": '}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"rotor"}'}},
        {"type": "message_delta", "usage": {"output_tokens": 21}}))]
    b = app.AnthropicBackend("sk-ant", fake.url)
    got = _collect(b.chat("claude-x", MSGS, TOOLS, think=True))
    assert got["thinking"] == "Need the page." and got["calls"][0] == {"id": "tu1", "name": "search", "arguments": {"query": "rotor"}}
    replay = got["done"].replay["anthropic"]
    assert replay[0] == {"type": "thinking", "thinking": "Need the page.", "signature": "sig=="}
    _, body, headers = fake.seen[0]
    assert headers["x-api-key"] == "sk-ant" and body["thinking"]["type"] == "enabled"
    assert body["system"] == "You are a repair assistant."
    assert body["messages"][1]["content"][0]["type"] == "tool_use"  # the system message is separate
    tr = body["messages"][2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "c1" and tr["content"][1]["type"] == "image"
    # the next turn sends the signed thinking block back verbatim
    nxt = MSGS + [{"role": "assistant", "content": "", "tool_calls": got["calls"], "replay": got["done"].replay}]
    _, msgs = b._messages(nxt)
    assert msgs[-1]["content"][0]["signature"] == "sig=="


def test_gemini_function_call_signature_and_schema(fake):
    path = "/v1beta/models/gemini-x:streamGenerateContent"
    fake.replies[path] = [(200, _sse(
        {"candidates": [{"content": {"parts": [{"text": "thinking…", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"functionCall": {"name": "search", "args": {"query": "hub"}},
                                                "thoughtSignature": "abc"}]}}],
         "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 5, "thoughtsTokenCount": 3}}))]
    b = app.GeminiBackend("AIza-test", fake.url)
    got = _collect(b.chat("gemini-x", MSGS, TOOLS, think=True, fmt={"type": "object"}))
    assert got["thinking"] == "thinking…" and got["calls"][0]["arguments"] == {"query": "hub"}
    assert got["done"].usage == {"tokens_in": 40, "tokens_out": 8}
    assert got["done"].replay["gemini"] == [{"functionCall": {"name": "search", "args": {"query": "hub"}},
                                             "thoughtSignature": "abc"}]
    _, body, headers = fake.seen[0]
    assert headers["x-goog-api-key"] == "AIza-test"
    assert body["generationConfig"]["responseSchema"] == {"type": "object"}
    assert body["systemInstruction"]["parts"][0]["text"] == "You are a repair assistant."
    assert body["contents"][1]["parts"][0]["functionCall"]["name"] == "search"
    assert body["contents"][2]["parts"][0]["functionResponse"]["name"] == "search"
    assert "inlineData" in body["contents"][2]["parts"][1]


def test_chat_model_complete_and_log(fake, monkeypatch):
    fake.replies["/api/chat"] = [(200, _lines({"message": {"content": "35 Nm"}, "done": False},
                                              {"done": True, "eval_count": 3}))]
    recs = []
    monkeypatch.setattr(app.TELEMETRY, "on", lambda stream, lvl="info": True)
    monkeypatch.setattr(app.TELEMETRY, "model", lambda cat, msg, lvl="info", **d: recs.append((msg, d)))
    m = app.ChatModel(app.OllamaBackend(fake.url), "qwen3:8b", role="thorough", think=False)
    assert m.complete("Torque?") == "35 Nm"
    msg, d = recs[0]
    assert msg.startswith("qwen3:8b: 3 tokens") and d["reply"] == "35 Nm" and d["role"] == "thorough"
    assert d["messages"][0]["content"] == "Torque?" and "ttft_s" in d


def test_make_backend():
    assert isinstance(app.make_backend("local", "http://127.0.0.1:11435"), app.OllamaBackend)
    assert isinstance(app.make_backend("anthropic", key="k"), app.AnthropicBackend)
    with pytest.raises(app.CloudError):
        app.make_backend("openai", key=None)

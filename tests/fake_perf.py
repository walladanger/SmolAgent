"""In-process fake engine + cloud providers for the stress test (roadmap v0.4 Stage 0). Stdlib only.

One server answers:
- Ollama-style /api/chat (streamed NDJSON with load/prompt/eval counters), /api/generate, /api/ps
- OpenAI /v1/chat/completions, Anthropic /v1/messages, Gemini /v1beta/models/<m>:streamGenerateContent (SSE)

`delay` is the seconds each request spends writing; `serial=True` makes local requests take turns (like an
engine that can't hold two models at once), so a concurrency check can fail on purpose.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakePerf:
    def __init__(self, delay: float = 0.05, serial: bool = False, no_think: tuple = ()) -> None:
        self.delay = delay
        self.serial = serial
        self.no_think = set(no_think)  # models that reject "think"
        self.loaded: dict[str, int] = {}
        self.requests: list[tuple[str, dict, dict]] = []  # (path, body, headers)
        self.fail: set[str] = set()  # models whose chat requests fail
        self.models = ["m1", "m2"]  # what /api/tags lists
        self._serial_lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _body(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    return json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return {}

            def _json(self, obj, code=200):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _stream_start(self, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def _line(self, raw: bytes):
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except OSError:
                    pass

            def do_GET(self):
                if self.path == "/api/tags":
                    return self._json({"models": [{"name": n, "model": n, "size": 4_000_000_000,
                                                   "modified_at": "2026-01-01T00:00:00Z"} for n in outer.models]})
                if self.path == "/api/version":
                    return self._json({"version": "0.0.0-fake"})
                if self.path == "/api/ps":
                    return self._json({"models": [{"name": n, "model": n, "size": v, "size_vram": v}
                                                  for n, v in outer.loaded.items()]})
                self._json({"error": "not found"}, 404)

            def do_POST(self):
                b = self._body()
                outer.requests.append((self.path, b, dict(self.headers)))
                if self.path == "/api/generate":
                    m = b.get("model", "")
                    if b.get("keep_alive") == 0:
                        outer.loaded.pop(m, None)
                        return self._json({"done": True, "done_reason": "unload"})
                    outer.loaded[m] = 4_000_000_000
                    return self._json({"done": True, "load_duration": 2_500_000_000})
                if self.path == "/api/chat":
                    return self._chat(b)
                if self.path == "/api/show":
                    return self._json({"capabilities": ["completion", "tools"]})
                if self.path == "/v1/chat/completions":
                    return self._openai(b)
                if self.path == "/v1/messages":
                    return self._anthropic(b)
                if ":streamGenerateContent" in self.path:
                    return self._gemini(b)
                self._json({"error": "not found"}, 404)

            def _words(self, n: int, b: dict) -> list[str]:
                if b.get("format") or "json_schema" in json.dumps(b.get("response_format") or {}):
                    return ['{"title": "Pads", "steps": [{"n": 1, "text": "Lift the car."}]}']
                return [f"w{i} " for i in range(n)]

            def _chat(self, b: dict):
                m = b.get("model", "")
                if b.get("stream") is False:  # the app's own agent path (LiteLLM, non-streamed): answer at once
                    answer = json.dumps({"kind": "how", "title": "Front brake pads", "intro": "Replace both sides.",
                                         "steps": [{"title": "Lift", "text": "Lift the car (sample.pdf, p.1)."}]})
                    return self._json({"model": m, "done": True, "done_reason": "stop", "message": {
                        "role": "assistant", "content": "", "tool_calls": [{"function": {
                            "name": "final_answer", "arguments": {"answer": answer}}}]},
                        "prompt_eval_count": 900, "eval_count": 60})
                if "think" in b and m in outer.no_think:
                    return self._json({"error": f'"{m}" does not support thinking'}, 400)
                if m in outer.fail:
                    return self._json({"error": "model crashed"}, 500)
                lock = outer._serial_lock if outer.serial else None
                if lock:
                    lock.acquire()
                try:
                    outer.loaded.setdefault(m, 4_000_000_000)
                    n = int((b.get("options") or {}).get("num_predict") or 8)
                    prompt_tokens = sum(len(x.get("content", "")) for x in b.get("messages", [])) // 4
                    self._stream_start("application/x-ndjson")
                    words = self._words(min(n, 16), b)
                    step = outer.delay / max(1, len(words))
                    if b.get("think"):
                        self._line(json.dumps({"message": {"role": "assistant", "content": "",
                                                           "thinking": "hmm"}, "done": False}).encode() + b"\n")
                    for w in words:
                        time.sleep(step)
                        self._line(json.dumps({"message": {"role": "assistant", "content": w},
                                               "done": False}).encode() + b"\n")
                    self._line(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                           "load_duration": 100_000_000, "prompt_eval_count": prompt_tokens,
                                           "prompt_eval_duration": 50_000_000, "eval_count": n,
                                           "eval_duration": int(max(outer.delay, 0.001) * 1e9)}).encode() + b"\n")
                finally:
                    if lock:
                        lock.release()

            def _sse(self, objs):
                self._stream_start("text/event-stream")
                step = outer.delay / max(1, len(objs))
                for o in objs:
                    time.sleep(step)
                    self._line(b"data: " + json.dumps(o).encode() + b"\n\n")

            def _openai(self, b: dict):
                if self.headers.get("Authorization") != "Bearer k-openai":
                    return self._json({"error": {"message": "bad key"}}, 401)
                n = int(b.get("max_completion_tokens") or 8)
                objs = [{"choices": [{"delta": {"content": w}}]} for w in self._words(min(n, 12), b)]
                objs.append({"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": n}})
                self._sse(objs)
                self._line(b"data: [DONE]\n\n")

            def _anthropic(self, b: dict):
                if self.headers.get("x-api-key") != "k-anthropic":
                    return self._json({"error": {"message": "bad key"}}, 401)
                n = int(b.get("max_tokens") or 8)
                objs = [{"type": "message_start", "message": {"usage": {"input_tokens": 41}}}]
                if b.get("thinking"):
                    objs.append({"type": "content_block_delta", "delta": {"type": "thinking_delta",
                                                                          "thinking": "hmm"}})
                objs += [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": w}}
                         for w in self._words(12, b)]
                objs.append({"type": "message_delta", "usage": {"output_tokens": n}})
                self._sse(objs)

            def _gemini(self, b: dict):
                if self.headers.get("x-goog-api-key") != "k-gemini":
                    return self._json({"error": {"message": "bad key"}}, 401)
                n = int((b.get("generationConfig") or {}).get("maxOutputTokens") or 8)
                objs = [{"candidates": [{"content": {"parts": [{"text": w}]}}]} for w in self._words(12, b)]
                objs.append({"candidates": [], "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": n}})
                self._sse(objs)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def chat_bodies(self) -> list[dict]:
        return [b for p, b, _ in self.requests if p == "/api/chat"]

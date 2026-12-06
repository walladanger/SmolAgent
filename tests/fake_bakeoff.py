"""In-process fake engine + OpenAI-style cloud for the bake-off (roadmap v0.4 Stage 2, T2.2). Stdlib only.

Ollama side (/api/chat streamed NDJSON, /api/show capabilities, /api/tags, /api/version):
- a request with "format" gets a valid step-card JSON object;
- a vision model asked to use view_page calls view_page on sample.pdf p.1 once, then answers;
- a question containing "bleed" streams slowly (so Stop can land mid-answer);
- "think": true adds a thinking chunk first.
Cloud side: /v1/chat/completions streams a short SSE answer (key "k-openai").
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STEP_CARD = {"kind": "howto", "title": "Front brake pads", "intro": "Replace both sides.",
             "steps": [{"title": "Lift", "text": "Lift the car and remove the wheel.", "tier": "general"},
                       {"title": "Pads", "text": "Remove the caliper and fit new pads.", "tier": "general"}]}


class FakeBakeoff:
    def __init__(self, delay: float = 0.02, slow_words: int = 60, slow_delay: float = 0.05,
                 thinking: tuple = ("think:8b",), vision: tuple = ("vl:3b",)) -> None:
        self.delay = delay
        self.slow_words = slow_words
        self.slow_delay = slow_delay
        self.thinking = set(thinking)
        self.vision = set(vision)
        self.requests: list[tuple[str, dict]] = []
        self.closed_early = 0  # streams the client stopped reading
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

            def _start(self, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def _line(self, obj) -> bool:
                try:
                    self.wfile.write(json.dumps(obj).encode() + b"\n")
                    self.wfile.flush()
                    return True
                except OSError:
                    outer.closed_early += 1
                    return False

            def do_GET(self):
                if self.path == "/api/version":
                    return self._json({"version": "0.0.0-fake"})
                if self.path == "/api/tags":
                    names = sorted(outer.thinking | outer.vision | {"plain:8b"})
                    return self._json({"models": [{"name": n, "model": n, "size": 1, "modified_at": "2026-01-01"}
                                                  for n in names]})
                if self.path == "/api/ps":
                    return self._json({"models": []})
                self._json({"error": "not found"}, 404)

            def do_POST(self):
                b = self._body()
                outer.requests.append((self.path, b))
                if self.path == "/api/show":
                    m = b.get("model", "")
                    caps = ["completion", "tools"] + (["thinking"] if m in outer.thinking else []) + \
                        (["vision"] if m in outer.vision else [])
                    return self._json({"capabilities": caps})
                if self.path == "/api/chat":
                    return self._chat(b)
                if self.path == "/v1/chat/completions":
                    return self._openai(b)
                self._json({"error": "not found"}, 404)

            def _done(self, b, n):
                return {"model": b.get("model"), "message": {"role": "assistant", "content": ""}, "done": True,
                        "done_reason": "stop", "prompt_eval_count": 50, "prompt_eval_duration": 10_000_000,
                        "eval_count": n, "eval_duration": 20_000_000, "load_duration": 1_000_000,
                        "total_duration": 40_000_000}  # real Ollama always sends these

            def _chat(self, b: dict):
                m = b.get("model", "")
                if b.get("think") and m not in outer.thinking:
                    return self._json({"error": f'"{m}" does not support thinking'}, 400)
                msgs = b.get("messages") or []
                users = " ".join(str(x.get("content") or "") for x in msgs if x.get("role") == "user")
                tool_done = any(x.get("role") == "tool" for x in msgs)
                self._start("application/x-ndjson")
                if b.get("think"):
                    if not self._line({"model": m, "message": {"role": "assistant", "content": "",
                                                               "thinking": "Let me think."}, "done": False}):
                        return
                if b.get("format"):
                    self._line({"model": m, "message": {"role": "assistant", "content": json.dumps(STEP_CARD)},
                                "done": False})
                    return self._line(self._done(b, 40))
                if m in outer.vision and "view_page" in users and not tool_done:
                    self._line({"model": m, "message": {"role": "assistant", "content": "", "tool_calls": [
                        {"function": {"name": "view_page", "arguments": {"file": "sample.pdf", "page": 1}}}]},
                        "done": False})
                    return self._line(self._done(b, 10))
                slow = "bleed" in users
                n, d = (outer.slow_words, outer.slow_delay) if slow else (6, outer.delay / 6)
                for i in range(n):
                    time.sleep(d)
                    if not self._line({"model": m, "message": {"role": "assistant", "content": f"w{i} "},
                                       "done": False}):
                        return
                self._line({"model": m, "message": {"role": "assistant", "content": "(sample.pdf, p.1)"},
                            "done": False})
                self._line(self._done(b, n))

            def _openai(self, b: dict):
                if self.headers.get("Authorization") != "Bearer k-openai":
                    return self._json({"error": {"message": "bad key"}}, 401)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for w in ("The ", "torque ", "is ", "on ", "(sample.pdf, p.1)."):
                    time.sleep(outer.delay / 5)
                    try:
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": w}}]}).encode()
                                         + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 40,
                                                                                    "completion_tokens": 5}}).encode()
                                 + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chat_bodies(self) -> list[dict]:
        return [b for p, b in self.requests if p == "/api/chat"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

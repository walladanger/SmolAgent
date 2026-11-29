"""Minimal fake Ollama server (stdlib only): python fake_ollama.py <port>."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS: dict[str, dict] = {}  # name -> {"size", "modified_at", "capabilities"}
REQUESTS: list[str] = []  # "METHOD /path" of every request except GET /_requests
CHAT_ANSWER = "Loosen the guide bolts (sample.pdf, p.1)."


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            data = {}
        return data if isinstance(data, dict) else {}

    def _name(self) -> str:
        b = self._body()
        return b.get("model") or b.get("name") or ""

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/_requests":
            return self._json({"requests": REQUESTS})
        REQUESTS.append(f"GET {self.path}")
        if self.path == "/api/version":
            self._json({"version": "0.0.0-fake"})
        elif self.path == "/api/tags":
            self._json({"models": [
                {"name": n, "model": n, "size": m["size"], "modified_at": m["modified_at"]}
                for n, m in MODELS.items()]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        REQUESTS.append(f"POST {self.path}")
        if self.path == "/api/chat":
            # Always answer with a final_answer tool call, the way Ollama reports tool calls.
            self._body()
            return self._json({
                "model": "fake", "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "final_answer", "arguments": {"answer": CHAT_ANSWER}}}]},
                "prompt_eval_count": 10, "eval_count": 5})
        if self.path == "/api/show":
            name = self._name()
            if name not in MODELS:
                return self._json({"error": f"model '{name}' not found"}, 404)
            self._json({"capabilities": MODELS[name]["capabilities"]})
        elif self.path == "/api/pull":
            name = self._name()
            caps = ["completion"] if name == "notools:1b" else ["completion", "tools"]
            total = 3000
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for i in range(1, 4):
                line = {"status": f"pulling {name}", "completed": i * 1000, "total": total}
                self.wfile.write(json.dumps(line).encode() + b"\n")
                self.wfile.flush()
            MODELS[name] = {"size": total, "modified_at": "2026-01-01T00:00:00Z", "capabilities": caps}
            self.wfile.write(b'{"status":"success"}\n')
            self.wfile.flush()
        else:
            self._json({"error": "not found"}, 404)

    def do_DELETE(self):
        REQUESTS.append(f"DELETE {self.path}")
        if self.path == "/api/delete":
            name = self._name()
            if MODELS.pop(name, None) is None:
                return self._json({"error": f"model '{name}' not found"}, 404)
            self._json({})
        else:
            self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()

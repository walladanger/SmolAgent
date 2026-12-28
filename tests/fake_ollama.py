"""Minimal fake Ollama server (stdlib only): python fake_ollama.py <port>."""
import hashlib
import json
import sys
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS: dict[str, dict] = {}  # name -> {"size", "modified_at", "capabilities"}
REQUESTS: list[str] = []  # "METHOD /path" of every request except GET /_requests
CHAT_BODIES: list[dict] = []  # every /api/chat request body, for on-the-wire checks (GET /_chat_bodies)
LOADED: dict[str, int] = {}  # name -> size_vram, in load order
STATE: dict = {"vram": None, "sees_links": False}  # VRAM budget in bytes (None = unlimited); finds linked files
BLOBS: dict[str, int] = {}  # digest -> size, uploaded through /api/blobs or found as a link
ASKED: set[str] = set()  # digests asked for once with HEAD
GENERATES: list[list] = []  # [model, keep_alive] of every /api/generate, in order
LAST: dict[str, dict] = {}  # request path -> last JSON body received
CHAT_ANSWER = "Loosen the guide bolts (sample.pdf, p.1)."


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def _body(self) -> dict:
        if hasattr(self, "_cached"):
            return self._cached
        self._cached = self._read_body()
        return self._cached

    def _read_body(self) -> dict:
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

    def do_HEAD(self):
        """Is this file in the store? With "sees_links" the first ask says no and the next one yes, as when the
        app links the file in between (the tests check the link itself on disk)."""
        digest = self.path.rsplit("/", 1)[1]
        if STATE["sees_links"] and digest in ASKED:
            BLOBS.setdefault(digest, 0)
        ASKED.add(digest)
        self.send_response(200 if digest in BLOBS else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/_requests":
            return self._json({"requests": REQUESTS})
        if self.path == "/_chat_bodies":
            return self._json({"bodies": CHAT_BODIES})
        if self.path == "/_generates":
            return self._json({"generates": GENERATES})
        if self.path.startswith("/_last"):
            q = parse_qs(urlparse(self.path).query)
            return self._json(LAST.get((q.get("path") or [""])[0], {}))
        REQUESTS.append(f"GET {self.path}")
        if self.path == "/api/version":
            self._json({"version": "0.0.0-fake"})
        elif self.path == "/api/tags":
            self._json({"models": [
                {"name": n, "model": n, "size": m["size"], "modified_at": m["modified_at"]}
                for n, m in MODELS.items()]})
        elif self.path == "/api/ps":
            self._json({"models": [
                {"name": n, "model": n, "size": MODELS[n]["size"], "size_vram": v}
                for n, v in LOADED.items() if n in MODELS]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.startswith("/api/blobs/"):
            REQUESTS.append("POST /api/blobs")
            raw, digest = self.rfile.read(int(self.headers.get("Content-Length") or 0)), self.path.rsplit("/", 1)[1]
            if "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
                return self._json({"error": "digest mismatch"}, 400)
            BLOBS[digest] = len(raw)
            return self._json({}, 201)
        if self.path == "/_config":
            # {"vram": bytes|null, "models": {name: {"size", "load_ns", ...}}} (creates/updates models)
            b = self._body()
            if "vram" in b:
                STATE["vram"] = b["vram"]
            if "sees_links" in b:
                STATE["sees_links"] = bool(b["sees_links"])
            for n, m in (b.get("models") or {}).items():
                MODELS.setdefault(n, {"size": 1000, "modified_at": "2026-01-01T00:00:00Z",
                                      "capabilities": ["completion", "tools"]}).update(m)
            return self._json({})
        REQUESTS.append(f"POST {self.path}")
        LAST[self.path] = self._body()
        if self.path == "/api/generate":
            b = self._body()
            name = b.get("model", "")
            GENERATES.append([name, b.get("keep_alive")])
            if name not in MODELS:
                return self._json({"error": f"model '{name}' not found"}, 404)
            if b.get("keep_alive") == 0:
                LOADED.pop(name, None)
                return self._json({"model": name, "done": True, "done_reason": "unload"})
            if name not in LOADED:
                used = sum(LOADED.values())
                left = float("inf") if STATE["vram"] is None else max(STATE["vram"] - used, 0)
                LOADED[name] = int(min(MODELS[name]["size"], left))
            out = {"model": name, "done": True, "done_reason": "load"}
            if not MODELS[name].get("no_load_duration"):  # real Ollama may omit it
                out["load_duration"] = MODELS[name].get("load_ns", 1_000_000_000)
            return self._json(out)
        if self.path == "/api/chat":
            # Always answer straight away in plain content: the app's own loop ends on a reply with no tool calls.
            CHAT_BODIES.append(self._body())
            return self._json({
                "model": "fake", "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                "message": {"role": "assistant", "content": CHAT_ANSWER},
                "prompt_eval_count": 10, "eval_count": 5, "total_duration": 150_000_000,
                "prompt_eval_duration": 50_000_000, "eval_duration": 90_000_000})  # real Ollama always sends these
        if self.path == "/api/show":
            name = self._name()
            if name not in MODELS:
                return self._json({"error": f"model '{name}' not found"}, 404)
            self._json({"capabilities": MODELS[name]["capabilities"]})
        elif self.path == "/api/create":
            b = self._body()
            if b["model"].startswith("broken") or not all(d in BLOBS for d in b["files"].values()):
                return self._json({"error": "unsupported model"}, 400)
            MODELS[b["model"]] = {"size": 5000, "modified_at": "2026-01-01T00:00:00Z",
                                  "capabilities": ["completion", "tools"]}
            self._json({"status": "success"})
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

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402


@pytest.fixture(autouse=True)
def _no_docling_models(tmp_path_factory, monkeypatch):
    """Tests run the legacy parser unless they opt in (tests/test_docling.py): Docling counts as not installed and its
    models folder is empty, so no test uses models a developer downloaded or starts a multi-GB download."""
    monkeypatch.setenv("SMOLAGENT_DOCLING_MODELS", str(tmp_path_factory.getbasetemp() / "no-docling-models"))
    monkeypatch.setattr(app, "docling_available", lambda: False)  # and no first-run 2B download (tests opt in)


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    return home


@pytest.fixture(scope="session")
def _sample_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdfs") / "sample.pdf"
    app.make_sample_pdf(path)
    return path


@pytest.fixture
def text_pdf(_sample_pdf):
    return _sample_pdf


@pytest.fixture
def diagram_pdf(_sample_pdf):
    return _sample_pdf


@pytest.fixture
def corrupt_pdf(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"this is not a pdf at all")
    return p


@pytest.fixture(scope="session")
def embedder():
    return app.Embedder()


@pytest.fixture
def lib_with_sample(tmp_path, embedder, _sample_pdf):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    return lib


# ---- fake models for the Stage 2 loop ----
# ScriptedModel keeps v0.3's test shape: generate(messages, tools_to_call_from=...) returns a ChatMessage whose
# tool_calls follow `script`; a "final_answer" entry becomes the answer text. A shim backend turns that into
# Deltas for the agent loop. Messages reach generate() in the old shape too (content = list of parts).
import json as _json  # noqa: E402


class TokenUsage:
    def __init__(self, input_tokens=0, output_tokens=0):
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


class _Fn:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class ChatMessageToolCall:
    def __init__(self, id, type, function):
        self.id, self.type, self.function = id, type, function


class ChatMessage:
    def __init__(self, role="assistant", content="", tool_calls=None, token_usage=None):
        self.role, self.content, self.tool_calls, self.token_usage = role, content, tool_calls, token_usage


def _call(name, args, i):
    return ChatMessage(role="assistant", content="", tool_calls=[ChatMessageToolCall(f"call_{i}", "function",
                                                                                     _Fn(name, args))])


class _Shim(app.Backend):
    provider = "local"

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        legacy = [{"role": m["role"], "content": [{"type": "text", "text": m.get("content") or ""}]
                   + [{"type": "image", "image": i} for i in m.get("images") or []]} for m in messages]
        msg = self.owner.generate(legacy, tools_to_call_from=tools or None, response_format=fmt)
        content, calls = msg.content or "", []
        for tc in msg.tool_calls or []:
            name, args = tc.function.name, tc.function.arguments
            if name == "final_answer":
                ans = args.get("answer") if isinstance(args, dict) else args
                content = ans if isinstance(ans, str) else _json.dumps(ans)
            elif tools:
                calls.append({"id": tc.id, "name": name, "arguments": args if isinstance(args, dict) else {}})
        if content:
            yield app.Delta("content", content)
        if calls:
            yield app.Delta("tool_calls", tool_calls=calls)
        u = msg.token_usage
        yield app.Delta("done", usage={"tokens_in": u.input_tokens, "tokens_out": u.output_tokens} if u else {})


class ScriptedModel(app.ChatModel):
    """Fake model: step 1 searches, step 2 returns `answer` (the script's final_answer)."""

    def __init__(self, answer="Loosen guide bolts (sample.pdf, p.1)"):
        super().__init__(_Shim(self), "scripted")
        self.script = [("search_manuals", {"query": "remove caliper"}), ("final_answer", {"answer": answer})]
        self.calls = 0

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        name, args = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return _call(name, args, self.calls)


class RaisingModel(app.ChatModel):
    """Fake model whose requests raise `exc`."""

    def __init__(self, exc):
        super().__init__(_Shim(self), "raising")
        self.exc = exc

    def generate(self, messages, **kwargs):
        raise self.exc


# ---- engine test support (Task 5) ----
import hashlib  # noqa: E402
import http.server  # noqa: E402
import re as _re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

FAKE_OLLAMA = Path(__file__).resolve().parent / "fake_ollama.py"


class _ReleaseServer:
    def __init__(self, root: Path):
        self.root = root
        self.last_range_header = None
        self.requests: list[str] = []  # path of every GET, in order
        self.delay = 0.0  # seconds to stall each GET (to make installs overlap)
        self.asset = "ollama-windows-amd64.zip"
        self.zip_path = self.add_version("v9.9.9")
        self.sums = root / "v9.9.9" / "sha256sum.txt"
        outer = self

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(root), **kw)

            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests.append(self.path)
                if outer.delay:
                    time.sleep(outer.delay)
                rng = self.headers.get("Range")
                m = _re.match(r"bytes=(\d+)-", rng or "")
                path = Path(self.translate_path(self.path))
                if not m or not path.is_file():
                    return super().do_GET()
                outer.last_range_header = rng
                data = path.read_bytes()
                start = int(m.group(1))
                if start >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = data[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def add_version(self, ver: str, data: bytes | None = None) -> Path:
        """Publish `ver` with a fake engine zip (or raw `data`) and a matching sha256sum.txt."""
        d = self.root / ver
        d.mkdir(parents=True, exist_ok=True)
        zp = d / self.asset
        if data is None:
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr("ollama.exe", b"MZ" + b"\x00" * 200_000)
                z.writestr("lib/x.txt", "x")
        else:
            zp.write_bytes(data)
        (d / "sha256sum.txt").write_text(f"{hashlib.sha256(zp.read_bytes()).hexdigest()}  ./{self.asset}\n")
        return zp

    def asset_gets(self) -> int:
        return sum(1 for p in self.requests if p.endswith("/" + self.asset))

    def corrupt_checksum(self):
        self.sums.write_text(f"{'0' * 64}  ./{self.asset}\n")

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


@pytest.fixture
def release_server(tmp_path):
    srv = _ReleaseServer(tmp_path / "release")
    yield srv
    srv.close()


# ---- model manager test support (Task 6) ----
import socket as _socket  # noqa: E402
import subprocess as _subprocess  # noqa: E402
import time as _time  # noqa: E402
import urllib.request as _urlreq  # noqa: E402


@pytest.fixture
def fake_ollama_url():
    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = _subprocess.Popen([sys.executable, str(FAKE_OLLAMA), str(port)])
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = _time.time() + 10
        while True:
            try:
                _urlreq.urlopen(url + "/api/version", timeout=1).close()
                break
            except OSError:
                if _time.time() > deadline:
                    raise RuntimeError("fake ollama did not start")
                _time.sleep(0.05)
        yield url
    finally:
        proc.terminate()
        proc.wait(5)


# ---- core API test support (Task 7) ----
CITES_P1_P2 = "Loosen the guide bolts (sample.pdf, p.1). Relay 167 is shown on (sample.pdf, p.2)."


@pytest.fixture
def sample_home(tmp_path, monkeypatch, embedder, _sample_pdf):
    """A data dir with sample.pdf already indexed; SMOLAGENT_HOME points at it."""
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    home = tmp_path / "sample_home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    app.Library(home, embedder).index_folder(folder)
    return home


@pytest.fixture
def core_with_sample(sample_home):
    return app.Core(home=sample_home, model=ScriptedModel(answer=CITES_P1_P2))


# ---- Windows file-locking emulation (final fix wave, C1) ----
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402

HAS_PROC_FD = _os.path.isdir("/proc/self/fd")


def open_files_under(root) -> list[str]:
    """Paths under `root` that this process still holds open (Linux /proc; [] elsewhere)."""
    if not HAS_PROC_FD:
        return []
    root = _os.path.realpath(str(root))
    out = []
    for fd in _os.listdir("/proc/self/fd"):
        try:
            target = _os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith(root + _os.sep):
            out.append(target)
    return out


class _StrictTempDir(_tempfile.TemporaryDirectory):
    """Fails cleanup the way Windows does (WinError 32) when a file inside is still open."""

    def cleanup(self):
        leaked = open_files_under(self.name)
        if leaked:
            raise PermissionError(f"[emulated WinError 32] still open: {leaked}")
        super().cleanup()


@pytest.fixture
def strict_tempdir(monkeypatch):
    if not HAS_PROC_FD:
        pytest.skip("needs /proc/self/fd to see open files")
    monkeypatch.setattr(_tempfile, "TemporaryDirectory", _StrictTempDir)

"""Stage 1: the local HTTP server behind the HTML UI."""
import json

import pytest
import requests

import app


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    srv = app.Server(core, app.ui_dir())
    url = srv.start()
    base = url.split("/?")[0]
    yield srv, base, core
    srv.stop()
    core.library.close()


def _h(srv):
    return {app.TOKEN_HEADER: srv.token}


def test_index_served(server):
    srv, base, _ = server
    r = requests.get(base + "/", timeout=5)
    assert r.status_code == 200
    assert "<html" in r.text.lower() and 'src="app.js"' in r.text
    assert requests.get(base + "/app.js", timeout=5).status_code == 200
    assert requests.get(base + "/app.css", timeout=5).headers["Content-Type"].startswith("text/css")


@pytest.mark.parametrize("path", ["/../app.py", "/%2e%2e/app.py", "/app.py", "/ui/../app.py", "/secret.txt"])
def test_only_ui_files_served(server, path):
    _, base, _ = server
    assert requests.get(base + path, timeout=5).status_code == 404


def test_api_needs_token(server):
    srv, base, _ = server
    assert requests.get(base + "/api/state", timeout=5).status_code == 403
    assert requests.get(base + "/api/state", headers={app.TOKEN_HEADER: "wrong"}, timeout=5).status_code == 403
    assert requests.post(base + "/api/settings", json={"num_ctx": 8192}, timeout=5).status_code == 403
    r = requests.get(base + "/api/state", params={"t": srv.token}, timeout=10)  # EventSource style
    assert r.status_code == 200


def test_state_shape(server):
    srv, base, _ = server
    st = requests.get(base + "/api/state", headers=_h(srv), timeout=10).json()
    assert {"settings", "presets", "gpus", "notices", "library", "keys", "status"} <= set(st)
    assert [p["id"] for p in st["presets"]] == ["both", "swap", "long", "card", "xchk"]
    assert all(isinstance(v, bool) for v in st["keys"].values())
    assert "key" not in json.dumps(st["settings"]).lower()


def test_settings_roundtrip(server):
    srv, base, core = server
    r = requests.post(base + "/api/settings", json={"num_ctx": 8192, "kv_cache": "q8_0"}, headers=_h(srv), timeout=10)
    assert r.status_code == 200
    assert r.json()["settings"]["num_ctx"] == 8192
    assert core.get_settings().num_ctx == 8192 and core.get_settings().kv_cache == "q8_0"


@pytest.mark.parametrize("body", [{"nope": 1}, {"num_ctx": "big"}, {"swapping": 1}, {"gpus": [1, 2]},
                                  {"config_version": 9}])
def test_settings_rejects_bad(server, body):
    srv, base, core = server
    before = core.get_settings()
    r = requests.post(base + "/api/settings", json=body, headers=_h(srv), timeout=5)
    assert r.status_code == 400
    assert core.get_settings() == before


def test_bad_json(server):
    srv, base, _ = server
    r = requests.post(base + "/api/settings", data=b"{not json", headers={**_h(srv), "Content-Type": "application/json"},
                      timeout=5)
    assert r.status_code == 400


def test_server_roundtrip_selftest_step():
    app._server_roundtrip()


# ---- Stage 4: ask, events, chats ----
import time  # noqa: E402

from conftest import ScriptedModel  # noqa: E402


@pytest.fixture
def ask_server(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h2"))
    answer = json.dumps({"kind": "howto", "title": "Remove caliper", "intro": "Two steps.",
                         "steps": [{"title": "Undo bolts", "text": "Undo the guide bolts.",
                                    "page": {"file": "sample.pdf", "page": 1}}]})
    model = ScriptedModel(answer)
    model.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": answer})]
    core = app.Core(home=tmp_path / "h2", model=model)
    core.library = lib_with_sample
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base
    srv.stop()


def _sse(base, srv, chat):
    r = requests.get(base + "/api/events", params={"chat": chat, "since": 0, "t": srv.token}, stream=True, timeout=30)
    out = []
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
            if out[-1]["kind"] == "done":
                break
    return out


def test_ask_streams_and_saves(ask_server):
    srv, base = ask_server
    h = {app.TOKEN_HEADER: srv.token}
    r = requests.post(base + "/api/ask", json={"question": "how do I remove the brake caliper"}, headers=h, timeout=10)
    assert r.status_code == 200
    chat = r.json()["chat"]
    evs = _sse(base, srv, chat)
    kinds = [e["kind"] for e in evs]
    assert kinds[-1] == "done" and "answer" in kinds and "step" in kinds
    ans = next(e for e in evs if e["kind"] == "answer")
    assert ans["data"]["steps"][0]["title"] == "Undo bolts"
    got = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()
    assert [m["who"] for m in got["messages"]] == ["me", "bot"] and not got["busy"]
    assert requests.get(base + "/api/chat", headers=h, timeout=10).json()["id"] == chat  # latest chat


def test_ask_rejects_empty_and_busy(ask_server):
    srv, base = ask_server
    h = {app.TOKEN_HEADER: srv.token}
    assert requests.post(base + "/api/ask", json={"question": "  "}, headers=h, timeout=5).status_code == 400
    run = srv.chats.get(None)
    run.busy = True
    r = requests.post(base + "/api/ask", json={"question": "x", "chat": run.id}, headers=h, timeout=5)
    assert r.status_code == 409


def test_events_unknown_chat(ask_server):
    srv, base = ask_server
    assert requests.get(base + "/api/events", params={"chat": "nope", "t": srv.token}, timeout=5).status_code == 404


def test_new_chat(ask_server):
    srv, base = ask_server
    a = requests.post(base + "/api/chat/new", json={}, headers={app.TOKEN_HEADER: srv.token}, timeout=5).json()["chat"]
    b = requests.post(base + "/api/chat/new", json={}, headers={app.TOKEN_HEADER: srv.token}, timeout=5).json()["chat"]
    assert a != b and len(a) == 12


# ---- Stage 12: GPU telemetry ----
def test_gpu_endpoint_empty_when_cpu_only(server):
    srv, base, core = server
    core.set_settings(app.replace(core.get_settings(), cpu_only=True, gpus=[]))
    got = requests.get(base + "/api/gpu", headers=_h(srv), timeout=5).json()["gpus"]
    assert got == []


def test_gpu_telemetry_filters_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    core._gpus = [app.GpuInfo("u1", "GPU A", 24576, "4", "8", False),
                  app.GpuInfo("u2", "GPU B", 24576, "4", "8", False),
                  app.GpuInfo("u3", "GPU C", 12282, "4", "1", True)]
    core.set_settings(app.replace(core.get_settings(), cpu_only=False, gpus=["u1", "u2"]))

    class FakeRun:
        def __init__(self, stdout):
            self.stdout, self.returncode = stdout, 0

    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        return FakeRun("u1, 18000, 24576, 88, 70\nu2, 9000, 24576, 12, 40\nu3, 1000, 12282, 5, 35\n")

    got = core.gpu_telemetry(run)
    assert [g["uuid"] for g in got] == ["u1", "u2"]  # only ticked GPUs, in detection order
    assert got[0]["used_mb"] == 18000 and got[0]["util"] == 88 and got[0]["temp"] == 70
    assert core.gpu_telemetry(run) == got and len(calls) == 1  # cached for 1 s


def test_gpu_telemetry_bad_run_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    core._gpus = [app.GpuInfo("u1", "GPU A", 24576, "4", "8", False)]
    core.set_settings(app.replace(core.get_settings(), cpu_only=False, gpus=["u1"]))

    class Bad:
        returncode = 1
        stdout = ""

    assert core.gpu_telemetry(lambda cmd, **kw: Bad()) == []


# ---- Stage 8: presets ----
def test_apply_html_preset_sets_roles_and_check():
    s = app.apply_html_preset(app.Settings(), "xchk")
    assert (s.thorough_model, s.quick_model) == ("qwen3.8:27b-q4_K_M", "qwen3.8:27b-q4_K_M")
    assert s.check_mode == "consensus" and s.check_model == "inkling-2-mini"
    assert s.preset == "xchk" and s.roles_set is True

    s = app.apply_html_preset(app.Settings(), "long")
    assert s.num_ctx == 131072 and s.kv_cache == "q8_0" and s.check_mode == "off"
    assert app.apply_html_preset(app.Settings(), "bogus").preset == "both"  # unknown id is a no-op


def test_preset_endpoint(server):
    srv, base, core = server
    r = requests.post(base + "/api/preset", json={"id": "xchk"}, headers=_h(srv), timeout=10)
    assert r.status_code == 200
    st = r.json()["settings"]
    assert st["check_mode"] == "consensus" and st["preset"] == "xchk"
    assert core.get_settings().thorough_model == "qwen3.8:27b-q4_K_M"
    assert requests.post(base + "/api/preset", json={"id": "nope"}, headers=_h(srv), timeout=5).status_code == 400


# ---- Stage 10: attachments and point-and-ask ----
def _multipart(name, data, filename="photo.png", ctype="image/png"):
    b = b"--smolboundary"
    head = (b"--" + b[2:] + b"\r\n"
            + f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("latin-1")
            + ("Content-Type: " + ctype + "\r\n\r\n").encode("latin-1"))
    return head + data + b"\r\n" + b"--" + b[2:] + b"--\r\n", "multipart/form-data; boundary=smolboundary"


def test_upload_stores_and_serves(server):
    srv, base, core = server
    body, ctype = _multipart("photo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    r = requests.post(base + "/api/upload", data=body,
                      headers={app.TOKEN_HEADER: srv.token, "Content-Type": ctype}, timeout=10)
    assert r.status_code == 200
    att, chat = r.json()["attachment"], r.json()["chat"]
    assert att["kind"] == "image" and att["name"] == "photo.png"
    got = requests.get(base + att["url"], params={"t": srv.token}, timeout=10)
    assert got.status_code == 200 and got.content.startswith(b"\x89PNG")
    assert requests.get(base + att["url"], timeout=5).status_code == 403  # token required


def test_upload_pdf_kind_and_size_limit(server):
    srv, base, core = server
    body, ctype = _multipart("spec.pdf", b"%PDF-1.4\n" + b"0" * 128, filename="spec.pdf", ctype="application/pdf")
    r = requests.post(base + "/api/upload", data=body,
                      headers={app.TOKEN_HEADER: srv.token, "Content-Type": ctype}, timeout=10)
    assert r.status_code == 200 and r.json()["attachment"]["kind"] == "pdf"
    big, _ = _multipart("big.png", b"0" * (25 * 1024 * 1024 + 1))
    r = requests.post(base + "/api/upload", data=big,
                      headers={app.TOKEN_HEADER: srv.token, "Content-Type": ctype}, timeout=10)
    assert r.status_code == 413


def test_ask_accepts_refs_and_attachments(ask_server):
    srv, base = ask_server
    h = {app.TOKEN_HEADER: srv.token}
    r = requests.post(base + "/api/ask",
                      json={"question": "what is this?", "refs": [{"kind": "step", "label": "Step 1 · Undo bolts"}],
                            "attachments": [{"name": "photo.png", "kind": "image", "id": "a" * 16 + ".png"}]},
                      headers=h, timeout=10)
    assert r.status_code == 200
    chat = r.json()["chat"]
    evs = _sse(base, srv, chat)
    assert any(e["kind"] == "answer" for e in evs)
    saved = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"][0]
    assert saved["refs"][0]["label"] == "Step 1 · Undo bolts" and saved["attachments"][0]["name"] == "photo.png"


# ---- Stage 11: web extras ----
class _FakeResp:
    def __init__(self, text, status=200, headers=None):
        self.text, self.status_code, self.headers = text, status, headers or {"Content-Type": "text/html"}


def test_websearch_parses_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    html = ('<a class="result__a" href="https://example.com/a">A Tip &amp; Trick</a>'
            '<a class="result__snippet">snippet one</a>'
            '<a class="result__a" href="https://example.com/b">Second</a>'
            '<a class="result__snippet">snippet two</a>')
    calls = []
    def run(url, **kw):
        calls.append(url)
        return _FakeResp(html)

    w = app.WebSearch(run)
    out = w.search("brake pads fn3", n=5)
    assert [r["title"] for r in out] == ["A Tip & Trick", "Second"]
    assert out[0]["url"] == "https://example.com/a" and out[0]["snippet"] == "snippet one"
    assert w.search("brake pads fn3", n=5) == out and len(calls) == 1  # cached


def test_websearch_fetch_caps_and_rejects_binary(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    w = app.WebSearch(lambda url, **kw: _FakeResp("x" * 400_000))
    assert len(w.fetch("https://example.com")) == 300 * 1024
    w2 = app.WebSearch(lambda url, **kw: _FakeResp("nope", headers={"Content-Type": "image/png"}))
    assert w2.fetch("https://example.com") == ""
    # non-http(s) schemes are refused (no SSRF to file://, gopher://, etc.)
    w3 = app.WebSearch(lambda url, **kw: _FakeResp("secret"))
    assert w3.fetch("file:///etc/passwd") == ""
    assert w3.fetch("gopher://127.0.0.1") == ""


def test_web_endpoint_respects_switches(server):
    srv, base, core = server
    h = _h(srv)
    srv.web = app.WebSearch(lambda url, **kw: _FakeResp(
        '<a class="result__a" href="https://x.com">R</a><a class="result__snippet">s</a>'))
    core.set_settings(app.replace(core.get_settings(), web_tips=True, web_exp=True))
    got = requests.get(base + "/api/web/search", params={"q": "brake pads", "t": srv.token}, headers=h, timeout=10).json()
    assert got["off"] is False and got["results"][0]["title"] == "R"
    core.set_settings(app.replace(core.get_settings(), web_tips=False, web_exp=False))
    got = requests.get(base + "/api/web/search", params={"q": "brake pads", "t": srv.token}, headers=h, timeout=10).json()
    assert got["off"] is True and got["results"] == []


# ---- Stage 13: library screen ----
@pytest.fixture
def lib_server(tmp_path, monkeypatch, embedder, _sample_pdf):
    import shutil
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    home = tmp_path / "h3"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    core = app.Core(home=home)
    core.library = app.Library(home, embedder)
    core.library.index_folder(folder)
    s = core.get_settings()
    s.pdf_folder = str(folder)
    core.set_settings(s)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base
    srv.stop()
    core.library.close()


def test_library_and_pick_folder_endpoints(lib_server):
    srv, base = lib_server
    h = {app.TOKEN_HEADER: srv.token}
    lib = requests.get(base + "/api/library", headers=h, timeout=10).json()
    assert set(lib["manuals"]) == {"sample.pdf"} and "stats" in lib
    srv.pick_folder = lambda: None
    assert requests.post(base + "/api/pick-folder", json={}, headers=h, timeout=5).json()["folder"] is None
    srv.pick_folder = lambda: "D:\\Manuals"
    got = requests.post(base + "/api/pick-folder", json={}, headers=h, timeout=5).json()["folder"]
    assert got == "D:\\Manuals" and srv.core.get_settings().pdf_folder == "D:\\Manuals"


def test_reindex_streams_done(lib_server):
    srv, base = lib_server
    h = {app.TOKEN_HEADER: srv.token}
    r = requests.get(base + "/api/library/index", params={"t": srv.token}, headers=h, stream=True, timeout=60)
    kinds = []
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            ev = json.loads(line[6:])
            kinds.append(ev["kind"])
            if ev["kind"] in ("done", "error"):
                break
    assert "done" in kinds

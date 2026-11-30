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


def test_bundled_fonts_are_served_offline(server):
    srv, base, _ = server
    r = requests.get(base + "/fonts/barlow-latin-400-normal.woff2", timeout=5)
    assert r.status_code == 200 and r.headers["Content-Type"] == "font/woff2" and r.content[:4] == b"wOF2"
    assert requests.get(base + "/fonts.css", timeout=5).status_code == 200
    for bad in ("/fonts/../app.py", "/fonts/x.ttf", "/fonts/OFL.txt", "/fonts/nope.woff2"):
        assert requests.get(base + bad, timeout=5).status_code == 404
    page = requests.get(base + "/", timeout=5).text
    assert "fonts.css" in page and "googleapis" not in page  # local-first: no network for fonts

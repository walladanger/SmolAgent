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

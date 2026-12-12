"""Stage 8: v0.3 settings (preset cards, custom setup, models, engine, keys) through the server."""
import json
import time

import pytest
import requests

import app


def test_html_preset_sets_everything_and_only_turns_swapping_on():
    s = app.apply_html_preset(app.Settings(swapping=False), "swap")
    assert (s.preset, s.thorough_model, s.quick_model, s.swapping) == ("swap", app._Q8, app._Q4, True)
    s = app.apply_html_preset(s, "long")
    assert s.num_ctx == 131072 and s.kv_cache == "q8_0" and s.swapping is True  # never turned off by a preset
    x = app.apply_html_preset(app.Settings(), "xchk")
    assert x.check_mode == "consensus" and x.check_model == "inkling-2-mini"
    assert app.apply_html_preset(x, "both").check_mode == "off"
    with pytest.raises(ValueError):
        app.apply_html_preset(app.Settings(), "nope")


@pytest.mark.parametrize("old,new", [("A", "both"), ("B", "swap"), ("C", "long")])
def test_v2_presets_migrate_to_cards(tmp_home, old, new):
    tmp_home.mkdir(parents=True)
    t, q = app.PRESETS[old]
    raw = {"config_version": 2, "thorough_provider": "local", "thorough_model": t, "quick_provider": "local",
           "quick_model": q, "roles_set": True, "theme": "Ocean", "pdf_folder": "D:/M"}
    (tmp_home / "config.json").write_text(json.dumps(raw))
    s = app.load_settings()
    assert s.config_version == 3 and s.preset == new and s.theme == "Ocean" and s.pdf_folder == "D:/M"
    assert json.loads((tmp_home / "config.json").read_text())["preset"] == new


def test_v2_custom_roles_stay_custom(tmp_home):
    tmp_home.mkdir(parents=True)
    raw = {"config_version": 2, "thorough_provider": "anthropic", "thorough_model": "claude-x", "roles_set": True}
    (tmp_home / "config.json").write_text(json.dumps(raw))
    s = app.load_settings()
    assert s.config_version == 3 and s.preset == "" and s.thorough_model == "claude-x"


def test_patch_validates_choices_and_leaves_the_preset():
    s = app.apply_html_preset(app.Settings(), "both")
    assert app.apply_settings_patch(s, {"quick_model": "qwen3:4b"}).preset == ""
    assert app.apply_settings_patch(s, {"ui_glass": False}).preset == "both"  # display is not part of a preset
    for bad in ({"check_mode": "always"}, {"kv_cache": "q4"}, {"preset": "zzz"}, {"thorough_provider": "x"},
                {"num_ctx": 10}):
        with pytest.raises(ValueError):
            app.apply_settings_patch(s, bad)


def test_first_run_applies_the_preset_card(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)
    two = [app.GpuInfo(f"GPU-{i}", "compute GPU", 24576, 4, 8, False) for i in range(2)]
    monkeypatch.setattr(core, "_detect", lambda: two)
    core._apply_gpus()
    s = core.get_settings()
    assert s.preset == "both" and s.roles_set and s.quick_model == "qwen3:8b-q8_0"
    core.library.close()


@pytest.fixture
def ollama_server(tmp_path, monkeypatch, fake_ollama_url):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    store = {}
    monkeypatch.setattr(app.keyring, "get_password", lambda svc, user: store.get(user))
    monkeypatch.setattr(app.keyring, "set_password", lambda svc, user, v: store.__setitem__(user, v))
    monkeypatch.setattr(app.keyring, "delete_password", lambda svc, user: store.pop(user, None))
    core = app.Core(home=tmp_path)
    core.set_settings(app.replace(core.get_settings(), provider="ollama", ollama_url=fake_ollama_url))
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base, core, store
    srv.stop()
    core.library.close()


def test_preset_endpoint_and_custom_edit(ollama_server):
    srv, base, core, _ = ollama_server
    h = {app.TOKEN_HEADER: srv.token}
    st = requests.post(base + "/api/preset", json={"id": "xchk"}, headers=h, timeout=10).json()
    assert st["settings"]["preset"] == "xchk" and st["settings"]["check_mode"] == "consensus"
    assert core.get_settings().preset == "xchk"
    st = requests.post(base + "/api/settings", json={"num_ctx": 16384}, headers=h, timeout=10).json()
    assert st["settings"]["preset"] == ""
    assert requests.post(base + "/api/preset", json={"id": "x"}, headers=h, timeout=10).status_code == 400
    full = requests.get(base + "/api/state", headers=h, timeout=10).json()
    assert {"engine", "load_times", "pulls", "engine_task"} <= set(full) and full["engine"]["tested"] == app.ENGINE_PINNED


def test_models_pull_list_use_delete(ollama_server):
    srv, base, core, _ = ollama_server
    h = {app.TOKEN_HEADER: srv.token}
    assert requests.get(base + "/api/models", headers=h, timeout=10).json()["models"] == []
    assert requests.post(base + "/api/models/pull", json={"name": "qwen3:4b"}, headers=h, timeout=10).json() == {"started": True}
    deadline = time.time() + 10
    while time.time() < deadline:
        pulls = requests.get(base + "/api/state", headers=h, timeout=10).json()["pulls"]
        if pulls["qwen3:4b"]["finished"]:
            break
        time.sleep(0.1)
    assert pulls["qwen3:4b"]["error"] is None and pulls["qwen3:4b"]["done"] == 3000
    models = requests.get(base + "/api/models", headers=h, timeout=10).json()["models"]
    assert models[0]["name"] == "qwen3:4b" and models[0]["tools"] is True
    st = requests.post(base + "/api/models/use", json={"name": "qwen3:4b", "role": "quick"}, headers=h, timeout=10).json()
    assert st["settings"]["quick_model"] == "qwen3:4b" and st["settings"]["preset"] == ""
    left = requests.post(base + "/api/models/delete", json={"name": "qwen3:4b"}, headers=h, timeout=10).json()
    assert left["models"] == []
    bad = requests.post(base + "/api/models/pull", json={"name": "two words"}, headers=h, timeout=10)
    assert bad.status_code == 409


def test_ollama_test_keys_and_engine_routes(ollama_server, fake_ollama_url):
    srv, base, core, store = ollama_server
    h = {app.TOKEN_HEADER: srv.token}
    assert requests.post(base + "/api/ollama-test", json={"url": fake_ollama_url}, headers=h, timeout=10).json()["ok"]
    assert requests.post(base + "/api/ollama-test", json={"url": "file:///etc"}, headers=h, timeout=10).status_code == 400
    assert requests.post(base + "/api/ollama-test", json={"url": "http://169.254.169.254"}, headers=h, timeout=10).status_code == 400
    assert requests.post(base + "/api/ollama-test", json={"url": "http://user:pass@localhost:11434"}, headers=h, timeout=10).status_code == 400
    assert requests.post(base + "/api/keys", json={"provider": "brave", "key": "b-1"}, headers=h, timeout=10).json()["saved"]
    assert store["brave_api_key"] == "b-1" and app.web_key() == "b-1"
    assert requests.get(base + "/api/state", headers=h, timeout=10).json()["keys"]["brave"] is True
    assert requests.post(base + "/api/keys", json={"provider": "nope", "key": "k"}, headers=h, timeout=10).status_code == 400
    assert requests.post(base + "/api/engine/explode", headers=h, timeout=10).status_code == 404

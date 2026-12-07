"""Stage 13: Library screen (folder, index with progress, manuals table) and the first-run setup download."""
import shutil
import time

import pytest
import requests

import app


def _wait(base, h, key, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = requests.get(base + "/api/state", headers=h, timeout=10).json()
        task = st[key]
        if task and task.get("finished"):
            return st
        time.sleep(0.1)
    raise AssertionError(f"{key} did not finish")


@pytest.fixture
def lib_server(tmp_path, monkeypatch, embedder, _sample_pdf):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "home"))
    core = app.Core(home=tmp_path / "home")
    core.library = app.Library(tmp_path / "home", embedder)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    yield srv, base, core, folder
    srv.stop()
    core.library.close()


def test_index_folder_with_progress_and_manuals(lib_server):
    srv, base, core, folder = lib_server
    h = {app.TOKEN_HEADER: srv.token}
    assert requests.get(base + "/api/library", headers=h, timeout=10).json()["manuals"] == []
    r = requests.post(base + "/api/library/index", json={"folder": str(folder)}, headers=h, timeout=10)
    assert r.json() == {"started": True}
    st = _wait(base, h, "index_task")
    t = st["index_task"]
    assert t["error"] is None and t["pct"] == 100 and t["report"]["added"] == ["sample.pdf"]
    assert t["text"].startswith("Done: 1 added") and st["settings"]["pdf_folder"] == str(folder)
    lib = requests.get(base + "/api/library", headers=h, timeout=10).json()
    assert lib["folder"] == str(folder) and lib["stats"]["files"] == 1
    assert lib["manuals"][0]["file"] == "sample.pdf" and lib["manuals"][0]["pages"] == 2
    assert lib["manuals"][0]["diagram_pages"] == 1 and lib["manuals"][0]["indexed"]
    # a second run with nothing new says so
    requests.post(base + "/api/library/index", json={}, headers=h, timeout=10)
    assert _wait(base, h, "index_task")["index_task"]["text"] == "Done: no new or changed PDFs."


def test_index_rejects_missing_folder_and_picker_fallback(lib_server, tmp_path):
    srv, base, core, folder = lib_server
    h = {app.TOKEN_HEADER: srv.token}
    bad = requests.post(base + "/api/library/index", json={"folder": str(tmp_path / "nope")}, headers=h, timeout=10)
    assert bad.status_code == 409 and "doesn't exist" in bad.json()["error"]
    assert requests.post(base + "/api/pick-folder", json={}, headers=h, timeout=10).status_code == 501
    srv.pick_folder = lambda: str(folder)
    assert requests.post(base + "/api/pick-folder", json={}, headers=h, timeout=10).json() == {"folder": str(folder)}


def test_setup_done_is_a_setting(lib_server):
    srv, base, core, _ = lib_server
    h = {app.TOKEN_HEADER: srv.token}
    st = requests.post(base + "/api/settings", json={"setup_done": True}, headers=h, timeout=10).json()
    assert st["settings"]["setup_done"] is True and app.load_settings().setup_done is True


def test_setup_download_pulls_missing_role_models(tmp_path, monkeypatch, fake_ollama_url):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    requests.post(fake_ollama_url + "/_config", json={"models": {"qwen3:8b-q8_0": {"size": 9}}}, timeout=5)
    core = app.Core(home=tmp_path)
    core.set_settings(app.replace(app.apply_html_preset(core.get_settings(), "both"), provider="ollama",
                                  ollama_url=fake_ollama_url))
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    h = {app.TOKEN_HEADER: srv.token}
    try:
        assert requests.post(base + "/api/setup/download", json={}, headers=h, timeout=10).json() == {"started": True}
        items = {i["name"]: i for i in _wait(base, h, "setup_task")["setup_task"]["items"]}
        assert set(items) == {app._Q4, "qwen3:8b-q8_0"}  # no engine item with your own Ollama
        assert items[app._Q4]["status"] == "downloaded" and items[app._Q4]["pct"] == 100
        assert items["qwen3:8b-q8_0"]["status"] == "already downloaded"
        names = [m["name"] for m in requests.get(base + "/api/models", headers=h, timeout=10).json()["models"]]
        assert app._Q4 in names
    finally:
        srv.stop()
        core.library.close()

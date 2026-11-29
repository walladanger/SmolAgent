import json
import sys
import time

import gradio as gr
import pytest
import requests

import app
from app import (NO_TOOLS_WARNING, SEARCH_FALLBACK, THEMES, ChatState, PullManager, build_ui, chat_send,
                 installed_rows, main, parse_args, save_ui_settings, search_models)


def test_build_ui_has_three_tabs(core_with_sample):
    labels = [b.label for b in build_ui(core_with_sample).blocks.values() if isinstance(b, gr.Tab)]
    assert labels == ["Chat", "Library", "Settings"]


def test_themes():
    assert list(THEMES) == ["Soft", "Default", "Ocean", "Monochrome"]
    for make in THEMES.values():
        assert isinstance(make(), gr.themes.ThemeClass)


def test_selftest_returns_zero_and_logs(tmp_home):
    assert main(["--selftest"]) == 0
    assert "selftest OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_selftest_restores_env_and_uses_temp_home(tmp_home, monkeypatch):
    import os
    before = os.environ["SMOLAGENT_HOME"]
    assert main(["--selftest"]) == 0
    assert os.environ["SMOLAGENT_HOME"] == before
    assert not (tmp_home / "index.db").exists()  # work happened in a temp dir, not the real one


def test_selftest_survives_no_stdout(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert main(["--selftest"]) == 0
    assert (tmp_home / "logs" / "app.log").exists()


def test_selftest_reports_failure(tmp_home, monkeypatch):
    monkeypatch.setattr(app.Library, "search", lambda self, q, k=8: [])
    assert main(["--selftest"]) == 1
    assert "selftest FAILED" in (tmp_home / "logs" / "selftest.log").read_text()


def test_parse_args():
    a = parse_args(["--engine-selftest", "--model", "tiny:1b"])
    assert a.engine_selftest and a.model == "tiny:1b" and not a.selftest and not a.no_window
    assert parse_args([]).model == app.ENGINE_SELFTEST_MODEL
    assert parse_args(["--no-window"]).no_window


def drain(gen):
    return list(gen)


def test_chat_flow_steps_answer_gallery(core_with_sample):
    chat = ChatState(core_with_sample.new_session())
    frames = drain(chat_send(core_with_sample, "How do I remove the brake caliper?", chat))
    msgs, box, _ = frames[-1]
    assert box == ""
    assert msgs[0] == {"role": "user", "content": "How do I remove the brake caliper?"}
    steps = msgs[1]
    assert steps["metadata"]["title"] == "searched 1 time · read 0 pages"
    assert 'searched "remove caliper"' in steps["content"]
    assert "sample.pdf, p.1" in msgs[2]["content"]
    gallery = msgs[3]["content"]
    assert isinstance(gallery, gr.Gallery) and msgs[3]["role"] == "assistant"
    assert len(gallery.value) == 2  # p.1 and p.2 thumbnails
    assert len(frames) >= 3  # streamed: step arrives before the answer


def test_chat_error_event_is_prefixed(tmp_home):
    core = app.Core(home=tmp_home)  # empty library
    chat = ChatState(core.new_session())
    msgs, _, _ = drain(chat_send(core, "hello", chat))[-1]
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].startswith("⚠️ ")
    assert app.EMPTY_LIBRARY_TEXT in msgs[-1]["content"]


def test_chat_blank_question_is_ignored(core_with_sample):
    chat = ChatState(core_with_sample.new_session())
    frames = drain(chat_send(core_with_sample, "   ", chat))
    assert frames[-1][0] == []


def wait(pm, timeout=20):
    end = time.time() + timeout
    while pm.active() and time.time() < end:
        time.sleep(0.05)
    assert not pm.active()


@pytest.fixture
def ext_core(tmp_home, fake_ollama_url):
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.ollama_url = "ollama", fake_ollama_url
    core.set_settings(s)
    return core


def test_pull_manager_pulls_and_lists(ext_core):
    pm = PullManager(ext_core)
    assert pm.start("tiny:1b") == ""
    wait(pm)
    assert "Pulled tiny:1b" in pm.message and NO_TOOLS_WARNING not in pm.message
    rows = installed_rows(ext_core)
    assert ["tiny:1b", "0.00", "✓"] in rows


def test_pull_manager_warns_when_no_tools(ext_core):
    pm = PullManager(ext_core)
    pm.start("notools:1b")
    wait(pm)
    assert NO_TOOLS_WARNING in pm.message


def test_pull_manager_cancel(ext_core, monkeypatch):
    def slow_pull(self, name, cancel=None):
        for i in range(200):
            if cancel.is_set():
                yield app.PullProgress("cancelled", i, 200)
                return
            yield app.PullProgress("pulling", i, 200)
            time.sleep(0.02)

    monkeypatch.setattr(app.Models, "pull", slow_pull)
    pm = PullManager(ext_core)
    assert pm.start("tiny:1b") == ""
    time.sleep(0.2)
    assert pm.active() and "tiny:1b" in pm.progress_html()
    pm.cancel.set()
    wait(pm)
    assert "ancelled" in pm.message


def test_pull_manager_shows_engine_error_not_traceback(tmp_home):
    core = app.Core(home=tmp_home)  # engine provider, engine not running
    pm = PullManager(core)
    msg = pm.start("x:1b")
    assert "Engine" in msg or "engine" in msg
    assert "Traceback" not in msg and not pm.active()


def test_pull_manager_rejects_empty_name(ext_core):
    assert PullManager(ext_core).start("  ") != ""


def test_search_models_fallback_when_empty(ext_core, monkeypatch):
    monkeypatch.setattr(app.Models, "search_library", lambda self, q, timeout=10: [])
    rows, note = search_models(ext_core, "qwen")
    assert rows == [] and note == SEARCH_FALLBACK


def test_search_models_rows(ext_core, monkeypatch):
    lm = app.LibraryModel("qwen3", "Qwen 3 models", ["tools"], ["0.6b", "8b"])
    monkeypatch.setattr(app.Models, "search_library", lambda self, q, timeout=10: [lm])
    rows, note = search_models(ext_core, "qwen")
    assert rows == [["qwen3", "0.6b, 8b", "Qwen 3 models"]] and note == ""


def test_save_settings_keeps_key_out_of_config(tmp_home, monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda svc, user, pw: store.update({(svc, user): pw}))
    core = app.Core(home=tmp_home)
    msg, key_box = save_ui_settings(core, "Cloud", 11435, "", "http://localhost:11434", "m", "gpt-x", "sk-secret", "Ocean")
    assert store == {("SmolAgent", "cloud_api_key"): "sk-secret"}
    assert key_box == ""
    assert "sk-secret" not in (tmp_home / "config.json").read_text()
    s = json.loads((tmp_home / "config.json").read_text())
    assert s["provider"] == "cloud" and s["theme"] == "Ocean" and s["cloud_model"] == "gpt-x"
    assert "sk-secret" not in msg


def test_save_settings_blank_key_does_not_touch_keyring(tmp_home, monkeypatch):
    monkeypatch.setattr(app.keyring, "set_password", lambda *a: pytest.fail("keyring touched"))
    core = app.Core(home=tmp_home)
    save_ui_settings(core, "Built-in engine", 11435, "", "http://localhost:11434", "m", "", "", "Soft")


def test_ui_serves_over_http(core_with_sample):
    demo = build_ui(core_with_sample)
    _, url, _ = demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True, ssr_mode=False)
    try:
        assert requests.get(url, timeout=10).status_code == 200
        cfg = requests.get(url.rstrip("/") + "/config", timeout=10).json()
        tabs = [c["props"].get("label") for c in cfg["components"] if c["type"] == "tabitem"]
        assert tabs == ["Chat", "Library", "Settings"]
    finally:
        demo.close()


def test_streaming_handlers_are_generator_functions(core_with_sample):
    import inspect
    demo = build_ui(core_with_sample)
    names = {fn.fn.__name__: inspect.isgeneratorfunction(fn.fn) for fn in demo.fns.values()}
    for n in ("send_handler", "index_handler", "run"):
        assert names[n], n

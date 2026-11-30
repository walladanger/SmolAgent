import json
import sys
import threading
import time
import types

import gradio as gr
import pytest
import requests

import app
from app import (NO_TOOLS_WARNING, SEARCH_FALLBACK, THEMES, ChatState, IndexJob, PullManager, build_ui, chat_send,
                 cloud_test, delete_model, engine_action, gpu_choices, index_run, index_view, installed_rows,
                 load_times_md, main, parse_args, preset_b_interactive, preset_values, pull_view, role_model_choices,
                 save_ui_settings, search_models, selected_tab, status_view, use_model)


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


def test_gui_selftest_skipped_off_windows(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert main(["--gui-selftest"]) == 0
    assert "skipped (not Windows)" in (tmp_home / "logs" / "selftest.log").read_text()


def test_gui_selftest_reports_import_failure(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(app, "_gui_selftest_body", lambda: (_ for _ in ()).throw(ImportError("no clr")))
    assert main(["--gui-selftest"]) == 1
    assert "gui-selftest FAILED" in (tmp_home / "logs" / "selftest.log").read_text()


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


# ---- status line ----
def test_status_view_no_model_shows_button_and_polls_fast(ext_core):
    text, show, every = status_view(ext_core, PullManager(ext_core))
    assert text == "Not installed: qwen3:8b. Click Pull role models." and show is True and every == app.STATUS_FAST == 3


def test_status_view_ok_hides_button_and_polls_slow(ext_core):
    pm = PullManager(ext_core)
    pm.start("tiny:1b")
    wait(pm)
    text, show, every = status_view(ext_core, pm)
    s = ext_core.get_settings()
    s.thorough_model = s.quick_model = "tiny:1b"
    ext_core.set_settings(s)
    text, show, every = status_view(ext_core, pm)
    assert "Thorough tiny:1b" in text and show is False and every == app.STATUS_SLOW


def test_status_view_hides_button_while_pulling(ext_core, monkeypatch):
    pm = PullManager(ext_core)
    monkeypatch.setattr(pm, "active", lambda: True)
    pm.name = "x"
    text, show, every = status_view(ext_core, pm)
    assert show is False and "pulling x" in text and every == 3


def test_pull_view_refreshes_rows_once_when_done(ext_core):
    pm = PullManager(ext_core)
    pm.start("tiny:1b")
    wait(pm)
    html, msg, rows, active = pull_view(ext_core, pm)
    assert "Pulled tiny:1b" in msg and ["tiny:1b", "0.00", "✓"] in rows and active is False
    _, _, rows2, _ = pull_view(ext_core, pm)
    assert not isinstance(rows2, list)  # second poll: gr.skip(), not a re-read


# ---- model actions ----
def test_delete_model_removes_it(ext_core):
    pm = PullManager(ext_core)
    pm.start("tiny:1b")
    wait(pm)
    assert delete_model(ext_core, "tiny:1b") == "Deleted tiny:1b."
    assert installed_rows(ext_core) == []


def test_delete_model_error_is_text(tmp_home):
    msg = delete_model(app.Core(home=tmp_home), "x:1b")  # engine not running
    assert "Couldn't delete" in msg and "Traceback" not in msg


# ---- engine buttons ----
def test_engine_action_error_path_shows_text(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)

    def boom(*a, **k):
        raise app.EngineError("download failed: offline")

    monkeypatch.setattr(core.engine, "install", boom)
    out = list(engine_action(core, "install"))
    assert out[-1] == "download failed: offline" and "Traceback" not in out[-1]


def test_engine_action_start_error_path(tmp_home):
    out = list(engine_action(app.Core(home=tmp_home), "start"))
    assert out[0] == "Working…" and out[-1]  # not installed: a message, not an exception


def test_engine_action_install_streams_progress(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)

    def fake_install(version, progress=None, phase=None):
        progress("ollama.zip", 50, 100)
        time.sleep(0.3)
        progress("ollama.zip", 100, 100)

    monkeypatch.setattr(core.engine, "install", fake_install)
    out = list(engine_action(core, "install"))
    assert any("Downloading ollama.zip… " in o for o in out) and out[-1] == "Engine installed."


# ---- library ----
@pytest.fixture
def sample_folder(tmp_path):
    f = tmp_path / "pdfs"
    f.mkdir()
    app.make_sample_pdf(f / "sample.pdf")
    return f


def test_index_run_streams_then_summarises(tmp_home, sample_folder):
    core = app.Core(home=tmp_home)
    frames = list(index_run(core, str(sample_folder)))
    assert any(f[0] == "Indexing sample.pdf (1/1)" for f in frames)
    status, stats, log = frames[-1]
    assert status == "Done." and "1 manual" in stats
    assert "Added 1, updated 0, removed 0, skipped 0." in log and "+ sample.pdf" in log
    assert core.get_settings().pdf_folder == str(sample_folder)


def test_index_run_bad_folder_is_text(tmp_home):
    frames = list(index_run(app.Core(home=tmp_home), "/no/such/folder"))
    assert frames[-1][0] == "Pick an existing folder first."


def test_index_run_failure_is_text(tmp_home, sample_folder, monkeypatch):
    core = app.Core(home=tmp_home)

    def boom(folder, progress=None):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(core.library, "index_folder", boom)
    status = list(index_run(core, str(sample_folder)))[-1][0]
    assert status == "Indexing failed: disk on fire"


# ---- first-run indexing visible in the UI ----
def test_first_run_index_progress_visible_and_library_tab_selected(tmp_home, sample_folder, monkeypatch):
    import threading
    core = app.Core(home=tmp_home)
    gate = threading.Event()

    def fake_index(folder, progress=None):
        progress("a.pdf", 1, 2)
        gate.wait(10)
        progress("b.pdf", 2, 2)
        return app.IndexReport(["a.pdf", "b.pdf"], [], [], [("c.pdf", "encrypted")], [("a.pdf", 3)])

    monkeypatch.setattr(core, "index_folder", lambda folder, progress=None: fake_index(folder, progress))
    job = IndexJob(core)
    assert selected_tab(job) == "chat" and index_view(core, job) is None
    job.start(str(sample_folder))
    end = time.time() + 5
    while "(1/2)" not in job.text and time.time() < end:
        time.sleep(0.02)
    assert index_view(core, job)[0] == "Indexing a.pdf (1/2)"
    assert selected_tab(job) == "library"
    gate.set()
    end = time.time() + 5
    while job.active() and time.time() < end:
        time.sleep(0.02)
    status, _, log = index_view(core, job)
    assert status == "Done."
    assert "Added 2, updated 0, removed 0, skipped 1." in log and "skipped c.pdf: encrypted" in log
    assert "1 pages had no readable text" in log
    assert selected_tab(job) == "chat" and index_view(core, job) is None  # shown once


def test_first_run_index_failure_is_text(tmp_home, sample_folder, monkeypatch):
    core = app.Core(home=tmp_home)
    monkeypatch.setattr(core, "index_folder", lambda f, progress=None: (_ for _ in ()).throw(OSError("nope")))
    job = IndexJob(core)
    job.start(str(sample_folder))
    end = time.time() + 5
    while job.active() and time.time() < end:
        time.sleep(0.02)
    assert index_view(core, job)[0] == "Indexing failed: nope"


def test_background_startup_runs_first_index(tmp_home, sample_folder):
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.pdf_folder = "cloud", str(sample_folder)  # cloud: no engine thread
    core.set_settings(s)
    job = IndexJob(core)
    app._background_startup(core, job)
    end = time.time() + 60
    while (job.active() or not job.log) and time.time() < end:
        time.sleep(0.05)
    assert "Added 1" in job.log and core.library.page_counts() == {"sample.pdf": 2}


# ---- final fix wave ----
def test_selftest_closes_index_before_temp_cleanup(tmp_home, strict_tempdir):
    assert main(["--selftest"]) == 0
    assert "selftest OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_core_shutdown_closes_library(tmp_home):
    from conftest import HAS_PROC_FD, open_files_under
    core = app.Core(home=tmp_home)
    core.library.stats()
    core.shutdown()
    if HAS_PROC_FD:
        assert open_files_under(tmp_home) == []
    with pytest.raises(Exception):
        core.library.stats()


def test_engine_buttons_show_busy_text_and_info_is_live(tmp_home, monkeypatch):
    import threading
    core = app.Core(home=tmp_home)
    gate, release = threading.Event(), threading.Event()

    def slow_install(version, progress=None, phase=None):
        gate.set()
        release.wait(10)
        return version
    monkeypatch.setattr(core.engine, "install", slow_install)
    t = threading.Thread(target=core.install_engine)
    t.start()
    try:
        assert gate.wait(5)
        for action in ("install", "start", "update"):
            assert list(engine_action(core, action)) == ["Engine is already installing."]
        assert app.engine_info(core).endswith("· installing…")
        assert core.status().text == "Downloading the engine… (0%)"
    finally:
        release.set()
        t.join(10)
    assert app.engine_info(core).endswith("· stopped")


def test_status_timer_refreshes_engine_info(tmp_home):
    core = app.Core(home=tmp_home)
    demo = build_ui(core)
    tick = next(f for f in demo.fns.values() if f.fn.__name__ == "tick")
    out = tick.fn()
    assert out[-1] == app.engine_info(core) and out[-1].startswith("Installed: not installed")
    infos = [c for c in tick.outputs if isinstance(c, gr.Markdown) and str(c.value).startswith("Installed:")]
    assert len(infos) == 1


def test_engine_action_install_when_installed_says_so(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)
    monkeypatch.setattr(core.engine, "is_installed", lambda version=None: True)
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v0.40.9")
    monkeypatch.setattr(core.engine, "install", lambda *a, **k: pytest.fail("no reinstall"))
    assert list(engine_action(core, "install"))[-1] == "Engine v0.40.9 is already installed."


# ---- I7(a) / M14: page-level progress names the file being read ----
def test_progress_text_page_level():
    assert app._progress_text("a.pdf", 0, 2, 3, 40) == "Indexing a.pdf — page 3/40 (1/2 files)"
    assert app._progress_text("a.pdf", 1, 2) == "Indexing a.pdf (1/2)"


def test_index_run_and_first_run_show_page_progress(tmp_home, sample_folder, monkeypatch):
    import threading
    core = app.Core(home=tmp_home)
    gate = threading.Event()

    def fake_index(folder, progress=None):
        progress("b.pdf", 1, 2, 7, 40)
        gate.wait(5)
        return app.IndexReport([], [], [], [], [])

    monkeypatch.setattr(core, "index_folder", fake_index)
    job = IndexJob(core)
    job.start(str(sample_folder))
    end = time.time() + 5
    while "page" not in job.text and time.time() < end:
        time.sleep(0.02)
    assert job.text == "Indexing b.pdf — page 7/40 (2/2 files)"
    gate.set()
    frames = list(index_run(core, str(sample_folder)))
    assert ("Indexing b.pdf — page 7/40 (2/2 files)" in [f[0] for f in frames])


def test_index_run_real_folder_reports_pages(tmp_home, sample_folder, monkeypatch):
    seen = []
    real = app._progress_text
    monkeypatch.setattr(app, "_progress_text", lambda *a: seen.append(a) or real(*a))
    list(index_run(app.Core(home=tmp_home), str(sample_folder)))
    assert ("sample.pdf", 0, 1, 2, 2) in seen and ("sample.pdf", 1, 1) in seen


# ---- I9: every startup re-runs the (cheap, incremental) index ----
def test_background_startup_reindexes_non_empty_library(sample_home, monkeypatch):
    import threading
    from conftest import ScriptedModel
    folder = sample_home.parent / "pdfs"  # where sample_home was indexed from
    core = app.Core(home=sample_home, model=ScriptedModel())
    s = core.get_settings()
    s.provider, s.pdf_folder = "cloud", str(folder)
    core.set_settings(s)
    assert core.library.page_counts()
    calls, gate = [], threading.Event()
    real = core.index_folder

    def spy(f, progress=None):
        calls.append(f)
        gate.wait(5)
        return real(f, progress)

    monkeypatch.setattr(core, "index_folder", spy)
    job = IndexJob(core)
    app._background_startup(core, job)
    try:
        end = time.time() + 5
        while not calls and time.time() < end:
            time.sleep(0.02)
        assert calls == [str(folder)] and job.active()
        assert selected_tab(job) == "chat"  # not a first run: stay on Chat
    finally:
        gate.set()
    end = time.time() + 30
    while job.active() and time.time() < end:
        time.sleep(0.05)
    assert "Added 0, updated 0, removed 0, skipped 0." in job.log


def test_models_folder_has_sharing_note(tmp_home):
    demo = build_ui(app.Core(home=tmp_home))
    boxes = [b for b in demo.blocks.values() if isinstance(b, gr.Textbox) and b.label == "Models folder"]
    assert len(boxes) == 1 and boxes[0].info == app.MODELS_DIR_NOTE
    assert app.MODELS_DIR_NOTE == ("Pointing this at your normal Ollama folder shares models: "
                                   "deleting here deletes there too.")


def test_engine_action_shows_install_phases(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)

    def fake_install(version, progress=None, phase=None):
        progress("ollama.zip", 100, 100)
        time.sleep(0.3)
        phase("Verifying the engine…")
        time.sleep(0.3)
        phase("Unpacking the engine…")
        time.sleep(0.3)

    monkeypatch.setattr(core.engine, "install", fake_install)
    out = list(engine_action(core, "install"))
    assert "Verifying the engine…" in out and "Unpacking the engine…" in out and out[-1] == "Engine installed."


# ---- I10 / M10: engine smoke test fails only on mechanics; engine.log survives the temp home ----
def test_check_engine_selftest_classifies_events():
    pc = {"sample.pdf": 2}
    step = app.Event("step", 'searched "caliper"')
    good = app.Event("answer", "Remove the caliper bolts (sample.pdf, p.1).")
    assert app.check_engine_selftest([step, good], pc) == ([], [])
    fails, warns = app.check_engine_selftest([step, app.Event("answer", "Undo two bolts.")], pc)
    assert fails == [] and warns == ["the answer doesn't mention the caliper", "the answer cites no manual page"]
    fails, _ = app.check_engine_selftest([good], pc)
    assert fails == ["no tool was executed (no step events)"]
    fails, _ = app.check_engine_selftest([step, app.Event("error", "Couldn't get an answer")], pc)
    assert fails == ["the run didn't end in an answer: Couldn't get an answer"]
    fails, _ = app.check_engine_selftest([], pc)
    assert fails == ["no tool was executed (no step events)", "the run didn't end in an answer: no events"]


@pytest.fixture
def fake_engine_selftest(tmp_home, release_server, monkeypatch):
    """--engine-selftest wiring with fakes: the engine installs for real from the fake release server,
    runs as fake_ollama, and the agent's model is scripted (its answer never says 'caliper')."""
    from conftest import CITES_P1_P2, FAKE_OLLAMA, ScriptedModel
    monkeypatch.setattr(app, "ENGINE_PINNED", "v9.9.9")
    monkeypatch.setattr(app, "has_amd_gpu", lambda: False)
    monkeypatch.setattr(app.Engine, "command", lambda self: [sys.executable, str(FAKE_OLLAMA), "{port}"])
    real_core, made = app.Core, []

    def make_core(home=None, model=None, engine=None):
        c = real_core(home=home, model=ScriptedModel(answer=CITES_P1_P2))
        c.engine.base_url = release_server.url
        made.append(c)
        return c

    monkeypatch.setattr(app, "Core", make_core)
    return types.SimpleNamespace(made=made, core_cls=real_core)


def test_engine_selftest_end_to_end_with_fakes(tmp_home, fake_engine_selftest, strict_tempdir):
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 0
    log = (tmp_home / "logs" / "selftest.log").read_text()
    assert "engine-selftest OK" in log
    assert "engine-selftest WARNING: the answer doesn't mention the caliper" in log
    assert (tmp_home / "logs" / "engine.log").exists()  # copied out of the temp home (M10)
    assert not fake_engine_selftest.made[0].engine.running()


def test_engine_selftest_fails_when_no_tool_runs(tmp_home, fake_engine_selftest, monkeypatch):
    monkeypatch.setattr(fake_engine_selftest.core_cls, "_step_text", staticmethod(lambda call: None))  # no steps
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 1
    assert "no tool was executed" in (tmp_home / "logs" / "selftest.log").read_text()


# ---- M1: an engine start failure shows the log tail and path in Settings ----
def test_engine_start_failure_shows_log_tail_and_path(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)
    lines = "; ".join(f"print('line {i}')" for i in range(30))
    monkeypatch.setattr(core.engine, "command", lambda: [sys.executable, "-c", f"{lines}; raise SystemExit(3)"])
    out = list(engine_action(core, "start"))[-1]
    log = tmp_home / "logs" / "engine.log"
    assert out.startswith("Engine exited early (code 3).\n\n```\n")
    assert "line 29" in out and "line 9\n" not in out  # the last 20 lines, not the first
    assert out.endswith(f"\n```\n\nLog: `{log}`")


def test_selftest_logs_agent_roundtrip_step(tmp_home):
    assert main(["--selftest"]) == 0
    assert "selftest step agent-roundtrip OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_agent_roundtrip_restores_env(lib_with_sample, monkeypatch):
    import os
    monkeypatch.setenv("OLLAMA_API_BASE", "http://before:1")
    app._agent_roundtrip(lib_with_sample)
    assert os.environ["OLLAMA_API_BASE"] == "http://before:1"
    monkeypatch.delenv("OLLAMA_API_BASE")
    app._agent_roundtrip(lib_with_sample)
    assert "OLLAMA_API_BASE" not in os.environ


def test_selftest_fails_loudly_when_litellm_is_missing(tmp_home, monkeypatch):
    def boom(*a, **k):
        raise ImportError("Please install 'litellm' extra to use LiteLLMModel")
    monkeypatch.setattr(app, "build_model", boom)
    assert main(["--selftest"]) == 1
    assert "litellm" in (tmp_home / "logs" / "selftest.log").read_text()


def test_selftest_fails_loudly_when_agent_prompts_are_missing(tmp_home, monkeypatch):
    def no_prompts(*a, **k):  # what the frozen exe hit on Windows CI
        raise ModuleNotFoundError("No module named 'smolagents.prompts'")
    monkeypatch.setattr(app, "build_agent", no_prompts)
    assert main(["--selftest"]) == 1
    assert "smolagents.prompts" in (tmp_home / "logs" / "selftest.log").read_text()


def test_agent_roundtrip_fails_when_no_tool_runs(lib_with_sample, monkeypatch):
    class NoSearch(app.SearchManualsTool):
        def forward(self, query, k=None):
            return 'No matches for "x".'
    monkeypatch.setattr(app, "SearchManualsTool", NoSearch)
    with pytest.raises(AssertionError, match="search_manuals"):
        app._agent_roundtrip(lib_with_sample)


# ---- Task 5: role-aware startup, engine selftest, banner button ----
def _wait_for(pred, secs=10):
    end = time.time() + secs
    while not pred() and time.time() < end:
        time.sleep(0.02)
    return pred()


def test_background_startup_preloads_on_ollama(tmp_home, fake_ollama_url):
    import requests
    requests.post(fake_ollama_url + "/_config", json={"models": {"a:1": {}, "b:1": {}}}, timeout=5)
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.ollama_url, s.thorough_model, s.quick_model = "ollama", fake_ollama_url, "a:1", "b:1"
    core.set_settings(s)
    app._background_startup(core, IndexJob(core))
    assert _wait_for(lambda: set(core.load_times) == {"thorough", "quick"})


def test_background_startup_skips_preload_when_role_model_missing(tmp_home, fake_ollama_url):
    import requests
    requests.post(fake_ollama_url + "/_config", json={"models": {"a:1": {}}}, timeout=5)
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.ollama_url, s.thorough_model, s.quick_model = "ollama", fake_ollama_url, "a:1", "b:1"
    core.set_settings(s)
    app._background_startup(core, IndexJob(core))
    time.sleep(0.5)
    assert requests.get(fake_ollama_url + "/_generates", timeout=5).json()["generates"] == []


def test_pull_button_pulls_first_missing_role_model(ext_core):
    s = ext_core.get_settings()
    s.thorough_model, s.quick_model = "tiny:1b", "other:1b"
    ext_core.set_settings(s)
    assert ext_core.missing_role_models() == ["tiny:1b", "other:1b"]
    _, show, _ = status_view(ext_core, PullManager(ext_core))
    assert show is True


def test_engine_selftest_sets_both_roles(tmp_home, monkeypatch):
    seen = []

    class FakeCore:
        def __init__(self, *a, **k):
            self.settings = app.Settings()
            self.engine = types.SimpleNamespace(running=lambda: False)
            self.library = types.SimpleNamespace(page_counts=lambda: {"sample.pdf": 2})

        def install_engine(self): pass
        def start_engine(self): pass
        def models(self): return types.SimpleNamespace(pull=lambda m: iter([types.SimpleNamespace(status="success")]))
        def get_settings(self): return app.Settings()
        def set_settings(self, s): seen.append(s)
        def index_folder(self, f): pass
        def new_session(self): return None
        def ask(self, q, sess, mode="auto"):
            seen.append(mode)
            yield app.Event("step", 'searched "x"')
            yield app.Event("answer", "Remove the caliper (sample.pdf, p.1).")
        def shutdown(self): pass

    monkeypatch.setattr(app, "Core", FakeCore)
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 0
    s = next(x for x in seen if isinstance(x, app.Settings))
    assert s.thorough_model == s.quick_model == "tiny:1b" and s.roles_set is True and "thorough" in seen


# ---- Task 6: settings and chat UI ----
class InlineThread:
    """Stands in for threading.Thread: runs the target at start(), so tests need no sleeping."""
    started: list = []

    def __init__(self, target=None, args=(), kwargs=None, daemon=None, **_):
        self.target, self.args, self.kwargs, self.daemon = target, args, kwargs or {}, daemon

    def start(self):
        InlineThread.started.append(self)
        self.target(*self.args, **self.kwargs)


def _gpu_core(tmp_home):
    gpus = [app.GpuInfo("GPU-3090", "NVIDIA GeForce RTX 3090", 24576, "4", "8", False),
            app.GpuInfo("GPU-4070", "NVIDIA GeForce RTX 4070", 12282, "4", "16", True)]
    core = app.Core(home=tmp_home, detect=lambda: gpus)
    core._apply_gpus()
    return core


def test_gpu_choices_labels(tmp_home):
    core = _gpu_core(tmp_home)
    assert gpu_choices(core) == [("NVIDIA GeForce RTX 3090 · 24 GB · PCIe 4.0 x8", "GPU-3090"),
                                 ("NVIDIA GeForce RTX 4070 · 12 GB · PCIe 4.0 x16 · 🖥", "GPU-4070")]
    assert gpu_choices(app.Core(home=tmp_home / "other")) == []


def test_save_no_gpu_ticked_means_cpu_only(tmp_home):
    core = _gpu_core(tmp_home)
    msg = save_ui_settings(core, {"gpus": [], "cpu_only": False})
    assert "No GPU ticked, so CPU only is on." in msg
    assert core.get_settings().cpu_only is True
    assert json.loads((tmp_home / "config.json").read_text())["cpu_only"] is True


def test_save_keeps_absent_gpus_and_replaces_present_ones(tmp_home):
    core = _gpu_core(tmp_home)
    s = core.get_settings()
    s.gpus = ["GPU-gone", "GPU-3090", "GPU-4070"]
    core.set_settings(s)
    save_ui_settings(core, {"gpus": ["GPU-4070"]})
    assert core.get_settings().gpus == ["GPU-4070", "GPU-gone"] and core.get_settings().cpu_only is False


def test_save_all_ticked_with_default_keeps_all_gpus_mode(tmp_home):
    core = _gpu_core(tmp_home)
    s = core.get_settings()
    s.gpus = None
    core.set_settings(s)
    save_ui_settings(core, {"gpus": ["GPU-3090", "GPU-4070"]})
    assert core.get_settings().gpus is None


def test_save_roles_and_preload_started(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)
    calls = []
    monkeypatch.setattr(core, "preload_roles", lambda: calls.append(1))
    monkeypatch.setattr(app.threading, "Thread", InlineThread)
    InlineThread.started.clear()
    msg = save_ui_settings(core, {"quick_model": "small:1b", "quick_provider": "local", "quick_think": True})
    assert msg.startswith("Saved.")
    s = core.get_settings()
    assert app.role(s, "quick") == ("local", "small:1b", True)
    assert calls == [1] and InlineThread.started[0].daemon is True
    save_ui_settings(core, {"theme": "Ocean"})  # theme only: nothing to reload
    assert calls == [1] and core.get_settings().theme == "Ocean"
    save_ui_settings(core, {"num_ctx": 8192})
    assert calls == [1, 1] and core.get_settings().num_ctx == 8192


def test_save_cloud_role_without_model_is_kept_and_explained(tmp_home):
    core = app.Core(home=tmp_home)
    msg = save_ui_settings(core, {"thorough_provider": "anthropic", "thorough_model": ""})
    assert "Thorough: pick a model first." in msg
    assert app.role(core.get_settings(), "thorough")[0] == "local"


def test_save_backend_port_dir_url(tmp_home):
    core = app.Core(home=tmp_home)
    save_ui_settings(core, {"backend": "External Ollama", "port": 12000, "models_dir": " D:/m ",
                            "ollama_url": "http://h:1", "kv_cache": "q8_0"})
    s = core.get_settings()
    assert (s.provider, s.engine_port, s.engine_models_dir, s.ollama_url, s.kv_cache) == \
        ("ollama", 12000, "D:/m", "http://h:1", "q8_0")


def test_save_cloud_key_goes_to_keyring_not_config(tmp_home, monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda svc, user, pw: store.update({(svc, user): pw}))
    core = app.Core(home=tmp_home)
    msg = save_ui_settings(core, {"anthropic_key": "sk-secret", "openai_key": "", "theme": "Ocean"})
    assert store == {("SmolAgent", "anthropic_api_key"): "sk-secret"}
    assert "sk-secret" not in (tmp_home / "config.json").read_text() and "sk-secret" not in msg
    save_ui_settings(core, {"anthropic_key": ""})  # blank keeps the stored key
    assert store == {("SmolAgent", "anthropic_api_key"): "sk-secret"}


def test_preset_values_and_b_interactive():
    assert preset_values("B")["quick_model"] == "qwen3.8:27b-q4_K_M"
    assert preset_values("A") == {"thorough_provider": "local", "thorough_model": "qwen3.8:27b-q8_0",
                                  "thorough_think": True, "quick_provider": "local",
                                  "quick_model": "qwen3:8b", "quick_think": False}
    assert preset_b_interactive(False) is False and preset_b_interactive(True) is True


def test_load_times_md_hint(tmp_home):
    core = app.Core(home=tmp_home)
    core.load_times = {"thorough": 7.8, "quick": 25.0}
    md = load_times_md(core)
    assert "Thorough: 7.8 s" in md and "Quick: 25.0 s" in md and "slow drive" in md
    s = core.get_settings()
    s.swapping = False
    core.set_settings(s)
    assert "slow drive" not in load_times_md(core)
    core.load_times = {"thorough": 7.8}
    assert "slow drive" not in load_times_md(core)


def test_cloud_test_messages(tmp_home, monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda svc, user, pw: store.update({(svc, user): pw}))
    monkeypatch.setattr(app.keyring, "get_password", lambda svc, user: store.get((svc, user)))
    core = app.Core(home=tmp_home)
    seen = []
    monkeypatch.setattr(app, "list_cloud_models", lambda p, k, **kw: seen.append((p, k)) or ["m1", "m2"])
    assert cloud_test(core, "openai", " sk-x ") == ("Connected · 2 models", ["m1", "m2"])
    assert store == {("SmolAgent", "openai_api_key"): "sk-x"} and seen == [("openai", "sk-x")]
    assert cloud_test(core, "openai", "")[0] == "Connected · 2 models" and seen[-1] == ("openai", "sk-x")

    def bad(p, k, **kw):
        raise app.CloudError("OpenAI rejected the API key.")
    monkeypatch.setattr(app, "list_cloud_models", bad)
    assert cloud_test(core, "openai", "") == ("OpenAI rejected the API key.", [])
    assert cloud_test(core, "gemini", "")[1] == [] and "key" in cloud_test(core, "gemini", "")[0]


def test_role_model_choices(ext_core, monkeypatch):
    PullManager(ext_core).start("tiny:1b")
    assert _wait_for(lambda: "tiny:1b" in role_model_choices(ext_core, "local"))
    monkeypatch.setattr(app, "cloud_key", lambda p: None)
    assert role_model_choices(ext_core, "anthropic") == []
    monkeypatch.setattr(app, "cloud_key", lambda p: "sk")
    monkeypatch.setattr(app, "list_cloud_models", lambda p, k, **kw: ["c1"])
    assert role_model_choices(ext_core, "anthropic") == ["c1"]

    def bad(p, k, **kw):
        raise app.CloudError("down")
    monkeypatch.setattr(app, "list_cloud_models", bad)
    assert role_model_choices(ext_core, "anthropic") == []


def test_role_model_choices_local_without_backend_is_empty(tmp_home):
    assert role_model_choices(app.Core(home=tmp_home), "local") == []


def test_installed_rows_marks_hf_experimental(ext_core, monkeypatch):
    infos = [app.ModelInfo("hf.co/u/m:Q8_0", 2_000_000_000, None), app.ModelInfo("hf.co/u/ok:Q4", 1, True),
             app.ModelInfo("qwen3:8b", 5_000_000_000, False)]
    monkeypatch.setattr(app.Models, "installed", lambda self: infos)
    assert [r[0] for r in installed_rows(ext_core)] == ["hf.co/u/m:Q8_0 (experimental)", "hf.co/u/ok:Q4", "qwen3:8b"]


def test_use_model_per_role(tmp_home):
    core = app.Core(home=tmp_home)
    before = app.role(core.get_settings(), "thorough")
    assert use_model(core, "a:1", "quick") == "Quick now uses a:1."
    s = core.get_settings()
    assert app.role(s, "quick") == ("local", "a:1", False) and app.role(s, "thorough") == before
    assert use_model(core, "b:2", "thorough") == "Thorough now uses b:2."
    assert "Click a row" in use_model(core, "", "quick")


def test_use_model_overrides_cloud_role(tmp_home):
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.thorough_provider, s.thorough_model = "anthropic", "claude-x"
    core.set_settings(s)
    use_model(core, "hf.co/u/m:Q8_0 (experimental)", "thorough")
    assert app.role(core.get_settings(), "thorough")[:2] == ("local", "hf.co/u/m:Q8_0")


def test_chat_send_shows_header_and_mode(sample_home):
    from conftest import CITES_P1_P2, ScriptedModel
    core = app.Core(home=sample_home, model=ScriptedModel(answer=CITES_P1_P2))
    chat = ChatState(core.new_session())
    msgs, _, _ = drain(chat_send(core, "torque spec?", chat, mode="quick"))[-1]
    answer = next(m for m in msgs if "sample.pdf, p.1" in str(m["content"]))
    assert answer["content"].startswith("*Quick · ") and "\n\n" in answer["content"]
    assert answer["content"].rstrip().endswith("(sample.pdf, p.2).")


def test_status_view_shows_notices(ext_core):
    ext_core.gpu_notices.extend(["Using all 2 GPUs: A, B.", "Second."])
    text, _, _ = status_view(ext_core, PullManager(ext_core))
    assert "ℹ Using all 2 GPUs: A, B." in text and "ℹ Second." in text


def test_settings_has_no_deprecated_v1_fields():
    s = app.Settings()
    for name in ("engine_model", "ollama_model", "cloud_model"):
        assert not hasattr(s, name)


def test_v1_names_only_in_config_section():
    import re
    src = open(app.__file__, encoding="utf-8").read()
    rest = src[src.index("# ===== INGEST ====="):]
    assert not re.search(r"\b(engine_model|ollama_model|cloud_model|cloud_api_key)\b", rest)


def _components(demo, kind, **props):
    return [b for b in demo.blocks.values() if isinstance(b, kind)
            and all(getattr(b, k, None) == v for k, v in props.items())]


def test_build_ui_settings_and_chat_controls(core_with_sample):
    demo = build_ui(core_with_sample)
    mode = next(b for b in demo.blocks.values() if isinstance(b, gr.Radio) and b.value == "Auto")
    assert [c[0] for c in mode.choices] == ["Auto", "Quick", "Thorough"]
    labels = {getattr(b, "label", None) for b in demo.blocks.values()}
    for want in ("Thorough provider", "Thorough model", "Thorough thinking", "Quick provider", "Quick model",
                 "Quick thinking", "Model swapping", "CPU only", "GPUs", "Local backend"):
        assert want in labels, want
    btns = {b.value for b in demo.blocks.values() if isinstance(b, gr.Button)}
    assert {"Pull role models", "Use for Thorough", "Use for Quick"} <= btns
    assert "Use" not in btns
    backend = next(b for b in demo.blocks.values() if getattr(b, "label", None) == "Local backend")
    assert [c[0] for c in backend.choices] == ["Built-in engine", "External Ollama"]


def test_build_ui_hides_thinking_for_cloud_roles(tmp_home):
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.thorough_provider, s.thorough_model = "anthropic", "claude-x"
    core.set_settings(s)
    demo = build_ui(core)
    think = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Checkbox)}
    assert think["Thorough thinking"].visible is False and think["Quick thinking"].visible is True


def test_provider_listener_is_user_input_only_so_presets_and_use_for_keep_their_model(core_with_sample):
    demo = build_ui(core_with_sample)
    provs = {b._id for b in demo.blocks.values() if getattr(b, "label", None) in ("Thorough provider", "Quick provider")}
    events = [t for f in demo.fns.values() if f.fn.__name__ == "provider_changed" for t in f.targets]
    assert {i for i, _ in events} == provs and {e for _, e in events} == {"input"}


def test_use_for_reports_success_from_settings_not_message_text(tmp_home):
    core = app.Core(home=tmp_home)
    msg = use_model(core, "x:1", "quick")
    assert app.role(core.get_settings(), "quick")[:2] == ("local", "x:1") and msg


# ---- settings help (Task 7) ----
HELP_HEADINGS = ("**What it does**", "**When to change it**", "**Trade-offs**")


def _two_24gb_core(tmp_home):
    gpus = [app.GpuInfo("GPU-A", "NVIDIA GeForce RTX 3090", 24576, "4", "8", False),
            app.GpuInfo("GPU-B", "NVIDIA GeForce RTX 3090 Ti", 24576, "4", "8", False)]
    core = app.Core(home=tmp_home, detect=lambda: gpus)
    core._apply_gpus()
    return core


def test_settings_keys_extend_save_keys():
    assert app.SETTINGS_KEYS == app.SAVE_KEYS + ("presets", "pull", "engine_actions")


def test_help_covers_every_setting():
    assert set(app.HELP) == set(app.SETTINGS_KEYS)
    for key, (short, hover, full) in app.HELP.items():
        assert 0 < len(short) <= 90, key
        assert 0 < len(hover) <= 300, key
        assert all(h in full for h in HELP_HEADINGS), key


def test_help_md_this_pc(tmp_home):
    core = _two_24gb_core(tmp_home)
    presets = app.help_md(core, "presets")
    assert "**On this PC:**" in presets and "A" in presets.split("**On this PC:**")[1]
    gpus = app.help_md(core, "gpus")
    for label, _ in gpu_choices(core):
        assert label in gpus
    ctx = app.help_md(core, "num_ctx")
    assert "**On this PC:**" in ctx and "32768" in ctx
    assert "**On this PC:**" not in app.help_md(core, "theme")


def test_help_head_has_every_hover():
    head = app.help_head()
    assert head.lstrip().startswith("<script")
    for key, (_, hover, _) in app.HELP.items():
        assert json.dumps(hover) in head, key
        assert f"help-{key}" in head, key


def test_build_ui_has_help_buttons(core_with_sample):
    demo = build_ui(core_with_sample)
    ids = {getattr(b, "elem_id", None) for b in demo.blocks.values()}
    for key in app.SETTINGS_KEYS:
        assert f"help-{key}" in ids, key
        assert f"set-{key}" in ids, key
    for key in app.SAVE_KEYS:
        ctl = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == f"set-{key}")
        if hasattr(ctl, "info"):
            assert ctl.info == app.HELP[key][0], key


def test_help_facts_model_sizes_external_and_restarts():
    full = {k: v[2] for k, v in app.HELP.items()}
    pres = full["presets"]
    assert "30 GB" in pres and "18 GB" in pres and "5 GB" in pres
    assert "C or a q4 pair" not in pres and "both roles to `qwen3.8:27b-q4_K_M`" in pres
    assert "22 GB" not in full["thorough_model"] and "30 GB" in full["thorough_model"]
    ext = full["ollama_url"] + full["backend"]
    assert "GPU, context" not in ext and "GPUs, context" not in ext
    assert "GPU choice" in ext and "KV cache" in ext and "Context does apply" in ext
    assert "restart the app" not in full["port"] and "restart the engine" not in full["models_dir"]
    assert "restarts by itself" in full["port"] and "restarts by itself" in full["models_dir"]
    for short, hover, _ in app.HELP.values():
        assert len(short) <= 90 and len(hover) <= 300


# ---- final fix wave (v0.2): GPU list vs Save, lost update, cloud provider pick, key → model list ----
def _fn(demo, name):
    return next(f for f in demo.fns.values() if f.fn.__name__ == name)


def _call(demo, name, overrides=None):
    """Call a Blocks handler the way Gradio would, with each input's rendered value unless overridden
    (by elem_id). Returns (fn, outputs as a tuple)."""
    fn = _fn(demo, name)
    overrides = overrides or {}
    vals = [overrides.get(getattr(c, "elem_id", None), c.value) for c in fn.inputs]
    out = fn.fn(*vals)
    return fn, out if isinstance(out, tuple) else (out,)


def _out(fn, out, elem_id):
    return out[[getattr(c, "elem_id", None) for c in fn.outputs].index(elem_id)]


def _two_gpus():
    return [app.GpuInfo("GPU-a", "RTX 3090", 24576, "4", "8", False),
            app.GpuInfo("GPU-b", "RTX 3090", 24576, "4", "8", False)]


def test_save_with_gpu_list_empty_at_render_keeps_gpus_and_cpu_only(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home, detect=_two_gpus)
    demo = build_ui(core)  # fresh install: the engine hasn't started, so no GPU is listed yet
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: "http://x")
    core.start_engine()  # detection finishes after the page rendered
    before = core.get_settings()
    _, out = _call(demo, "save_handler", {"set-theme": "Ocean"})  # an unrelated Save
    s = core.get_settings()
    assert s.gpus == before.gpus == ["GPU-a", "GPU-b"] and s.cpu_only is False and s.theme == "Ocean"
    assert "CPU only" not in out[0]


def test_save_auto_cpu_only_updates_the_checkbox(tmp_home):
    core = _gpu_core(tmp_home)
    demo = build_ui(core)  # GPUs detected before render: the form shows them
    fn, out = _call(demo, "save_handler", {"set-gpus": []})
    assert "No GPU ticked, so CPU only is on." in out[0] and core.get_settings().cpu_only is True
    cpu = _out(fn, out, "set-cpu_only")
    assert (cpu.value if isinstance(cpu, gr.Checkbox) else cpu) is True
    gpus = _out(fn, out, "set-gpus")
    assert isinstance(gpus, gr.CheckboxGroup) and gpus.value == []


def test_status_tick_refreshes_the_gpu_list_once_detected(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home, detect=_two_gpus)
    demo = build_ui(core)
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: "http://x")
    core.start_engine()
    fn, out = _call(demo, "tick")
    gpus = _out(fn, out, "set-gpus")
    assert isinstance(gpus, gr.CheckboxGroup) and [u for _, u in gpus.choices] == ["GPU-a", "GPU-b"]
    assert gpus.value == ["GPU-a", "GPU-b"]
    cpu = _out(fn, out, "set-cpu_only")
    assert (cpu.value if isinstance(cpu, gr.Checkbox) else cpu) is False
    rendered = next(o for c, o in zip(fn.outputs, out) if isinstance(c, gr.State))
    assert rendered == ["GPU-a", "GPU-b"]
    state = next(c for c in fn.inputs if isinstance(c, gr.State))
    out2 = fn.fn(*[rendered if c is state else c.value for c in fn.inputs])
    assert not isinstance(_out(fn, out2, "set-gpus"), gr.CheckboxGroup)  # unchanged list: no re-render


def test_save_merges_onto_settings_changed_by_gpu_detection(tmp_home, monkeypatch):
    found = {"gpus": _two_gpus()[:1]}
    core = app.Core(home=tmp_home, detect=lambda: found["gpus"])
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: "http://x")
    core.start_engine()
    assert core.get_settings().gpus == ["GPU-a"]
    found["gpus"] = _two_gpus()  # a second GPU shows up at the next engine start
    real, writer = core.gpus, {}

    def gpus_during_concurrent_start():
        if "t" not in writer:  # the engine (re)starts while Save is between its read and its write
            writer["t"] = threading.Thread(target=core.start_engine)
            writer["t"].start()
            writer["t"].join(0.5)  # unlocked Save: it finishes here; locked Save: it waits for us
        return real()
    monkeypatch.setattr(core, "gpus", gpus_during_concurrent_start)
    save_ui_settings(core, {"theme": "Ocean"})
    writer["t"].join(10)
    s = core.get_settings()
    assert s.theme == "Ocean" and s.gpus == ["GPU-a", "GPU-b"] and s.gpus_known == ["GPU-a", "GPU-b"]


def test_picking_a_cloud_provider_leaves_the_model_blank(core_with_sample, monkeypatch):
    monkeypatch.setattr(app, "role_model_choices", lambda core, p: ["gpt-3.5-turbo-instruct", "gpt-5"])
    demo = build_ui(core_with_sample)
    model, think = _fn(demo, "provider_changed").fn("openai")
    assert model.choices == [("gpt-3.5-turbo-instruct",) * 2, ("gpt-5",) * 2] and model.value is None
    assert think.visible is False
    model, think = _fn(demo, "provider_changed").fn("local")
    assert model.value == "gpt-3.5-turbo-instruct" and think.visible is True


def test_save_with_a_new_cloud_key_refreshes_that_providers_model_lists(tmp_home, monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda svc, user, pw: store.update({(svc, user): pw}))
    monkeypatch.setattr(app.keyring, "get_password", lambda svc, user: store.get((svc, user)))
    monkeypatch.setattr(app, "list_cloud_models", lambda p, k, **kw: [f"{p}-m1", f"{p}-m2"])
    core = app.Core(home=tmp_home)
    demo = build_ui(core)
    fn, out = _call(demo, "save_handler", {"set-anthropic_key": "sk-a", "set-thorough_provider": "anthropic",
                                           "set-thorough_model": None})
    assert "Thorough: pick a model first." in out[0]
    t = _out(fn, out, "set-thorough_model")
    assert isinstance(t, gr.Dropdown) and [c[0] for c in t.choices] == ["anthropic-m1", "anthropic-m2"]
    assert not isinstance(_out(fn, out, "set-quick_model"), gr.Dropdown)  # Quick is local: left alone
    assert "sk-a" not in (tmp_home / "config.json").read_text()


# ---- final fix wave (v0.2): M6 / R20, Rec 3 ----
def test_background_startup_skips_the_engine_when_no_role_is_local(tmp_home, monkeypatch):
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.thorough_provider = s.quick_provider = "openai"
    s.thorough_model = s.quick_model = "gpt-x"
    core.set_settings(s)
    calls = []
    monkeypatch.setattr(core, "install_engine", lambda *a, **k: calls.append("install"))
    monkeypatch.setattr(core, "start_engine", lambda *a, **k: calls.append("start"))
    monkeypatch.setattr(core, "missing_role_models", lambda: ["x:1"])  # nothing to preload
    monkeypatch.setattr(app.threading, "Thread", InlineThread)
    app._background_startup(core, IndexJob(core))
    assert calls == []
    s.quick_provider, s.quick_model = "local", "x:1"
    core.set_settings(s)
    app._background_startup(core, IndexJob(core))
    assert calls == ["install", "start"]


def test_selftest_checks_cloud_provider_imports(tmp_home, monkeypatch):
    import os
    monkeypatch.setenv("NO_PROXY", "corp.example")
    if os.name != "nt":  # Windows env names are case-insensitive: "no_proxy" would remove "NO_PROXY" too
        monkeypatch.delenv("no_proxy", raising=False)
    assert main(["--selftest"]) == 0
    assert "selftest step cloud-imports OK" in (tmp_home / "logs" / "selftest.log").read_text()
    assert os.environ.get("NO_PROXY") == "corp.example"
    if os.name != "nt":
        assert "no_proxy" not in os.environ


@pytest.mark.parametrize("exc", [ModuleNotFoundError("No module named 'httpx_aiohttp'"),
                                 RuntimeError("litellm.APIConnectionError: No module named 'google'")])
def test_selftest_fails_when_a_cloud_path_cannot_import(tmp_home, monkeypatch, exc):
    class Broken:
        def generate(self, messages, **kw):
            raise exc
    monkeypatch.setattr(app, "_cloud_model", lambda *a, **k: Broken())
    assert main(["--selftest"]) == 1
    log = (tmp_home / "logs" / "selftest.log").read_text()
    assert "selftest FAILED" in log and "cloud-imports" in log and "No module named" in log


# ---- final fix wave (v0.2): I5 ----
def test_help_engine_update_says_it_installs_the_newest_release():
    short, hover, full = app.HELP["engine_actions"]
    assert "tested version" not in hover and "the version SmolAgent was tested with." not in full
    assert "newest Ollama release" in hover and app.ENGINE_PINNED in hover
    assert "newest Ollama release" in full and app.ENGINE_PINNED in full
    assert len(short) <= 90 and len(hover) <= 300

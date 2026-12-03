"""Roadmap v0.4 Stage 1: the App and Models logs (Settings → Logs)."""
import io
import json
import logging
import sys
import threading
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest
import requests

import app

KEY = "sk-test-SECRETsecretSECRET123456"  # looks like a key: caught by shape and by value
ODD_KEY = "zz9-plural-z-alpha-0042"  # looks like nothing: only the by-value redaction can catch it


@pytest.fixture
def tel(tmp_path, monkeypatch):
    """A fresh Telemetry in its own folder, standing in for the app's global one."""
    t = app.Telemetry()
    monkeypatch.setattr(app, "TELEMETRY", t)
    yield t
    t.stop()


def _start(t, root, **levels):
    s = replace(app.Settings(), log_level_app=levels.get("app", "everything"),
                log_level_models=levels.get("models", "everything"))
    return t.start(root, s=s)


def _lines(folder: Path, stream: str) -> list[dict]:
    f = folder / f"{stream}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def _sample_rows(t, folder):
    t.app("startup", "modules loaded", seconds=1.2)
    t.app("server", "GET /api/library 200", lvl="detail", status=200)
    t.warning("model", "qwen3:32b spilled to system RAM | slow")
    t.model("request", "qwen3:8b: 120 tokens in 2.0 s", model="qwen3:8b", tokens_out=120,
            reply="Torque to 20 Nm\nthen 90°\x07 more", messages=[{"role": "user", "content": "x" * 3000}])
    try:
        raise RuntimeError("boom ünïcödé")
    except RuntimeError as e:
        t.error("answer", "Thorough answer failed: boom", e)
    rows, _ = app.read_log_rows(folder)
    return rows


# ---- levels, sessions, retention ----
def test_each_stream_keeps_its_own_level(tel, tmp_path):
    folder = _start(tel, tmp_path / "logs", app="errors", models="detailed")
    tel.app("x", "an info line")  # Errors: dropped
    tel.warning("x", "a warning")  # Errors keeps warnings
    tel.error("x", "an error")
    tel.model("request", "normal")
    tel.model("request", "detail", lvl="detail")
    tel.model("request", "trace", lvl="trace")  # Everything only: dropped at Detailed
    assert [r["msg"] for r in _lines(folder, "app")] == ["a warning", "an error"]
    assert [r["msg"] for r in _lines(folder, "models")] == ["normal", "detail"]
    assert tel.on("models", "detail") and not tel.on("models", "trace") and not tel.on("app", "info")


def test_off_writes_nothing_and_inactive_is_a_no_op(tel, tmp_path):
    assert tel.emit("app", "error", "x", "before start") is None  # not started: nothing, no error
    folder = _start(tel, tmp_path / "logs", app="off", models="off")
    tel.error("x", "an error")
    tel.model("request", "m")
    assert (folder / "app.jsonl").read_text() == "" and (folder / "models.jsonl").read_text() == ""


def test_session_folder_per_run(tel, tmp_path):
    now = datetime(2026, 12, 2, 10, 11, 12)
    a = tel.start(tmp_path, s=app.Settings(), now=now)
    b = tel.start(tmp_path, s=app.Settings(), now=now)  # same second: a suffix, never the same folder
    assert a.name == "2026-12-02_10-11-12" and b.name == "2026-12-02_10-11-12-2"
    for d in (a, b):
        assert app.LOG_SESSION_RE.fullmatch(d.name)
        assert (d / "app.jsonl").is_file() and (d / "models.jsonl").is_file()
    first = _lines(b, "app")[0]
    assert first["msg"] == "Session started" and first["data"]["pid"] > 0
    assert {"t", "ts", "seq", "stream", "lvl", "cat", "msg"} <= set(first)
    assert tel.session == b.name and [r["current"] for r in tel.sessions()] == [True, False]


def _fake_session(root: Path, name: str, size: int = 100) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "app.jsonl").write_bytes(b"{}\n" * (size // 3))
    (d / "models.jsonl").write_bytes(b"")
    return d


def test_retention_keeps_last_n_and_never_the_current(tel, tmp_path):
    for i in range(1, 6):
        _fake_session(tmp_path, f"2026-11-0{i}_09-00-00")
    (tmp_path / "engine.log").write_text("not a session")  # other files in the folder are left alone
    s = replace(app.Settings(), logs_keep_sessions=3)
    cur = tel.start(tmp_path, s=s)
    names = sorted(r["id"] for r in tel.sessions())
    assert names == ["2026-11-04_09-00-00", "2026-11-05_09-00-00", cur.name]
    assert (tmp_path / "engine.log").exists()


def test_retention_by_size(tel, tmp_path):
    for i in range(1, 5):
        _fake_session(tmp_path, f"2026-11-0{i}_09-00-00", size=400_000)
    cur = tel.start(tmp_path, s=app.Settings())
    tel.keep_mb = 1  # ~1 MB: the current one plus the two newest fit
    removed = tel.apply_retention()
    assert removed == ["2026-11-02_09-00-00", "2026-11-01_09-00-00"]
    assert cur.is_dir()
    tel.keep_mb = 0  # even with no room at all the current session stays
    tel.apply_retention()
    assert [r["id"] for r in tel.sessions()] == [cur.name]


def test_clear_old_keeps_this_run(tel, tmp_path):
    _fake_session(tmp_path, "2026-11-01_09-00-00")
    cur = _start(tel, tmp_path)
    got = tel.clear_old()
    assert got["removed"] == 1 and got["freed_bytes"] > 0
    assert [r["id"] for r in tel.sessions()] == [cur.name]


# ---- moving the logs ----
def test_move_takes_every_session_and_keeps_writing(tel, tmp_path):
    a, b = tmp_path / "A", tmp_path / "B" / "deeper"
    _fake_session(a, "2026-11-01_09-00-00")
    (a / app.LOG_EXPORTS_DIR).mkdir()
    (a / app.LOG_EXPORTS_DIR / "old.csv").write_text("x")
    cur = _start(tel, a)
    tel.app("x", "before the move")
    assert tel.move(b) == b.resolve()
    tel.app("x", "after the move")
    assert not any(app.LOG_SESSION_RE.fullmatch(p.name) for p in a.iterdir())
    assert sorted(r["id"] for r in tel.sessions()) == ["2026-11-01_09-00-00", cur.name]
    msgs = [r["msg"] for r in _lines(b / cur.name, "app")]
    assert "before the move" in msgs and "after the move" in msgs and "Logs moved" in msgs
    assert (b / app.LOG_EXPORTS_DIR / "old.csv").exists()


def test_move_refuses_bad_targets(tel, tmp_path):
    cur = _start(tel, tmp_path / "A")
    with pytest.raises(ValueError, match="full folder path"):
        tel.move(Path("relative/logs"))
    with pytest.raises(ValueError, match="inside a log session"):
        tel.move(cur / "sub")
    assert tel.root == tmp_path / "A"


def test_failed_move_puts_everything_back(tel, tmp_path, monkeypatch):
    a, b = tmp_path / "A", tmp_path / "B"
    _fake_session(a, "2026-11-01_09-00-00")
    _fake_session(a, "2026-11-02_09-00-00")
    cur = _start(tel, a)
    real, calls = app.shutil.move, []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(app.shutil, "move", flaky)
    with pytest.raises(ValueError, match="still in"):
        tel.move(b)
    monkeypatch.setattr(app.shutil, "move", real)
    assert sorted(p.name for p in a.iterdir()) == ["2026-11-01_09-00-00", "2026-11-02_09-00-00", cur.name]
    tel.app("x", "still writing")
    assert _lines(a / cur.name, "app")[-1]["msg"] == "still writing"


# ---- reading ----
def test_read_merges_filters_and_tails(tel, tmp_path):
    folder = _start(tel, tmp_path)
    rows = _sample_rows(tel, folder)
    assert [r["seq"] for r in rows] == sorted(r["seq"] for r in rows)  # both streams, in order
    assert {r["stream"] for r in rows} == {"app", "models"}
    errs, _ = app.read_log_rows(folder, level="errors")
    assert {r["lvl"] for r in errs} == {"error", "warning"}
    only_models, _ = app.read_log_rows(folder, streams=("models",))
    assert {r["stream"] for r in only_models} == {"models"}
    hit, _ = app.read_log_rows(folder, query="TORQUE")  # case-insensitive, searches details too
    assert [r["cat"] for r in hit] == ["request"]
    _, cur = app.read_log_rows(folder)
    tel.app("x", "new line")
    new, _ = app.read_log_rows(folder, offsets=cur)
    assert [r["msg"] for r in new] == ["new line"]
    with open(folder / "app.jsonl", "a", encoding="utf-8") as f:
        f.write('{"msg": "half a li')  # a line still being written waits for the next read
    new2, cur2 = app.read_log_rows(folder, offsets=cur)
    assert [r["msg"] for r in new2] == ["new line"] and cur2["app"] < (folder / "app.jsonl").stat().st_size


# ---- exports ----
@pytest.mark.parametrize("fmt", app.LOG_EXPORT_FORMATS)
def test_every_export_format_opens(tel, tmp_path, fmt):
    folder = _start(tel, tmp_path)
    rows = _sample_rows(tel, folder)
    data = app.export_log(rows, fmt, {"session": folder.name, "level": "Everything"})
    assert data
    if fmt == "jsonl":
        got = [json.loads(x) for x in data.decode().splitlines()]
        assert [r["seq"] for r in got] == [r["seq"] for r in rows]
    elif fmt == "csv":
        import csv

        got = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
        assert got[0] == list(app.LOG_EXPORT_COLUMNS) and len(got) == len(rows) + 1
    elif fmt in ("txt", "md", "html"):
        text = data.decode("utf-8")
        assert "boom ünïcödé" in text and "Thorough answer failed" in text
        if fmt == "html":
            from html.parser import HTMLParser

            HTMLParser().feed(text)
            assert text.count("<tr") == len(rows) + 1
        if fmt == "md":
            assert text.count("\n| ") == len(rows) + 1  # header + one table row per event
    elif fmt == "pdf":
        import pymupdf as fitz

        doc = fitz.open(stream=data, filetype="pdf")
        assert doc.page_count >= 1 and "Thorough answer failed" in "".join(p.get_text() for p in doc)
    elif fmt == "docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        assert len(d.tables[0].rows) == len(rows) + 1
        assert "Thorough answer failed" in "".join(c.text for r in d.tables[0].rows for c in r.cells)
    elif fmt == "xlsx":
        import openpyxl

        ws = openpyxl.load_workbook(io.BytesIO(data))["Log"]
        assert ws.max_row == len(rows) + 1 and isinstance(ws["A2"].value, datetime)
        assert [c.value for c in ws[1]] == list(app.LOG_EXPORT_COLUMNS)


def test_export_of_an_empty_session(tel, tmp_path):
    for fmt in app.LOG_EXPORT_FORMATS:  # every format but JSON Lines has a title or a header row
        assert app.export_log([], fmt, {"session": "2026-12-02_10-00-00"}) or fmt == "jsonl"


# ---- keys never reach a file ----
def _all_text(root: Path) -> str:
    """Everything under root as text, including inside .docx/.xlsx zips and PDF text."""
    out = []
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        raw = f.read_bytes()
        if f.suffix in (".docx", ".xlsx"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                out.extend(z.read(n).decode("utf-8", "replace") for n in z.namelist())
        elif f.suffix == ".pdf":
            import pymupdf as fitz

            out.extend(p.get_text() for p in fitz.open(stream=raw, filetype="pdf"))
        else:
            out.append(raw.decode("utf-8", "replace"))
    return "\n".join(out)


def test_a_saved_key_never_appears_in_any_file(tel, tmp_path, monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda s, u, k: store.__setitem__((s, u), k))
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: store.get((s, u)))
    app.set_cloud_key("openai", KEY)
    app.set_web_key(ODD_KEY)
    folder = _start(tel, tmp_path / "logs")
    assert app.cloud_key("openai") == KEY
    tel.app("x", f"auth failed for {KEY}", headers={"Authorization": f"Bearer {KEY}", "x-api-key": ODD_KEY})
    tel.app("x", "a url", url=f"https://api.example/v1?key={ODD_KEY}&q=1", nested=[{"api_key": "short-ok-123"}])
    tel.model("request", "m", messages=[{"role": "user", "content": f"my key is {ODD_KEY}"}])
    try:
        raise RuntimeError(f"401 for key {KEY}")
    except RuntimeError as e:
        tel.error("answer", "failed", e)
    rows, _ = app.read_log_rows(folder)
    for fmt in app.LOG_EXPORT_FORMATS:
        (folder / f"export.{fmt}").write_bytes(app.export_log(rows, fmt, {"session": folder.name}))
    text = _all_text(tmp_path / "logs")
    assert KEY not in text and ODD_KEY not in text and "short-ok-123" not in text
    assert KEY[:12] not in text  # not even the start of it
    assert app.REDACTED in text


@pytest.mark.parametrize("text", [
    "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv", "AIzaSyA1234567890abcdefghijklmnopqrstuv", "ghp_" + "a1" * 15,
    "github_pat_11ABCDEFG0123456789_abcdef", "hf_" + "Ab" * 12, "xoxb-1234567890-abcdef",
    'api_key="abcdef123456"', "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.x.y", "/api/state?t=abc123def456ghi",
])
def test_key_shapes_are_redacted(text):
    out = app.redact_text(text)
    assert app.REDACTED in out
    assert not any(part in out for part in ("AbCdEfGhIjKl", "1234567890abcdef", "a1a1a1", "0123456789_",
                                            "AbAbAb", "abcdef123456", "eyJhbGci", "abc123def456"))


def test_clean_keeps_numbers_and_describes_images():
    from PIL import Image

    got = app.log_clean({"prompt_tokens": 1200, "max_tokens": 64, "token": "abcdefgh", "img": Image.new("RGB", (40, 30)),
                         "url": "data:image/png;base64," + "A" * 4000, "blob": b"\x00" * 10})
    assert got["prompt_tokens"] == 1200 and got["max_tokens"] == 64 and got["token"] == app.REDACTED
    assert got["img"] == "[image 40×30]" and got["url"].startswith("[image/png") and got["blob"] == "[10 bytes]"
    assert len(app.log_clean("x" * (app.LOG_TEXT_MAX + 50))) < app.LOG_TEXT_MAX + 60


# ---- what reports into it ----
def test_model_requests_go_to_the_models_log(tel, tmp_path, monkeypatch):
    from smolagents.models import ChatMessage, TokenUsage

    folder = _start(tel, tmp_path, models="normal")
    monkeypatch.setattr(app.LiteLLMModel, "generate", lambda self, *a, **k: ChatMessage(
        role="assistant", content="Torque the bolts to 20 Nm. " * 60, token_usage=TokenUsage(900, 45)))
    m = app.LoggedLiteLLMModel(model_id="ollama_chat/qwen3:8b", api_base="http://x", log_model="qwen3:8b",
                               log_role="quick", num_ctx=8192)
    with tel.context(chat="c1", purpose="answer"):
        m.generate([{"role": "user", "content": [{"type": "text", "text": "torque?"}]}])
    r = _lines(folder, "models")[-1]
    d = r["data"]
    assert r["cat"] == "request" and d["model"] == "qwen3:8b" and d["role"] == "quick" and d["chat"] == "c1"
    assert d["tokens_in"] == 900 and d["tokens_out"] == 45 and d["options"]["num_ctx"] == 8192
    assert "messages" not in d and len(d["reply_preview"]) < 700  # Normal: a preview, no prompt
    tel.levels["models"] = "detailed"
    m.generate([{"role": "user", "content": [{"type": "text", "text": "torque?"}]}])
    d = _lines(folder, "models")[-1]["data"]
    assert d["messages"] == [{"role": "user", "content": "torque?"}] and d["reply"].count("20 Nm") == 60

    def fail(self, *a, **k):
        raise ConnectionError(f"refused; key {KEY}")

    monkeypatch.setattr(app.LiteLLMModel, "generate", fail)
    with pytest.raises(ConnectionError):
        m.generate([{"role": "user", "content": "x"}])
    r = _lines(folder, "models")[-1]
    assert r["lvl"] == "error" and "Traceback" in r["data"]["traceback"] and KEY not in json.dumps(r)


def test_no_log_level_means_no_overhead(tel, tmp_path, monkeypatch):
    from smolagents.models import ChatMessage

    folder = _start(tel, tmp_path, models="off")
    monkeypatch.setattr(app.LiteLLMModel, "generate", lambda self, *a, **k: ChatMessage(role="assistant", content="ok"))
    m = app.LoggedLiteLLMModel(model_id="ollama_chat/x", api_base="http://x")
    assert m.generate([]).content == "ok"
    assert (folder / "models.jsonl").read_text() == ""


def test_stress_test_calls_are_models_records(tel, tmp_path, monkeypatch):
    folder = _start(tel, tmp_path, models="normal")
    call = app.PerfCall("qwen3:8b", "local", "short", ttft_s=0.4, total_s=2.0, prompt_tokens=50, gen_tokens=100,
                        gen_tps=55.0, started=1.0, ended=3.0)
    monkeypatch.setattr(app, "perf_call_local", lambda *a, **k: call)
    st = app.StressTest(base="http://x", models=[app.PerfModel("qwen3:8b")], tests=["single"], gpus=lambda: [])
    st._call(st.models[0], st.workloads[0], test="single")
    rec = _lines(folder, "models")[-1]
    assert rec["data"]["purpose"] == "stress test" and rec["data"]["gen_tps"] == 55.0
    assert {k: v for k, v in rec["data"].items() if k != "purpose"} == st.calls[-1]  # one record, two uses


def test_settings_changes_and_level_changes(tel, tmp_home):
    _start(tel, tmp_home / "logs", app="normal")
    core = app.Core(home=tmp_home)
    try:
        core.set_settings(replace(core.get_settings(), log_level_app="detailed", num_ctx=16384))
        assert tel.levels["app"] == "detailed"
        rec = next(r for r in _lines(tel.folder(), "app") if r["cat"] == "settings" and "num_ctx" in r["msg"])
        assert rec["data"]["changes"]["num_ctx"] == [32768, 16384]
    finally:
        core.library.close()


def test_settings_validation():
    s = app.Settings()
    for patch in ({"logs_folder": "D:/x"}, {"log_level_app": "loud"}, {"logs_keep_sessions": 0},
                  {"logs_keep_mb": 5}):
        with pytest.raises(ValueError):
            app.apply_settings_patch(s, patch)
    got = app.apply_settings_patch(s, {"log_level_models": "everything", "logs_keep_sessions": 10})
    assert got.log_level_models == "everything" and got.logs_keep_sessions == 10


def test_python_logging_and_crashes(tel, tmp_path, monkeypatch):
    folder = _start(tel, tmp_path)
    monkeypatch.setattr(app, "_LOG_HOOKED", False)
    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    monkeypatch.setattr(threading, "excepthook", lambda a: None)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        app.install_log_hooks()
        logging.getLogger("smolagent.models").debug("lookup %s", "detail")
        logging.getLogger("somelib").info("chatty")  # a library's info: not ours
        logging.getLogger("somelib").warning("careful")
        try:
            raise ValueError("main thread crash")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        try:
            raise KeyError("worker crash")
        except KeyError as e:
            threading.excepthook(threading.ExceptHookArgs((KeyError, e, e.__traceback__, threading.current_thread())))
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
    recs = _lines(folder, "app")
    msgs = [r["msg"] for r in recs]
    assert "lookup detail" in msgs and "careful" in msgs and "chatty" not in msgs
    crash = [r for r in recs if r["cat"] == "crash"]
    assert len(crash) == 2 and all("Traceback" in r["data"]["traceback"] for r in crash)


# ---- the API behind Settings → Logs ----
@pytest.fixture
def server(tmp_path, monkeypatch, tel):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    _start(tel, tmp_path / "logs")
    srv = app.Server(core, app.ui_dir())
    url = srv.start()
    yield srv, url.split("/?")[0], core
    srv.stop()
    core.library.close()


def _h(srv):
    return {app.TOKEN_HEADER: srv.token}


def test_api_sessions_read_tail_and_ui_events(server, tel):
    srv, base, _ = server
    info = requests.get(base + "/api/logs/sessions", headers=_h(srv), timeout=5).json()
    assert info["current"] == tel.session and info["sessions"][0]["current"]
    assert ["pdf", "PDF"] in info["formats"] and len(info["formats"]) == 8
    r = requests.get(base + "/api/logs/read", headers=_h(srv), timeout=5).json()
    assert r["current"] and r["rows"][0]["msg"] == "Session started"
    requests.post(base + "/api/logs/ui", headers=_h(srv), timeout=5,
                  json={"events": [{"action": "Clicked Ask", "where": "chat"}, {"nope": 1}]})
    more = requests.get(base + "/api/logs/read", headers=_h(srv), params={"cursor": r["cursor"]}, timeout=5).json()
    assert [x["msg"] for x in more["rows"] if x["cat"] == "ui"] == ["Clicked Ask"]
    assert requests.get(base + "/api/logs/read", params={"session": "../../etc"}, headers=_h(srv),
                        timeout=5).status_code == 404
    assert requests.get(base + "/api/logs/sessions", timeout=5).status_code == 403  # token as everywhere


def test_api_requests_are_logged_without_query_strings(server, tel):
    srv, base, _ = server
    requests.get(base + "/api/library", params={"t": srv.token, "secret": "zzz"}, timeout=5)
    text = (tel.folder() / "app.jsonl").read_text(encoding="utf-8")
    assert "GET /api/library 200" in text and srv.token not in text and "zzz" not in text


def test_api_export_open_and_clear(server, tel, monkeypatch):
    srv, base, _ = server
    opened = []
    monkeypatch.setattr(app, "open_in_os", lambda p: opened.append(Path(p)))
    _fake_session(tel.root, "2026-11-01_09-00-00")
    for fmt in ("xlsx", "md"):
        r = requests.post(base + "/api/logs/export", headers=_h(srv), timeout=30,
                          json={"format": fmt, "level": "errors", "no_dialog": True}).json()
        assert Path(r["path"]).is_file() and r["path"].endswith(f"_errors.{fmt}")
        assert Path(r["path"]).parent == tel.root / app.LOG_EXPORTS_DIR
    assert requests.post(base + "/api/logs/export", headers=_h(srv), timeout=5,
                         json={"format": "exe"}).status_code == 400
    assert requests.post(base + "/api/logs/open", headers=_h(srv), json={"what": "export", "path": r["path"]},
                         timeout=5).json()["opened"]
    bad = requests.post(base + "/api/logs/open", headers=_h(srv), json={"what": "export", "path": str(app.__file__)},
                        timeout=5)
    assert bad.status_code == 404  # only files this run exported
    requests.post(base + "/api/logs/open", headers=_h(srv), json={"what": "folder"}, timeout=5)
    assert opened == [Path(r["path"]), tel.root]
    got = requests.post(base + "/api/logs/clear", headers=_h(srv), json={}, timeout=5).json()
    assert got["removed"] == 1 and len(tel.sessions()) == 1


def test_api_save_dialog_is_used_when_there_is_one(server, tel, tmp_path):
    srv, base, _ = server
    asked = []
    srv.save_file = lambda folder, name: asked.append((folder, name)) or str(tmp_path / "picked")
    r = requests.post(base + "/api/logs/export", headers=_h(srv), json={"format": "csv", "streams": "models"},
                      timeout=10).json()
    assert r["path"] == str(tmp_path / "picked.csv") and asked[0][1].endswith("_models.csv")
    srv.save_file = lambda folder, name: None  # cancelled
    assert requests.post(base + "/api/logs/export", headers=_h(srv), json={"format": "csv"},
                         timeout=10).json() == {"cancelled": True}


def test_api_location_moves_and_saves(server, tel, tmp_path):
    srv, base, core = server
    dst = tmp_path / "elsewhere" / "logs"
    r = requests.post(base + "/api/logs/location", headers=_h(srv), json={"folder": str(dst)}, timeout=10)
    assert r.status_code == 200 and r.json()["root"] == str(dst.resolve())
    assert core.get_settings().logs_folder == str(dst.resolve()) and (dst / tel.session / "app.jsonl").is_file()
    assert app.load_settings().logs_folder == str(dst.resolve())
    bad = requests.post(base + "/api/logs/location", headers=_h(srv), json={"folder": "not/absolute"}, timeout=5)
    assert bad.status_code == 400 and "full folder path" in bad.json()["error"]
    back = requests.post(base + "/api/logs/location", headers=_h(srv), json={"default": True}, timeout=10).json()
    assert back["root"] == str(app.logs_default_root().resolve()) and core.get_settings().logs_folder == ""
    assert requests.post(base + "/api/settings", headers=_h(srv), json={"logs_folder": "C:/x"},
                         timeout=5).status_code == 400  # only through /api/logs/location

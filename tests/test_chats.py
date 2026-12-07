"""Owner review of Stage 3 (2026-12-04): the Chat menu (new, private, recent, search, pin, rename, delete, branch,
export, open in a window), Settings → Chat (tool budget, storage, auto-delete) and the monitor pill's settings."""
import json
import os
import time

import pytest
import requests

import app
from app import Delta
from test_live import DONE, LiveBackend, _read


def _answer(title="Remove caliper", intro="Two bolts (sample.pdf, p.1)."):
    return json.dumps({"kind": "howto", "title": title, "intro": intro,
                       "steps": [{"title": "Undo bolts", "text": "Undo the guide bolts.",
                                  "page": {"file": "sample.pdf", "page": 1}, "chips": ["30 Nm"]}]})


@pytest.fixture
def srv(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h"))
    backend = LiveBackend([[Delta("thinking", "plan"), _read(), DONE], [Delta("content", _answer()), DONE]])
    core = app.Core(home=tmp_path / "h", model=app.ChatModel(backend, "live-model"))
    core.library = lib_with_sample
    server = app.Server(core, app.ui_dir())
    base = server.start().split("/?")[0]
    h = {app.TOKEN_HEADER: server.token}

    def call(path, body=None, **params):
        if body is None:
            return requests.get(base + path, params=params, headers=h, timeout=20).json()
        return requests.post(base + path, json=body, headers=h, timeout=20).json()

    def ask(question, chat=None):
        backend.n = 0
        cid = call("/api/ask", {"question": question, **({"chat": chat} if chat else {})})["chat"]
        r = requests.get(base + "/api/events", params={"chat": cid, "since": 0, "t": server.token}, stream=True,
                         timeout=30)
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data: ") and json.loads(line[6:])["kind"] == "done":
                break
        return cid

    yield server, call, ask
    server.stop()


def test_list_search_pin_rename(srv):
    server, call, ask = srv
    a = ask("how do I remove the caliper")
    time.sleep(0.05)
    b = ask("what is the wheel bolt torque")
    rows = call("/api/chats")["chats"]
    assert [r["id"] for r in rows] == [b, a]  # latest first
    assert rows[1]["title"] == "how do I remove the caliper" and rows[1]["questions"] == 1
    assert call("/api/chat/pin", {"chat": a, "pinned": True})["pinned"]
    assert [r["id"] for r in call("/api/chats")["chats"]] == [a, b]  # pinned first
    assert [r["id"] for r in call("/api/chats", q="wheel torque")["chats"]] == [b]
    assert [r["id"] for r in call("/api/chats", q="guide bolts")["chats"]] == [a, b]  # answers are searched too
    assert call("/api/chat/rename", {"chat": b, "title": "  Wheel   torque  "})["title"] == "Wheel torque"
    assert call("/api/chat", id=b)["title"] == "Wheel torque"
    saved = json.loads((server.chats.dir / f"{b}.json").read_text("utf-8"))
    assert saved["title"] == "Wheel torque" and saved["messages"][-1]["tools"][0]["label"] == "read sample.pdf p.1"


def test_branch_keeps_messages_up_to_an_answer(srv):
    server, call, ask = srv
    a = ask("caliper")
    ask("and the carrier?", chat=a)
    msgs = call("/api/chat", id=a)["messages"]
    assert [m["who"] for m in msgs] == ["me", "bot", "me", "bot"]
    r = call("/api/chat/branch", {"chat": a, "upto": 1})
    new = call("/api/chat", id=r["chat"])
    assert len(new["messages"]) == 2 and new["title"] == "caliper (branch)"
    assert server.chats.runs[r["chat"]].session.history[0][0] == "caliper"  # a follow-up knows what came before
    assert "error" in call("/api/chat/branch", {"chat": a, "upto": 9})


def test_delete(srv):
    server, call, ask = srv
    a = ask("caliper")
    assert call("/api/chat/delete", {"chat": a}) == {"deleted": True}
    assert not (server.chats.dir / f"{a}.json").exists() and call("/api/chats")["chats"] == []
    assert call("/api/chat/delete", {"chat": "zz"}) == {"error": "no such chat"}


def test_private_chat_is_not_saved_and_keeps_content_out_of_the_logs(srv, tmp_path, monkeypatch):
    server, call, ask = srv
    tel = app.Telemetry()
    monkeypatch.setattr(app, "TELEMETRY", tel)
    tel.start(tmp_path / "logs", s=app.Settings(log_level_app="everything", log_level_models="everything"))
    try:
        cid = call("/api/chat/new", {"private": True})
        assert cid["private"]
        ask("secret caliper question", chat=cid["chat"])
        assert not (server.chats.dir / f"{cid['chat']}.json").exists()
        assert call("/api/chats")["chats"] == []
        assert call("/api/chat", id=cid["chat"])["private"] and len(call("/api/chat", id=cid["chat"])["messages"]) == 2
        text = "".join(f.read_text("utf-8") for f in (tmp_path / "logs").rglob("*.jsonl"))
        assert "secret caliper" not in text and "guide bolts" not in text and "plan" not in text.replace("plans", "")
        assert '"private": true' in text  # the records are there, without content
    finally:
        tel.stop()


def test_export_every_format(srv):
    server, call, ask = srv
    a = ask("caliper")
    for fmt in app.CHAT_EXPORT_FORMATS:
        r = call("/api/chat/export", {"chat": a, "format": fmt, "no_dialog": True})
        data = open(r["path"], "rb").read()
        assert r["name"].endswith("." + fmt) and data
        if fmt == "md":
            t = data.decode()
            assert t.startswith("# caliper") and "**You:** caliper" in t and "## Remove caliper" in t
            assert "1. **Undo bolts** Undo the guide bolts. (sample.pdf, p.1)" in t and "   - 30 Nm" in t
        if fmt == "pdf":
            assert data[:4] == b"%PDF"
        if fmt == "docx":
            assert data[:2] == b"PK"
    assert "error" in call("/api/chat/export", {"chat": a, "format": "xls"})


def test_window_without_a_desktop_gives_the_link(srv):
    server, call, ask = srv
    a = ask("caliper")
    r = call("/api/chat/window", {"chat": a})
    assert r["opened"] is False and f"panel=window&chat={a}" in r["url"] and server.token in r["url"]
    opened = []
    server.open_window = lambda link, title: opened.append((link, title))
    assert call("/api/chat/window", {"chat": a}) == {"opened": True} and opened[0][1] == "SmolAgent · caliper"


def test_storage_move_and_auto_delete(srv, tmp_path):
    server, call, ask = srv
    a = ask("caliper")
    b = ask("wheel bolts")
    dest = tmp_path / "elsewhere"
    r = call("/api/chats/location", {"folder": str(dest)})
    assert r["moved"] == 2 and (dest / f"{a}.json").exists() and call("/api/chats")["folder"] == str(dest)
    assert "error" in call("/api/settings", {"chats_folder": "x"})
    call("/api/chat/pin", {"chat": a, "pinned": True})
    old = time.time() - 40 * 86400
    for cid in (a, b):
        server.chats.runs.pop(cid, None)
        os.utime(dest / f"{cid}.json", (old, old))
    call("/api/settings", {"chat_keep_days": 30})
    server.chats._pruned = 0
    assert [c["id"] for c in call("/api/chats")["chats"]] == [a]  # the pinned one stays


def test_chat_settings_validation():
    s = app.Settings()
    assert app.apply_settings_patch(s, {"chat_max_tools": 101, "monitor_items": ["gpu", "ram"]}).monitor_items == ["gpu", "ram"]
    for bad in ({"chat_max_tools": 102}, {"chat_max_minutes": 31}, {"monitor_items": ["disk"]},
                {"monitor_items": ["gpu", "gpu"]}, {"chat_thinking_view": "big"}, {"chat_text_size": "huge"}):
        with pytest.raises(ValueError):
            app.apply_settings_patch(s, bad)


def test_tool_budget_from_settings():
    local = app.ChatModel(LiveBackend([[DONE]]), "m")
    assert app.loop_budget(local).max_tool_calls == app.LOOP_BUDGET_LOCAL
    s = app.Settings(chat_max_tools=7, chat_max_minutes=2)
    b = app.loop_budget(local, s)
    assert b.max_tool_calls == 7 and b.max_seconds == 120
    assert app.loop_budget(local, app.Settings(chat_max_tools=101)).max_tool_calls is None


def test_notify_endpoint(srv):
    server, call, ask = srv
    assert call("/api/notify", {}) == {"ok": True}
    hits = []
    server.notify = lambda: hits.append(1)
    call("/api/notify", {})
    assert hits == [1]

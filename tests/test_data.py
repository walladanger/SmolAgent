"""Stage 6 T6.2: the user's CSV datalogs: parsing, conditions, statistics, charts, uploads and the answer path."""
import json
import threading

import numpy as np
import pytest
import requests

import app
from conftest import ScriptedModel


def _ctx():
    return app.LoopContext(stop=threading.Event())


LOG = "Time,RPM,Boost,Target\ns,rpm,bar,bar\n" + "\n".join(
    f"{i * 0.1:.1f},{2000 + i * 50},{0.2 + i * 0.01:.2f},{0.25 + i * 0.01:.2f}" for i in range(100)) + "\n"


@pytest.fixture
def log_csv(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(LOG)
    return p


def _tools(book, path, name="log.csv"):
    return {t.name: t for t in app.data_tools(book, {"data1": {"path": str(path), "name": name}})}


# ---- parsing ----
def test_read_table_comma_with_units_row(log_csv):
    t = app.read_table(log_csv)
    assert t["columns"] == ["Time", "RPM", "Boost", "Target"] and t["rows"] == 100 and not t["truncated"]
    assert t["data"]["RPM"][0] == 2000.0 and t["data"]["Boost"][-1] == pytest.approx(1.19)
    prev = app.table_preview(t)
    assert "100 rows" in prev and "RPM (number)" in prev and "First rows: 0, 2000, 0.2, 0.25" in prev


def test_read_table_semicolon_decimal_comma_dupes_blanks_comments(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("# VCDS log\nMarker;RPM;RPM;Lambda\nA;1000;1;0,98\n;1500;;1,02\n")
    t = app.read_table(p)
    assert t["columns"] == ["Marker", "RPM", "RPM_2", "Lambda"]
    assert t["data"]["Lambda"] == [0.98, 1.02] and t["data"]["RPM_2"] == [1.0, None]
    assert t["data"]["Marker"] == ["A", ""]


def test_read_table_tab_title_line_bom_and_row_cap(tmp_path):
    p = tmp_path / "b.csv"
    p.write_bytes("﻿x\ty\n1\t2\n3\t4\n".encode("utf-8"))
    assert app.read_table(p)["data"] == {"x": [1.0, 3.0], "y": [2.0, 4.0]}
    q = tmp_path / "c.csv"  # a title line above the header (VCDS writes the date and car first)
    q.write_text("Saturday,06,December,2026\nGroup A,RPM,Boost\n" + "\n".join(f"{i},{i * 10},{i / 10}" for i in range(30)))
    t = app.read_table(q, max_rows=10)
    assert t["columns"] == ["Group A", "RPM", "Boost"] and t["rows"] == 10 and t["truncated"]
    assert "cut at the row limit" in app.table_preview(t)


def test_read_table_rejects_empty_and_binary(tmp_path):
    (tmp_path / "e.csv").write_text("")
    with pytest.raises(ValueError, match="empty"):
        app.read_table(tmp_path / "e.csv")
    (tmp_path / "z.csv").write_bytes(b"PK\x03\x04\x00\x00binary")
    with pytest.raises(ValueError, match="text CSV"):
        app.read_table(tmp_path / "z.csv")


# ---- conditions ----
def test_mask_conditions(log_csv):
    t = app.read_table(log_csv)
    assert app._mask(t, "").sum() == 100
    assert app._mask(t, "RPM > 6000").sum() == 19
    assert app._mask(t, "rpm >= 3000 and boost < 0.5").sum() == 10
    assert app._mask(t, "RPM >= 3000, Boost < 0.5").sum() == 10 == app._mask(t, "RPM>=3000 && Boost<0.5").sum()
    assert app._mask(t, "RPM = 2000").sum() == 1
    with pytest.raises(ValueError, match="condition"):
        app._mask(t, "RPM is big")
    with pytest.raises(ValueError, match="No column"):
        app._mask(t, "Speed > 3")


def test_column_lookup(log_csv):
    t = app.read_table(log_csv)
    assert app._col(t, "rpm") == "RPM" and app._col(t, "Targ") == "Target"
    with pytest.raises(ValueError, match="Did you mean"):
        app._col(t, "t")  # Time and Target both match


# ---- tools ----
def test_log_stats_matches_numpy(log_csv):
    book = app.VisionBook()
    r = _tools(book, log_csv)["log_stats"].run({"columns": ["Boost"], "where": "RPM > 6000"}, _ctx())
    v = np.array([0.2 + i * 0.01 for i in range(81, 100)])
    st = book.calcs[0]["result"]["Boost"]
    assert st["n"] == 19 and st["max"] == pytest.approx(v.max()) and st["mean"] == pytest.approx(v.mean())
    assert st["median"] == pytest.approx(np.median(v)) and st["p95"] == pytest.approx(np.percentile(v, 95))
    assert f"max {app._fmt(v.max())}" in r.text and "19 of 100 rows where RPM > 6000" in r.text
    assert "(data: log.csv)" in r.text and book.calcs[0]["tool"] == "log_stats"
    every = _tools(app.VisionBook(), log_csv)["log_stats"].run({}, _ctx()).text  # default: every number column
    assert all(c in every for c in ("Time:", "RPM:", "Boost:", "Target:"))


def test_log_chart_adds_chart_to_answer_data(log_csv):
    book = app.VisionBook()
    c = _tools(book, log_csv)["log_chart"].run({"x": "RPM", "y": ["Boost", "Target"], "title": "Boost vs RPM"}, _ctx())
    assert "Chart added" in c.text
    ch = book.charts[0]
    assert ch["title"] == "Boost vs RPM" and ch["xlabel"] == "RPM" and len(ch["x"]) == 100 and ch["points"] == 100
    assert [s["name"] for s in ch["series"]] == ["Boost", "Target"] and ch["source"] == "log.csv"
    assert app._marks_data(book)["charts"] == book.charts and book.calcs[0]["tool"] == "log_chart"
    json.dumps(app._marks_data(book))  # the answer data stays JSON


def test_log_chart_where_sort_and_limits(log_csv):
    book = app.VisionBook()
    t = _tools(book, log_csv)
    t["log_chart"].run({"x": "Boost", "y": ["RPM"], "where": "RPM >= 6000", "sort": True}, _ctx())
    assert len(book.charts[0]["x"]) == 20 and book.charts[0]["x"] == sorted(book.charts[0]["x"])
    for _ in range(app.CHART_MAX - 1):
        t["log_chart"].run({"y": ["Boost"]}, _ctx())
    assert "limit" in t["log_chart"].run({"y": ["Boost"]}, _ctx()).text and len(book.charts) == app.CHART_MAX


def test_chart_downsamples(tmp_path):
    p = tmp_path / "big.csv"
    p.write_text("a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(5000)))
    book = app.VisionBook()
    _tools(book, p, "big.csv")["log_chart"].run({"x": "a", "y": ["b"]}, _ctx())
    ch = book.charts[0]
    assert len(ch["x"]) == app.CHART_MAX_POINTS and ch["x"][0] == 0 and ch["x"][-1] == 4999 and ch["points"] == 5000


def test_tool_errors_go_back_to_the_model(log_csv, tmp_path):
    book = app.VisionBook()
    t = _tools(book, log_csv)
    assert "No column" in t["log_stats"].run({"columns": ["Speed"]}, _ctx()).text
    assert "condition" in t["log_chart"].run({"y": ["Boost"], "where": "fast"}, _ctx()).text
    assert "matched none" in t["log_chart"].run({"y": ["Boost"], "where": "RPM > 99999"}, _ctx()).text
    assert "No data file" in t["log_stats"].run({"data": "data9"}, _ctx()).text
    gone = {x.name: x for x in app.data_tools(app.VisionBook(), {"data1": {"path": "", "name": "old.csv"}})}
    assert "no longer on this computer" in gone["log_stats"].run({}, _ctx()).text
    assert not book.charts and not book.calcs


def test_build_agent_offers_data_tools_only_with_a_log(lib_with_sample, log_csv):
    names = lambda loop: set(loop.tools)  # noqa: E731
    assert not {"log_stats", "log_chart"} & names(app.build_agent(lib_with_sample, ScriptedModel()))
    with_log = app.build_agent(lib_with_sample, ScriptedModel(),
                               data_files={"data1": {"path": str(log_csv), "name": "log.csv"}})
    assert {"log_stats", "log_chart"} <= names(with_log)


# ---- uploads ----
def test_upload_accepts_csv_by_type_or_name(tmp_home):
    chat = "0123456789ab"
    uid = app.save_upload(chat, b"a,b\n1,2\n", "application/vnd.ms-excel", "log.csv")
    assert uid.endswith(".csv") and app.upload_kind(uid) == "csv" and app.upload_path(chat, uid)
    assert app.save_upload(chat, b"a,b\n", "text/csv").endswith(".csv")
    assert app.save_upload(chat, b"a,b\n", "", "LOG.CSV").endswith(".csv")
    with pytest.raises(ValueError, match="text CSV"):
        app.save_upload(chat, b"\x00\x01binary", "application/octet-stream", "x.csv")
    with pytest.raises(ValueError, match="CSV log"):
        app.save_upload(chat, b"a,b\n", "text/plain", "notes.txt")


# ---- the answer path ----
class Recording(ScriptedModel):
    def __init__(self, answer):
        super().__init__(answer)
        self.seen = []

    def generate(self, messages, **kw):
        self.seen.append(json.dumps([m if isinstance(m, dict) else str(m) for m in messages], default=str))
        return super().generate(messages, **kw)


def test_answer_with_a_log_carries_the_chart_and_follow_ups_keep_it(tmp_home, lib_with_sample, log_csv):
    m = Recording("Boost follows target within 0.05 bar (data: log.csv).")
    m.script = [("log_stats", {"columns": ["Boost"]}),
                ("log_chart", {"x": "RPM", "y": ["Boost", "Target"]}),
                ("final_answer", {"answer": "Boost follows target within 0.05 bar (data: log.csv)."})]
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    session = app.ChatSession()
    evs = list(core.ask("", session, structured=True, attachments=[{"path": str(log_csv), "kind": "csv", "name": "log.csv"}]))
    ans = [e for e in evs if e.kind == "answer"][0]
    assert ans.data["charts"][0]["series"][1]["name"] == "Target" and len(ans.data["calcs"]) == 2
    first = m.seen[0]
    assert "Look at this log" in first and "Attached data data1 = log.csv: 100 rows" in first
    assert session.data_files == {"data1": {"path": str(log_csv), "name": "log.csv"}}
    # a follow-up with a second log: data1 stays data1, the new one is data2, both still usable
    m.calls = 0
    m.script = [("log_stats", {"data": "data1", "columns": ["RPM"]}),
                ("final_answer", {"answer": "RPM peaks at 6950 (data: log.csv)."})]
    evs = list(core.ask("and the second?", session, structured=True, attachments=[{"path": str(log_csv), "kind": "csv", "name": "two.csv"}]))
    assert "Attached data data2 = two.csv" in m.seen[-1] and set(session.data_files) == {"data1", "data2"}
    assert '"max": 6950.0' in json.dumps([e.data for e in evs if e.kind == "answer"])


def test_unreadable_log_is_reported_to_the_model(tmp_home, lib_with_sample, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("")
    m = Recording("It could not be read.")
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    s = app.ChatSession()
    list(core.ask("what's in it", s, attachments=[{"path": str(bad), "kind": "csv", "name": "bad.csv"}]))
    assert "could not be read" in m.seen[0] and "data1" in s.data_files


def test_server_csv_upload_ask_and_reopen(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h"))
    m = Recording("Peak boost 1.19 bar (data: log.csv).")
    m.script = [("log_chart", {"x": "RPM", "y": ["Boost"]}), ("final_answer", {"answer": "Peak boost 1.19 bar (data: log.csv)."})]
    core = app.Core(home=tmp_path / "h", model=m)
    core.library = lib_with_sample
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    try:
        h = {app.TOKEN_HEADER: srv.token}
        chat = requests.post(base + "/api/chat/new", json={}, headers=h, timeout=10).json()["chat"]
        up = requests.post(base + "/api/upload", params={"chat": chat, "name": "log.csv"}, data=LOG.encode(),
                           headers={**h, "Content-Type": "application/vnd.ms-excel"}, timeout=10).json()
        assert up["kind"] == "csv" and up["id"].endswith(".csv")
        got = requests.get(f"{base}/api/upload/{chat}/{up['id']}", headers=h, timeout=10)
        assert got.headers["Content-Type"].startswith("text/csv") and got.text == LOG
        assert requests.post(base + "/api/ask", json={"question": "boost?", "chat": chat, "attachments": [up]},
                             headers=h, timeout=10).status_code == 200
        r = requests.get(base + "/api/events", params={"chat": chat, "since": 0, "t": srv.token}, stream=True, timeout=60)
        evs = []
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data: "):
                evs.append(json.loads(line[6:]))
                if evs[-1]["kind"] == "done":
                    break
        ans = [e for e in evs if e["kind"] == "answer"][0]
        assert ans["data"]["charts"][0]["title"] == "Boost vs RPM" and ans["badge"] == "Datalog"
        msgs = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"]
        assert msgs[0]["att"] == [{"id": up["id"], "name": "log.csv", "kind": "csv"}]
        run = app.ChatRun(chat)  # a reopened chat (after a restart) still knows data1
        run.messages = msgs
        app.Chats._restore(run)
        assert run.session.data_files["data1"]["name"] == "log.csv"
    finally:
        srv.stop()

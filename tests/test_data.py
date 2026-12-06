"""Stage 6 T6.2 / T6.3: CSV logs (parsing, stats, charts) and the analysis sandbox."""
import threading
import time

import numpy as np
import pytest

import app


def _ctx():
    return app.LoopContext(stop=threading.Event())


LOG = "Time,RPM,Boost,Target\ns,rpm,bar,bar\n" + "\n".join(
    f"{i * 0.1:.1f},{2000 + i * 50},{0.2 + i * 0.01:.2f},{0.25 + i * 0.01:.2f}" for i in range(100)) + "\n"


@pytest.fixture
def log_csv(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(LOG)
    return p


def test_read_table_comma_units_row(log_csv):
    t = app.read_table(log_csv)
    assert t["columns"] == ["Time", "RPM", "Boost", "Target"] and t["rows"] == 100
    assert t["data"]["RPM"][0] == 2000.0 and t["data"]["Boost"][-1] == pytest.approx(1.19)
    assert "100 rows" in app.table_preview(t) and "RPM (number)" in app.table_preview(t)


def test_read_table_semicolon_decimal_comma_tab_dupes_blanks(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("# VCDS log\nMarker;RPM;RPM;Lambda\nA;1000;1;0,98\n;1500;;1,02\n")
    t = app.read_table(p)
    assert t["columns"] == ["Marker", "RPM", "RPM_2", "Lambda"]
    assert t["data"]["Lambda"] == [0.98, 1.02] and t["data"]["RPM_2"] == [1.0, None]
    assert t["data"]["Marker"] == ["A", ""]
    q = tmp_path / "b.csv"
    q.write_text("x\ty\n1\t2\n3\t4\n")
    assert app.read_table(q)["data"]["y"] == [2.0, 4.0]
    with pytest.raises(ValueError):
        (tmp_path / "e.csv").write_text("")
        app.read_table(tmp_path / "e.csv")


def test_mask_conditions(log_csv):
    t = app.read_table(log_csv)
    assert app._mask(t, "RPM > 6000").sum() == 19
    assert app._mask(t, "rpm >= 3000 and boost < 0.5").sum() == 10
    with pytest.raises(ValueError, match="condition"):
        app._mask(t, "RPM is big")
    with pytest.raises(ValueError, match="No column"):
        app._mask(t, "Speed > 3")


def test_log_stats_and_chart_tools(log_csv):
    book = app.VisionBook()
    t = {x.name: x for x in app.data_tools(book, {"data1": {"path": str(log_csv), "name": "log.csv"}}, python=False)}
    assert "analyze" not in t
    r = t["log_stats"].run({"columns": ["Boost"], "where": "RPM > 6000"}, _ctx())
    v = np.array([0.2 + i * 0.01 for i in range(81, 100)])
    assert f"max {app._fmt(v.max())}" in r.text and "(data: log.csv)" in r.text
    assert book.calcs[0]["result"]["Boost"]["n"] == 19
    c = t["log_chart"].run({"x": "RPM", "y": ["Boost", "Target"], "title": "Boost vs RPM"}, _ctx())
    assert "Chart added" in c.text
    ch = book.charts[0]
    assert ch["title"] == "Boost vs RPM" and len(ch["x"]) == 100 and [s["name"] for s in ch["series"]] == ["Boost", "Target"]
    assert app._marks_data(book)["charts"] == book.charts
    with pytest.raises(ValueError, match="No data file"):
        t["log_stats"].run({"data": "data9"}, _ctx())


def test_chart_downsamples(tmp_path):
    p = tmp_path / "big.csv"
    p.write_text("a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(5000)))
    book = app.VisionBook()
    t = {x.name: x for x in app.data_tools(book, {"data1": {"path": str(p), "name": "big.csv"}}, python=False)}
    t["log_chart"].run({"x": "a", "y": ["b"]}, _ctx())
    assert len(book.charts[0]["x"]) == app.CHART_MAX_POINTS


def test_upload_accepts_csv_by_name(tmp_home):
    uid = app.save_upload("0123456789ab", b"a,b\n1,2\n", "application/vnd.ms-excel", "log.csv")
    assert uid.endswith(".csv") and app.upload_kind(uid) == "csv" and app.upload_path("0123456789ab", uid)
    assert app.save_upload("0123456789ab", b"a,b\n", "text/csv").endswith(".csv")
    with pytest.raises(ValueError):
        app.save_upload("0123456789ab", b"\x00\x01binary", "application/octet-stream", "x.csv")
    with pytest.raises(ValueError):
        app.save_upload("0123456789ab", b"a,b\n", "text/plain", "notes.txt")


def test_analysis_setting():
    assert app.Settings().analysis_mode == "python"
    with pytest.raises(ValueError):
        app.apply_settings_patch(app.Settings(), {"analysis_mode": "shell"})
    assert app.apply_settings_patch(app.Settings(), {"analysis_mode": "formulas"}).analysis_mode == "formulas"


# ---- sandbox ----
TABLES = {"data1": {"columns": ["RPM", "Boost"], "rows": 3, "data": {"RPM": [1000.0, 2000.0, 3000.0],
                                                                    "Boost": [0.1, 0.5, None]}}}


def test_sandbox_runs_numpy_chart_table(tmp_home):
    code = ("r = data['data1']['RPM']\nprint('mean', r.mean())\nchart('b', r, data['data1']['Boost'], names=['boost'])\n"
            "table([[1, 2]], header=['a', 'b'])")
    res = app.run_sandbox(code, TABLES)
    assert res["error"] is None, res
    assert "mean 2000.0" in res["stdout"]
    assert res["charts"][0]["series"][0]["y"] == [0.1, 0.5, None] and res["tables"][0]["header"] == ["a", "b"]
    assert app.run_sandbox(code, TABLES)["stdout"] == res["stdout"]  # re-runs to the same output


@pytest.mark.parametrize("code,needle", [
    ("import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))", "not allowed"),
    ("import subprocess", "not allowed"),
    ("import ctypes", "not allowed"),
    ("open('/etc/hostname').read()", "outside the scratch"),
    ("open('../escape.txt', 'w').write('x')", "outside the scratch"),
    ("import urllib.request", "not allowed"),
])
def test_sandbox_blocks(tmp_home, code, needle):
    res = app.run_sandbox(code, TABLES)
    assert res["error"] and needle in res["error"], res


def test_sandbox_time_and_memory_limits(tmp_home):
    t0 = time.monotonic()
    res = app.run_sandbox("while True:\n    pass", TABLES, timeout_s=2)
    assert "time limit" in res["error"] and time.monotonic() - t0 < 8
    res = app.run_sandbox("import numpy as np\nx = np.ones(400_000_000)\nimport time\ntime.sleep(5)", TABLES,
                          timeout_s=20, max_mb=300)
    assert "memory limit" in res["error"] or "MemoryError" in (res["error"] or ""), res


def test_sandbox_stop(tmp_home):
    stop = threading.Event()
    threading.Timer(0.8, stop.set).start()
    res = app.run_sandbox("while True:\n    pass", TABLES, timeout_s=20, stop=stop)
    assert res["error"] == "stopped"


def test_analyze_tool_feeds_the_answer(tmp_home, log_csv):
    book = app.VisionBook()
    t = {x.name: x for x in app.data_tools(book, {"data1": {"path": str(log_csv), "name": "log.csv"}}, python=True)}
    r = t["analyze"].run({"code": "d = data['data1']\nprint(round(float(d['Boost'].max()), 2))\n"
                                  "chart('x', d['RPM'], d['Boost'])"}, _ctx())
    assert "1.19" in r.text and "(analysis)" in r.text and len(book.charts) == 1
    assert book.calcs[-1]["tool"] == "analyze"

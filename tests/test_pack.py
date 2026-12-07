"""Diagnostic data (v0.4 Stage 7 P2): the Revline pack in the store, its live link, and the lookup tools."""
import gzip
import hashlib
import http.server
import json
import shutil
import threading

import pytest

import app

PACK = {
    "meta": {"format": "revline-pack", "schema": 1, "id": "all", "version": "2026.12.01.0900", "make": "ALL",
             "title": "CarApp Decoded", "counts": {}},
    "obd_dtc": [["P0300", "Random/Multiple Cylinder Misfire Detected"], ["P0171", "System Too Lean (Bank 1)"]],
    "dtc": [["P0300", "Random/Multiple Cylinder Misfire Detected", "VAG"],
            ["P0171", "System too lean (Bank 1)", "VAG"],
            ["P0300", "Random/Multiple Cylinder Misfire Detected", "TOYOTA"]],
    "models": [["3C", "Passat", 2005, "Volkswagen", "VAG"], ["35", "CC", 2009, "Volkswagen", "VAG"]],
    "adaptation": [["0x026006c4", "Throttle Valve Adaptation", 120, "VAG"],
                   ["0x02600ca5", "Production Mode", 4075, "VAG"]],
    "actuator": [["0x0260aaaa", "Fan 1 Control Circuit", 2891, "VAG"]],
    "coding": [["Param_Count", "Country Coding", "VAG"]],
    "coding_values": [["Param_Count", "Country Coding", 6, "Deutschland", "VAG"]],
    "basic_setting": [["First Filling Of Fuel System", "Initial Fuel Filling", 11559, "VAG"]],
    "formulas": [[65537, "Y = X * 0.25;", "VAG"]],
    "strings": [[7, "Limited", "VAG"], [7, "Limited", "TOYOTA"]],
    "service_menu": [["Reset Memory", "Engine and ECT", "TOYOTA"]],
    "guides": [{"slot": "readiness", "title": "Readiness drive cycle", "steps": ["Drive."], "source": "GST p.1"}],
    "specs": [["Brakes (rear)", "Hex bolt, caliper to carrier", "35 Nm", "Brake_System.pdf p.58"]],
    "dtc_detail": [
        {"code": "P0300", "system": "engine", "model_year": "2014", "engine": "CBFA", "text": "Misfire detected",
         "criteria": "Crankshaft speed fluctuation > limit", "mil": "2 DCY", "models": ["35"], "source": "DTC QSB p.1"},
        {"code": "P0300", "system": "engine", "model_year": "2014", "engine": "CCTA", "text": "Misfire detected (CCTA)",
         "criteria": "CCTA-only criteria", "models": ["35"], "source": "DTC QSB p.9"}],
}


def _raw(pack=PACK):
    return gzip.compress(json.dumps(pack, separators=(",", ":")).encode())


def _index(raw, **meta):
    m = {**PACK["meta"], "url": "revline-all.pack", "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), **meta}
    return {"format": "revline-pack-index", "schema": 1, "packs": [m]}


@pytest.fixture
def lib(tmp_path, embedder):
    lib = app.Library(tmp_path / "home", embedder)
    yield lib
    lib.close()


def test_pack_typed_tables(lib):
    got = app.import_pack(lib, _raw())
    assert got["version"] == "2026.12.01.0900" and got["source"] == "pack:all"
    q = lambda t: lib._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: E731
    assert {t: q(t) for t in ("dtc", "obd_dtc", "dtc_detail", "adaptation", "actuator", "basic_setting", "coding",
                              "coding_values", "diag_models", "formulas", "strings")} == {
        "dtc": 3, "obd_dtc": 2, "dtc_detail": 2, "adaptation": 2, "actuator": 1, "basic_setting": 1, "coding": 1,
        "coding_values": 1, "diag_models": 2, "formulas": 1, "strings": 2}
    assert lib._db.execute("SELECT make, code, text FROM dtc WHERE make='TOYOTA'").fetchone()[1] == "P0300"
    # VAG + generic fault codes are search chunks (exact code and meaning), Toyota ones lookup-only
    assert got["chunks"] == 2 + 2 + 2
    hits = lib.search("P0300")
    assert hits and hits[0].evidence_id.startswith("dtc:") and hits[0].citation.startswith("(Diagnostic data:")
    assert lib.search("engine misfiring on several cylinders", kinds=["dtc"])
    assert lib.page_counts() == {}  # diagnostic data isn't a manual


def test_pack_rows_keep_every_key_and_export_is_exact(lib):
    app.import_pack(lib, _raw())
    keys = {r[0] for r in lib._db.execute("SELECT DISTINCT key FROM pack_rows")}
    assert {"guides", "specs", "service_menu", "dtc_detail", "strings"} <= keys
    raw, meta = app.export_pack(lib)
    assert json.loads(gzip.decompress(raw)) == PACK
    assert meta["sha256"] == hashlib.sha256(raw).hexdigest()


def test_dtc_detail_engine_fitments(lib):
    app.import_pack(lib, _raw())
    rows = lib._db.execute("SELECT f.engine, f.model_code FROM fitments f JOIN dtc_detail d ON d.id=f.target_id "
                           "WHERE f.target='dtc_detail' ORDER BY f.engine").fetchall()
    assert rows == [("CBFA", "35"), ("CCTA", "35")]


def test_lookup_dtc_filters_by_engine(lib):
    app.import_pack(lib, _raw())
    got = lib.lookup_dtc("p0300", {"make": "VW", "engine": "CBFA"})
    assert [t["make"] for t in got["texts"]] == ["VAG"] and got["generic"]
    assert [d["engine"] for d in got["details"]] == ["CBFA"] and "CCTA" not in json.dumps(got["details"])
    assert got["evidence_id"] == "dtc:VAG:P0300"
    both = lib.lookup_dtc("P0300")  # no car: every make, every detail
    assert {t["make"] for t in both["texts"]} == {"VAG", "TOYOTA"} and len(both["details"]) == 2
    out = app.LookupDtcTool(lib).forward(code="P0300", engine="CBFA", make="VW")
    assert out.startswith("[technical_reference] (Diagnostic data: VAG fault codes) dtc:VAG:P0300")
    assert "Crankshaft speed fluctuation" in out and "CCTA-only" not in out
    assert app.LookupDtcTool(lib).forward(code="P9999").startswith('No fault code "P9999"')
    # search with a car leaves out the CCTA-only detail chunk
    # one hit per evidence id; with a car, the CCTA-only detail chunk can't be the one shown
    assert "CCTA-only" in lib.search("CCTA-only criteria", kinds=["dtc"])[0].snippet
    cbfa = lib.search("CCTA-only criteria", kinds=["dtc"], vehicle={"make": "VW", "engine": "CBFA"})
    assert cbfa and not any("CCTA-only" in h.snippet for h in cbfa)
    assert not any(h.evidence_id.startswith("dtc:TOYOTA") for h in lib.search("misfire", vehicle={"make": "VW"}))
    ev = lib.open_evidence("dtc:VAG:P0300")
    assert "Random/Multiple Cylinder Misfire" in ev["text"] and ev["citation"] == "(Diagnostic data: VAG fault codes)"


def test_lookup_diag_finds_adaptation_by_words(lib):
    app.import_pack(lib, _raw())
    rows = lib.lookup_diag("adaptation", "throttle adaptation")
    assert rows[0]["text"] == "Throttle Valve Adaptation" and rows[0]["evidence_id"].startswith("diag:adaptation:")
    assert "Throttle Valve Adaptation" in lib.open_evidence(rows[0]["evidence_id"])["text"]
    assert lib.lookup_diag("coding_values", "country deutschland")[0]["text"].endswith("Deutschland")
    assert lib.lookup_diag("models", "CC")[0]["evidence_id"] == "diag:models:35"
    with pytest.raises(ValueError):
        lib.lookup_diag("flash", "x")
    assert app.LookupDiagTool(lib).forward(kind="actuator", query="fan").count("Fan 1 Control Circuit") == 1


def test_reimport_replaces_rows(lib):
    app.import_pack(lib, _raw())
    newer = json.loads(json.dumps(PACK))
    newer["meta"]["version"] = "2026.12.02.0900"
    newer["dtc"] = newer["dtc"][:1]
    got = app.import_pack(lib, _raw(newer))
    assert lib._db.execute("SELECT COUNT(*) FROM dtc").fetchone()[0] == 1
    assert lib._db.execute("SELECT COUNT(*) FROM sources WHERE kind='diag_pack'").fetchone()[0] == 1
    assert lib._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == got["chunks"]
    assert lib._db.execute("SELECT COUNT(*) FROM diag_fts").fetchone()[0] == 2 + 1 + 1 + 1 + 1 + 2


def test_bad_pack_changes_nothing(lib):
    app.import_pack(lib, _raw())
    before = lib._db.execute("SELECT COUNT(*) FROM pack_rows").fetchone()[0]
    raw = _raw()
    with pytest.raises(app.PackError, match="checksum"):
        app.import_pack(lib, raw, {"sha256": "0" * 64})
    with pytest.raises(app.PackError, match="can't be read"):
        app.import_pack(lib, raw[: len(raw) // 2])
    with pytest.raises(app.PackError, match="isn't a Revline pack"):
        app.import_pack(lib, gzip.compress(b'{"meta": {"format": "other"}}'))
    assert lib._db.execute("SELECT COUNT(*) FROM pack_rows").fetchone()[0] == before


# ---- Task 11: the linked source ----

def _folder_source(tmp_path, pack=PACK):
    d = tmp_path / "out" / "packs"
    d.mkdir(parents=True, exist_ok=True)
    raw = _raw(pack)
    (d / "revline-all.pack").write_bytes(raw)
    (d / "index.json").write_text(json.dumps(_index(raw, version=pack["meta"]["version"])))
    return d


def _core(tmp_path, monkeypatch, **settings):
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    app.save_settings(app.Settings(**settings))
    monkeypatch.setattr(app, "pack_token", lambda: None)
    return app.Core(home=home)


def test_folder_source_imports_once(tmp_path, monkeypatch):
    d = _folder_source(tmp_path)
    core = _core(tmp_path, monkeypatch, pack_source_kind="folder", pack_source=str(d))
    st = core.check_pack()
    assert st["state"] == "imported" and st["imported"]["version"] == "2026.12.01.0900"
    calls = []
    real = app.import_pack
    monkeypatch.setattr(app, "import_pack", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert core.check_pack()["state"] == "current" and calls == []  # same sha256: nothing re-imported
    newer = json.loads(json.dumps(PACK))
    newer["meta"]["version"] = "2026.12.05.1200"
    _folder_source(tmp_path, newer)  # the decode repo rebuilt its pack
    st = core.check_pack()
    assert st["state"] == "imported" and st["imported"]["version"] == "2026.12.05.1200" and calls == [1]
    core.library.close()


def _serve(root, handler_cls=None):
    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls or H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_address_source_with_local_http_server(tmp_path, monkeypatch):
    d = _folder_source(tmp_path)
    srv = _serve(d)
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/index.json"
        core = _core(tmp_path, monkeypatch, pack_source_kind="address", pack_source=url)
        st = core.check_pack()
        assert st["state"] == "imported" and st["imported"]["version"] == "2026.12.01.0900"
        assert core.library.lookup_dtc("P0171")["texts"]
        assert core.check_pack()["state"] == "current"
        core.library.close()
    finally:
        srv.shutdown()


def test_github_release_source(tmp_path, monkeypatch):
    raw = _raw()
    idx = json.dumps(_index(raw)).encode()
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization"), self.headers.get("Accept")))
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if self.path == "/repos/walladanger/obd-decode-project-vw/releases/tags/latest":
                body = json.dumps({"assets": [{"name": "index.json", "url": base + "/assets/1"},
                                              {"name": "revline-all.pack", "url": base + "/assets/2"}]}).encode()
            elif self.path == "/assets/1" and self.headers.get("Accept") == "application/octet-stream":
                body = idx
            elif self.path == "/assets/2" and self.headers.get("Accept") == "application/octet-stream":
                body = raw
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    srv = _serve(tmp_path, H)
    api = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        tok = "github_pat_11AAAAAAA0123456789abcdefghijklmnopqrstuvwxyzABCDEFGH"
        src = app.PackSource("github", "walladanger/obd-decode-project-vw", tok, api=api)
        chk = src.check(None)
        assert chk.changed and chk.version == "2026.12.01.0900"
        lib = app.Library(tmp_path / "home", app.Embedder())
        app.import_pack(lib, src.fetch(chk), chk.meta)
        assert lib.lookup_dtc("P0300")["details"]
        assert all(a == f"Bearer {tok}" for _p, a, _acc in seen)
        assert [acc for p, _a, acc in seen if p.startswith("/assets")] == ["application/octet-stream"] * 2
        assert not app.PackSource("github", "walladanger/obd-decode-project-vw", tok, api=api).check(chk.sha256).changed
        bad = app.PackSource("github", "someone/else", tok, api=api)
        with pytest.raises(app.PackError, match="404"):
            bad.check(None)
        lib.close()
    finally:
        srv.shutdown()


def test_bad_sha_or_truncated_keeps_old_data(tmp_path, monkeypatch):
    d = _folder_source(tmp_path)
    core = _core(tmp_path, monkeypatch, pack_source_kind="folder", pack_source=str(d))
    assert core.check_pack()["state"] == "imported"
    newer = json.loads(json.dumps(PACK))
    newer["meta"]["version"] = "2026.12.09.0000"
    raw = _raw(newer)
    (d / "revline-all.pack").write_bytes(raw[: len(raw) // 2])  # cut short mid-copy
    (d / "index.json").write_text(json.dumps(_index(raw, version="2026.12.09.0000")))
    st = core.check_pack()
    assert st["state"] == "error" and "cut short" in st["error"]
    assert st["imported"]["version"] == "2026.12.01.0900" and core.library.lookup_dtc("P0300")["texts"]
    (d / "revline-all.pack").write_bytes(_raw(PACK))  # right size? no: different bytes, same index
    st = core.check_pack()
    assert st["state"] == "error" and st["imported"]["version"] == "2026.12.01.0900"
    missing = _core(tmp_path / "x", monkeypatch, pack_source_kind="folder", pack_source=str(tmp_path / "nope"))
    assert missing.check_pack()["state"] == "error"
    core.library.close()
    missing.library.close()


def test_token_never_logged(tmp_path, monkeypatch):
    tok = "github_pat_11BBBBBBB0123456789abcdefghijklmnopqrstuvwxyzABCDEFGH"
    assert tok not in app.redact_text(f"Authorization: Bearer {tok}")
    assert app.REDACTED in app.redact_text(f"token={tok}")


def test_pack_api_and_settings(tmp_path, monkeypatch):
    import requests

    d = _folder_source(tmp_path)
    core = _core(tmp_path, monkeypatch)
    saved = {}
    monkeypatch.setattr(app, "set_pack_token", lambda t: saved.setdefault("t", t))
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    h = {app.TOKEN_HEADER: srv.token}
    try:
        r = requests.post(base + "/api/pack/check", json={}, headers=h, timeout=30)
        assert r.status_code == 400
        r = requests.post(base + "/api/pack/check", json={"pack_source_kind": "ftp", "pack_source": "x"}, headers=h,
                          timeout=30)
        assert r.status_code == 400
        r = requests.post(base + "/api/pack/check", json={"pack_source_kind": "folder", "pack_source": str(d)},
                          headers=h, timeout=30)
        assert r.status_code == 200 and r.json()["kind"] == "folder"
        for _ in range(200):
            st = requests.get(base + "/api/library", headers=h, timeout=30).json()["pack"]
            if st.get("state") not in ("checking", "importing"):
                break
            threading.Event().wait(0.2)
        assert st["state"] == "imported" and st["imported"]["version"] == "2026.12.01.0900"
        assert core.get_settings().pack_source == str(d)
        r = requests.post(base + "/api/pack/token", json={"token": " abc "}, headers=h, timeout=30)
        assert r.json() == {"saved": True} and saved["t"] == "abc"
    finally:
        srv.stop()
        core.library.close()


def test_real_pack_shape_if_present(tmp_path, embedder, monkeypatch):
    """The decode repo's real pack, when it's on this machine: typed counts match index.json and export is exact."""
    p = app.Path("/home/claude/obd-decode-project-vw/out/packs/revline-all.pack")
    if not p.exists():
        pytest.skip("real pack not here")
    monkeypatch.setattr(app, "PACK_EMBED_MAKES", ())  # skip the slow embedding of 13k codes in a test

    class NoEmbed(app.Embedder):
        def embed_docs(self, texts):
            return app.np.zeros((len(texts), 384), dtype=app.np.float32)

    lib = app.Library(tmp_path / "home", NoEmbed())
    idx = json.loads((p.parent / "index.json").read_text())["packs"][0]
    got = app.import_pack(lib, p.read_bytes(), idx)
    assert got["counts"] == idx["counts"]
    raw, meta = app.export_pack(lib)
    assert json.loads(gzip.decompress(raw)) == json.loads(gzip.decompress(p.read_bytes()))
    assert lib.lookup_dtc("P0300", {"make": "VW", "engine": "CBFA"})["details"]
    lib.close()

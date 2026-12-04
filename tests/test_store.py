"""Knowledge store (roadmap v0.4 Stage 7, P1): schema, media store, vector extension, location guard."""
import sqlite3

import pytest

import app

STORE_TABLES = {"sources", "pages", "sections", "figures", "legend_items", "specs", "tables_", "procedures", "steps",
                "chunks", "codes", "segments", "sentences", "scene_cuts", "links", "owners", "consents", "fitments",
                "media", "cars", "car_events", "pack_rows", "dtc", "dtc_detail", "obd_dtc", "diag_models",
                "adaptation", "actuator", "basic_setting", "coding", "coding_values", "formulas", "strings",
                "service_procs", "meta"}


def _names(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}


def test_open_store_creates_schema(tmp_path):
    db = tmp_path / "lib" / "carlib.db"
    conn = app.open_store(db)
    names = _names(conn)
    assert STORE_TABLES <= names
    assert {"chunks_fts", "diag_fts"} <= names
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    assert meta["schema_version"] == "1"
    assert meta["embed_model"] == app.EMBED_MODEL and meta["embed_dim"] == "384"
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn.close()
    again = app.open_store(db)  # reopening is a no-op
    assert dict(again.execute("SELECT key, value FROM meta")) == meta
    again.close()


def test_vector_table_when_extension_loads(tmp_path):
    conn = app.open_store(tmp_path / "carlib.db")
    if not app.vec_loaded(conn):
        pytest.skip("sqlite-vec not installed")
    assert "chunks_vec" in _names(conn)
    conn.close()


def test_fts_follows_chunks(tmp_path):
    conn = app.open_store(tmp_path / "carlib.db")
    conn.execute("INSERT INTO sources(id, kind, key) VALUES(1, 'manual', 'a.pdf')")
    conn.execute("INSERT INTO chunks(source_id, kind, page, text) VALUES(1, 'text', 1, 'loosen the caliper guide bolts')")
    assert conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'caliper'").fetchall() == [(1,)]
    conn.execute("DELETE FROM sources WHERE id=1")  # cascades to chunks, and the trigger to the FTS index
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'caliper'").fetchall() == []
    conn.close()


def test_store_from_newer_app_is_refused(tmp_path):
    db = tmp_path / "carlib.db"
    conn = app.open_store(db)
    conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    conn.close()
    with pytest.raises(app.StoreLocationError, match="newer"):
        app.open_store(db)


def test_media_put_is_content_addressed(tmp_path):
    conn = app.open_store(tmp_path / "carlib.db")
    media = app.MediaStore(tmp_path / "media")
    a = media.put(b"\xff\xd8 a page render", "jpg", "render", conn)
    b = media.put(b"\xff\xd8 a page render", "jpg", "render", conn)
    assert a == b
    files = [p for p in (tmp_path / "media").rglob("*") if p.is_file()]
    assert files == [tmp_path / "media" / a[:2] / f"{a}.jpg"]
    assert conn.execute("SELECT COUNT(*), MAX(mime), MAX(bytes) FROM media").fetchone() == (1, "image/jpeg", 16)
    assert media.path(a, conn) == files[0] and media.read(a, conn) == b"\xff\xd8 a page render"
    with pytest.raises(KeyError):
        media.path("0" * 64, conn)
    conn.close()


def test_media_put_file_goes_to_bulk_root(tmp_path):
    conn = app.open_store(tmp_path / "carlib.db")
    media = app.MediaStore(tmp_path / "media", tmp_path / "nas")
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\0\0\0 ftypmp42" * 100)
    sha = media.put_file(src, "mp4", "video", conn)
    assert media.path(sha, conn) == tmp_path / "nas" / sha[:2] / f"{sha}.mp4"
    assert media.path(sha, conn).read_bytes() == src.read_bytes()
    conn.close()


def test_video_source_needs_owner_and_consent(tmp_path):
    conn = app.open_store(tmp_path / "carlib.db")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO sources(kind, key, title) VALUES('video', 'yt:abc', 'Brake pads')")
    conn.execute("INSERT INTO owners(id, name) VALUES(1, 'VW master tech')")
    conn.execute("INSERT INTO consents(id, owner_id, granted_at, scope) VALUES(1, 1, '2026-12-01', 'all how-to videos')")
    conn.execute("INSERT INTO sources(kind, key, title, owner_id, consent_id) VALUES('video', 'yt:abc', 'Pads', 1, 1)")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE sources SET consent_id=NULL WHERE key='yt:abc'")
    conn.close()


def test_sync_vectors_rebuilds_after_a_build_without_the_extension(tmp_path, monkeypatch):
    import numpy as np

    db = tmp_path / "carlib.db"
    monkeypatch.setattr(app, "_load_vec", lambda conn: False)
    conn = app.open_store(db)  # written by a build that couldn't load sqlite-vec
    assert not app.vec_loaded(conn)
    conn.execute("INSERT INTO sources(id, kind, key) VALUES(1, 'manual', 'a.pdf')")
    vec = (np.ones(384) / np.sqrt(384)).astype(np.float32)
    conn.executemany("INSERT INTO chunks(source_id, kind, page, text, emb) VALUES(1, 'text', ?, 'x', ?)",
                     [(i, vec.tobytes()) for i in range(1, 6)])
    conn.close()
    monkeypatch.undo()
    conn = app.open_store(db)
    if not app.vec_loaded(conn):
        pytest.skip("sqlite-vec not installed")
    assert conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 5
    assert app.sync_vectors(conn) == 0  # already in step
    conn.close()


def test_network_and_synced_paths(tmp_path, monkeypatch):
    assert app.is_network_path(app.Path("\\\\nas\\share\\library"))
    assert app.is_network_path(app.Path("//nas/share/library"))
    assert not app.is_network_path(tmp_path)
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    (tmp_path / "OneDrive" / "docs").mkdir(parents=True)
    assert app.is_synced_path(tmp_path / "OneDrive" / "docs" / "library")
    assert not app.is_synced_path(tmp_path / "local")
    with pytest.raises(app.StoreLocationError, match="OneDrive"):
        app.check_store_location(tmp_path / "OneDrive" / "docs" / "library")
    with pytest.raises(app.StoreLocationError, match="network"):
        app.check_store_location(app.Path("\\\\nas\\share\\library"))
    app.check_store_location(tmp_path / "local")


# ---- Task 6: migration from v0.3's index.db (no OCR, no embedding) ----

def _v03_index(home, folder, embedder):
    """index.db exactly as v0.3 wrote it."""
    import datetime

    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "index.db")
    conn.executescript(app._V03_SCHEMA)
    for pdf in sorted(folder.glob("*.pdf")):
        pages = list(app.extract_pages(pdf, pdf.name))
        chunks = [c for p in pages for c in app.chunk_page(p)]
        embs = embedder.embed_docs([c.text for c in chunks])
        conn.executemany("INSERT INTO pages VALUES(?,?,?,?,?)",
                         [(p.file, p.page, p.text, p.diagram_text, int(p.has_images)) for p in pages])
        conn.executemany("INSERT INTO chunks(file,page,chunk_idx,kind,text,emb) VALUES(?,?,?,?,?,?)",
                         [(c.file, c.page, c.chunk_idx, c.kind, c.text, embs[j].tobytes()) for j, c in enumerate(chunks)])
        conn.execute("INSERT INTO files VALUES(?,?,?,?,?,?)",
                     (pdf.name, str(pdf), app._sha256(pdf), pdf.stat().st_mtime, len(pages),
                      datetime.datetime.now(datetime.timezone.utc).isoformat()))
    conn.commit()
    conn.close()


def test_migration_reuses_ocr_and_embeddings(tmp_path, embedder, _sample_pdf, monkeypatch):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    home = tmp_path / "home"
    _v03_index(home, folder, embedder)
    old = sqlite3.connect(home / "index.db")
    want_pages = old.execute("SELECT page, text, diagram_text FROM pages ORDER BY page").fetchall()
    want_chunks = old.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    old.close()

    def boom(*a, **kw):
        raise AssertionError("migration must not OCR or embed again")

    monkeypatch.setattr(app, "extract_pages", boom)
    monkeypatch.setattr(app.Embedder, "embed_docs", boom)
    lib = app.Library(home, embedder)
    events = []
    r = lib.index_folder(folder, lambda f, d, t, page=None, pages=None: events.append((d, page)))
    assert r.added == ["sample.pdf"] and r.skipped == [] and lib.migrated == ["sample.pdf"]
    sid = lib.source_id("sample.pdf")
    got = lib._db.execute("SELECT page, text, diagram_text FROM pages WHERE source_id=? ORDER BY page", (sid,)).fetchall()
    assert got == want_pages
    assert lib.stats()["chunks"] == want_chunks
    assert lib._db.execute("SELECT COUNT(*) FROM pages WHERE render_sha IS NOT NULL").fetchone()[0] == 2
    assert lib._db.execute("SELECT COUNT(*) FROM figures").fetchone()[0] >= 1  # page 2's diagram
    assert events[:3] == [(0, 0), (0, 1), (0, 2)]  # page progress still reported
    monkeypatch.undo()
    assert lib.search("caliper guide bolts")[0].page == 1
    assert not (home / "index.db").exists() and (home / "index.db.v03").exists()  # retired, kept as a backup
    assert lib.index_folder(folder).added == []  # nothing to redo
    lib.close()


def test_changed_pdf_is_not_migrated(tmp_path, embedder, _sample_pdf):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    home = tmp_path / "home"
    _v03_index(home, folder, embedder)
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%changed\n")
    lib = app.Library(home, embedder)
    r = lib.index_folder(folder)
    assert r.added == ["sample.pdf"] and lib.migrated == []  # read afresh
    assert (home / "index.db.v03").exists()  # nothing left to take over: retired
    lib.close()


# ---- Task 8: library folder, back up, move, network guard ----

def test_network_folder_refused(tmp_path, embedder, monkeypatch):
    with pytest.raises(app.StoreLocationError, match="network"):
        app.Library(tmp_path / "home", embedder, folder=app.Path("//nas/share/library"))
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    synced = tmp_path / "OneDrive" / "SmolAgent"
    with pytest.raises(app.StoreLocationError, match="OneDrive"):
        app.Library(tmp_path / "home", embedder, folder=synced)
    assert not synced.exists()  # nothing created


def _indexed(tmp_path, embedder, src, folder=None):
    import shutil

    pdfs = tmp_path / "pdfs"
    pdfs.mkdir(exist_ok=True)
    shutil.copy(src, pdfs / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder, folder=folder)
    lib.index_folder(pdfs)
    return lib


def test_backup_copies_db_and_missing_media(tmp_path, embedder, _sample_pdf):
    lib = _indexed(tmp_path, embedder, _sample_pdf)
    r = lib.backup(tmp_path / "backup")
    n_media = lib._db.execute("SELECT COUNT(*) FROM media").fetchone()[0]
    assert r["media_copied"] == n_media == r["media_total"] and n_media >= 3  # 2 renders + a figure crop
    again = lib.backup(tmp_path / "backup")  # only what's new is copied
    assert again["media_copied"] == 0
    with pytest.raises(ValueError):
        lib.backup(lib.store_dir)
    lib.close()
    restored = app.Library(tmp_path / "home2", embedder, folder=tmp_path / "backup")
    assert restored.page_counts() == {"sample.pdf": 2}
    assert restored.search("caliper guide bolts")[0].page == 1
    rec = restored.page_record("sample.pdf", 1)
    assert rec["render"].exists() and str(rec["render"]).startswith(str(tmp_path / "backup"))
    restored.close()


def test_settings_roundtrip_library_fields(tmp_home):
    s = app.Settings()
    assert (s.library_folder, s.video_folder, s.clip_lead_in_s) == ("", "", 3.0)
    s2 = app.apply_settings_patch(s, {"video_folder": "\\\\nas\\videos", "clip_lead_in_s": 4})
    assert s2.video_folder == "\\\\nas\\videos" and s2.clip_lead_in_s == 4.0
    for bad in ({"clip_lead_in_s": 1}, {"clip_lead_in_s": "3"}, {"clip_lead_in_s": True}):
        with pytest.raises(ValueError):
            app.apply_settings_patch(s, bad)
    with pytest.raises(ValueError, match="Move"):
        app.apply_settings_patch(s, {"library_folder": "D:\\Lib"})
    app.save_settings(s2)
    assert app.load_settings().clip_lead_in_s == 4.0


def test_move_library_then_switch_to_backup(tmp_path, embedder, _sample_pdf, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    _indexed(tmp_path, embedder, _sample_pdf).close()
    core = app.Core(home=home)
    old_dir = core.library.store_dir
    r = core.move_library(str(tmp_path / "moved"))
    assert r == {"folder": str(tmp_path / "moved"), "moved": True, "switched": False}
    assert core.library.store_dir == tmp_path / "moved" and core.get_settings().library_folder == str(tmp_path / "moved")
    assert not (old_dir / "carlib.db").exists() and not (old_dir / "media").exists()  # the old copy is gone
    assert core.library.search("caliper guide bolts")[0].page == 1
    assert app.render_page_jpeg(core.library, "sample.pdf", 2).exists()
    core.backup_library(str(tmp_path / "bk"))
    r = core.move_library(str(tmp_path / "bk"))  # a folder holding a library: use it as it is
    assert r["switched"] and core.library.page_counts() == {"sample.pdf": 2}
    info = core.library_info()
    assert info["folder"] == str(tmp_path / "bk") and info["figures"] >= 1 and info["db_mb"] > 0
    core.library.close()
    core2 = app.Core(home=home)  # the setting is remembered
    assert core2.library.store_dir == tmp_path / "bk"
    core2.library.close()


def test_bad_library_setting_falls_back_to_default(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    app.save_settings(app.Settings(library_folder="//nas/share/lib"))
    core = app.Core(home=home)
    assert core.library.store_dir == home / "library" and "network" in core.library_notice
    core.library.close()


def test_library_api_backup_and_move(tmp_path, embedder, _sample_pdf, monkeypatch):
    import requests

    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    _indexed(tmp_path, embedder, _sample_pdf).close()
    core = app.Core(home=home)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    h = {app.TOKEN_HEADER: srv.token}
    try:
        lib = requests.get(base + "/api/library", headers=h, timeout=30).json()
        assert lib["store"]["folder"] == str(home / "library") and lib["store"]["figures"] >= 1
        r = requests.post(base + "/api/library/backup", json={"folder": str(tmp_path / "bk")}, headers=h, timeout=60)
        assert r.status_code == 200 and r.json()["media_copied"] >= 3
        r = requests.post(base + "/api/library/move", json={"folder": "//nas/share/x"}, headers=h, timeout=30)
        assert r.status_code == 400 and "network" in r.json()["error"]
        r = requests.post(base + "/api/library/move", json={"folder": ""}, headers=h, timeout=30)
        assert r.status_code == 400
        r = requests.post(base + "/api/library/move", json={"folder": str(tmp_path / "new")}, headers=h, timeout=60)
        assert r.status_code == 200 and r.json()["moved"]
        assert requests.post(base + "/api/library/backup", json={"folder": "x"}, timeout=5).status_code == 403
    finally:
        srv.stop()
        core.library.close()

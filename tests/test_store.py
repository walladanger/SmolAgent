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

"""Library on the knowledge store (v0.4 Stage 7 P1, Tasks 2-3): manuals written per source in one transaction,
sections from bookmarks, fitments, and search (codes + FTS5 + vectors, filters, odd queries, fallback, speed)."""
import shutil
import threading
import time

import numpy as np
import pytest

import app


def _pdf(path, pages, toc=None):
    import pymupdf as fitz

    doc = fitz.open()
    for text in pages:
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(72, 72, 520, 700), text, fontsize=11)
    if toc:
        doc.set_toc(toc)
    doc.save(path)
    doc.close()
    return path


def _folder(tmp_path, name="pdfs"):
    f = tmp_path / name
    f.mkdir(exist_ok=True)
    return f


def test_store_lives_in_library_folder(lib_with_sample):
    assert lib_with_sample.db_path == lib_with_sample.home / "library" / "carlib.db"
    assert lib_with_sample.db_path.exists()
    assert not (lib_with_sample.home / "index.db").exists()


def test_custom_library_folder(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path)
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder, folder=tmp_path / "elsewhere")
    lib.index_folder(folder)
    assert (tmp_path / "elsewhere" / "carlib.db").exists()
    assert lib.page_counts() == {"sample.pdf": 2}
    lib.close()


def test_sections_from_bookmarks(tmp_path, embedder):
    folder = _folder(tmp_path)
    _pdf(folder / "brakes.pdf", ["Brake system overview. Brake fluid DOT 4.", "Front brake caliper removal.",
                                 "Rear brake caliper removal.", "Parking brake cable adjustment."],
         toc=[[1, "Brakes", 1], [2, "Front brakes", 2], [2, "Rear brakes", 3], [1, "Parking brake", 4]])
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    db = lib._db
    secs = db.execute("SELECT id, parent_id, level, title, page_from, page_to FROM sections ORDER BY id").fetchall()
    by_title = {s[3]: s for s in secs}
    assert [(s[3], s[4], s[5]) for s in secs] == [("Brakes", 1, 3), ("Front brakes", 2, 2), ("Rear brakes", 3, 3),
                                                  ("Parking brake", 4, 4)]
    assert by_title["Front brakes"][1] == by_title["Brakes"][0] and by_title["Brakes"][1] is None
    for page, sec_id in db.execute("SELECT page, section_id FROM chunks"):
        want = {1: "Brakes", 2: "Front brakes", 3: "Rear brakes", 4: "Parking brake"}[page]
        assert sec_id == by_title[want][0]
    lib.close()


def test_toc_sections_edge_cases():
    # bookmarks pointing outside the document are dropped; a sibling on the same page ends at that page
    secs = app.toc_sections([[1, "A", 1], [1, "B", 1], [2, "B1", 2], [1, "Out", 99], [1, "Neg", -1]], 3)
    assert secs == [(-1, 1, "A", 1, 1), (-1, 1, "B", 1, 3), (1, 2, "B1", 2, 3)]
    assert app.section_for_page(secs, 2) == 2 and app.section_for_page(secs, 1) == 1


def test_fitment_saved_per_source(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path)
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder, fitment={"make": "VW", "model": "CC", "engine": "CBFA, CCTA", "year_from": "2009"})
    rows = lib._db.execute("SELECT target, make, model, engine, year_from FROM fitments ORDER BY engine").fetchall()
    assert rows == [("source", "VW", "CC", "CBFA", 2009), ("source", "VW", "CC", "CCTA", 2009)]
    # re-import without a fitment keeps it; with one replaces it
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%changed\n")
    lib.index_folder(folder)
    assert lib._db.execute("SELECT COUNT(*) FROM fitments").fetchone()[0] == 2
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%again\n")
    lib.index_folder(folder, fitment={"make": "VW", "engine": "CNNA"})
    assert lib._db.execute("SELECT engine FROM fitments").fetchall() == [("CNNA",)]
    lib.close()


def test_reimport_keeps_source_id(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path)
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    sid = lib.source_id("sample.pdf")
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%changed\n")
    assert lib.index_folder(folder).updated == ["sample.pdf"]
    assert lib.source_id("sample.pdf") == sid  # evidence ids (pg:<source>:<page>) stay valid
    assert lib.search("caliper guide bolts")[0].evidence_id == f"pg:{sid}:1"
    with pytest.raises(KeyError):
        lib.source_id("nope.pdf")
    lib.close()


def test_readers_see_old_rows_during_reimport(tmp_path, embedder, monkeypatch):
    folder = _folder(tmp_path)
    _pdf(folder / "m.pdf", ["Old text about the caliper."])
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    _pdf(folder / "m.pdf", ["New text about the rotor."])
    inside, release = threading.Event(), threading.Event()
    real = app.Library._insert_chunks

    def paused(self, *a, **kw):
        real(self, *a, **kw)
        inside.set()  # rows rewritten, transaction still open
        assert release.wait(20)

    monkeypatch.setattr(app.Library, "_insert_chunks", paused)
    t = threading.Thread(target=lib.index_folder, args=(folder,))
    t.start()
    try:
        assert inside.wait(30)
        got = {}
        r = threading.Thread(target=lambda: got.update(text=lib.page_text("m.pdf", 1)[0],
                                                       hits=lib.search("caliper"), stats=lib.stats()))
        r.start()
        r.join(10)
        assert "text" in got, "a reader blocked on the import"
        assert "Old text" in got["text"] and got["hits"] and got["hits"][0].page == 1
    finally:
        release.set()
        t.join(30)
    assert "New text" in lib.page_text("m.pdf", 1)[0]
    lib.close()


# ---- search (Task 3) ----

def test_hit_has_store_fields(lib_with_sample):
    h = lib_with_sample.search("caliper guide bolts")[0]
    sid = lib_with_sample.source_id("sample.pdf")
    assert (h.evidence_id, h.source_title, h.tier) == (f"pg:{sid}:1", "sample", "manual")


def test_code_exact_hit_first(tmp_path, embedder):
    folder = _folder(tmp_path)
    pages = [f"General notes on the suspension, page {i}. Check the ride height and the body sensors." for i in range(6)]
    pages[4] = "Left Front Body Acceleration Sensor -G341- removing and installing."
    _pdf(folder / "susp.pdf", pages)
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    assert lib.search("G341")[0].page == 5
    assert lib.search("which sensor is g341?")[0].page == 5
    assert lib._db.execute("SELECT code, kind FROM codes").fetchall() == [("G341", "part_code")]
    lib.close()


@pytest.mark.parametrize("q", ['"-G341-"', "M14 x 1.5", "*", '"', "P0300?", "", "   ", "NEAR(a b)", "a AND OR NOT",
                               "(((", "col:value", "^start", "über-Öl", "-", "'; DROP TABLE chunks; --"])
def test_odd_queries_never_raise(lib_with_sample, q):
    assert isinstance(lib_with_sample.search(q), list)
    assert lib_with_sample.stats()["chunks"] > 0


def test_fts_query_quotes_everything():
    assert app._fts_query('caliper "guide" bolts') == '"caliper" OR "guide" OR "bolts"'
    assert app._fts_query('*"^') == ""
    assert app._fts_query("M14 x 1.5") == '"m14" OR "x" OR "1" OR "5"'


def test_numpy_fallback_matches_vec(lib_with_sample):
    lib = lib_with_sample
    if not lib.vec:
        pytest.skip("sqlite-vec not installed")
    qv = lib.embedder.embed_query("how do I take off the brake caliper")
    via_vec = lib._vec_candidates(qv, 5)
    lib.vec = False
    try:
        assert lib._vec_candidates(qv, 5) == via_vec
        assert lib.search("how do I take off the brake caliper")[0].page == 1
    finally:
        lib.vec = True


def test_vehicle_filter(tmp_path, embedder):
    folder = _folder(tmp_path)
    _pdf(folder / "ccta.pdf", ["Timing chain tensioner for the CCTA engine: replace the tensioner."])
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder, fitment={"make": "VW", "engine": "CCTA"})
    _pdf(folder / "general.pdf", ["Timing chain tensioner checks that apply to every engine."])
    lib.index_folder(folder)  # no fitment: applies to any car
    files = lambda v: {h.file for h in lib.search("timing chain tensioner", vehicle=v)}  # noqa: E731
    assert files(None) == {"ccta.pdf", "general.pdf"}
    assert files({"engine": "CBFA"}) == {"general.pdf"}
    assert files({"engine": "ccta", "make": "VW"}) == {"ccta.pdf", "general.pdf"}
    assert files({"make": "Audi"}) == {"general.pdf"}
    lib.close()


def test_kind_and_tier_filters(lib_with_sample):
    assert {h.kind for h in lib_with_sample.search("relay", kinds=["text"])} <= {"text"}
    assert lib_with_sample.search("relay 167", kinds=["diagram"])[0].page == 2
    assert lib_with_sample.search("caliper", tiers=["forum"]) == []


def test_fitment_rules():
    rows = [{"make": "VW", "engine": "CBFA", "year_from": 2009, "year_to": 2012}]
    assert app.fitment_matches([], {"engine": "X"})
    assert app.fitment_matches(rows, None)
    assert app.fitment_matches(rows, {"engine": "cbfa", "year": 2010})
    assert not app.fitment_matches(rows, {"engine": "CBFA", "year": 2014})
    assert not app.fitment_matches(rows, {"make": "Audi"})
    assert app.fitment_rows({"engine": "A B", "model_code": "3C, 35"}) and len(app.fitment_rows(
        {"engine": "A B", "model_code": "3C, 35"})) == 4
    assert app.fitment_rows({}) == [] and app.fitment_rows(None) == []


class _HashEmbedder:
    """Deterministic, model-free vectors for big synthetic libraries."""

    def embed_docs(self, texts):
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2 ** 32))
            out[i] = rng.standard_normal(384)
        return app._unit(out)

    def embed_query(self, text):
        return self.embed_docs([text])[0]


def test_first_search_fast(tmp_path):
    lib = app.Library(tmp_path / "home", _HashEmbedder())
    conn = lib._writer()
    rng = np.random.default_rng(1)
    words = ["caliper", "rotor", "bolt", "torque", "sensor", "relay", "fuse", "coolant", "pump", "valve", "hose",
             "bracket", "gasket", "seal", "pipe", "clamp", "nut", "washer", "cover", "housing"]
    conn.execute("BEGIN")
    conn.execute("INSERT INTO sources(id, kind, key, title, pages) VALUES(1, 'manual', 'big.pdf', 'big', 2000)")
    vecs = app._unit(rng.standard_normal((20000, 384)).astype(np.float32))
    for i in range(20000):
        text = " ".join(rng.choice(words, 12)) + f" item {i}"
        cid = conn.execute("INSERT INTO chunks(source_id, kind, page, text, emb) VALUES(1, 'text', ?, ?, ?)",
                           (i // 10 + 1, text, vecs[i].tobytes())).lastrowid
        if lib.vec:
            conn.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES(?,?)", (cid, vecs[i].tobytes()))
    conn.execute("COMMIT")
    lib.close()
    lib = app.Library(tmp_path / "home", _HashEmbedder())
    t0 = time.perf_counter()
    hits = lib.search("caliper torque bolt")
    took = time.perf_counter() - t0
    assert hits and took < 0.3, f"first search took {took:.3f} s"
    lib.close()


def test_store_bench_cli_small(tmp_home, capsys):
    import json

    assert app.main(["--store-bench", "3000"]) == 0
    out = json.loads(capsys.readouterr().out)
    for k in ("first_search_ms", "p50_ms", "p95_ms", "rss_mb", "db_mb", "build_s", "code_search_ms"):
        assert isinstance(out[k], (int, float)), k
    assert out["chunks"] == 3000 and app.Path(out["report"]).is_file()
    assert out["first_search_ms"] < 2000

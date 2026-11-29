import shutil

import pytest

import app


def _folder(tmp_path, *pdfs):
    folder = tmp_path / "pdfs"
    folder.mkdir(exist_ok=True)
    for src, name in pdfs:
        shutil.copy(src, folder / name)
    return folder


def test_keyword_search_finds_page(lib_with_sample):
    h = lib_with_sample.search("caliper guide bolts")[0]
    assert (h.file, h.page) == ("sample.pdf", 1)


def test_paraphrase_search_finds_page(lib_with_sample):
    assert lib_with_sample.search("how do I take off the brake caliper")[0].page == 1


def test_diagram_label_search(lib_with_sample):
    h = lib_with_sample.search("relay 167")[0]
    assert (h.page, h.kind) == (2, "diagram")
    assert lib_with_sample.diagram_pages("sample.pdf") == {2}


def test_incremental_reindex(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path, (_sample_pdf, "sample.pdf"))
    lib = app.Library(tmp_path / "home", embedder)
    assert lib.index_folder(folder).added == ["sample.pdf"]
    r = lib.index_folder(folder)
    assert r.added == [] and r.updated == [] and r.removed == []
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%changed\n")
    r = lib.index_folder(folder)
    assert r.updated == ["sample.pdf"] and r.added == []
    (folder / "sample.pdf").unlink()
    r = lib.index_folder(folder)
    assert r.removed == ["sample.pdf"]
    assert lib.search("caliper") == []


def test_corrupt_pdf_skipped_others_indexed(tmp_path, embedder, _sample_pdf, corrupt_pdf):
    folder = _folder(tmp_path, (_sample_pdf, "sample.pdf"), (corrupt_pdf, "bad.pdf"))
    lib = app.Library(tmp_path / "home", embedder)
    r = lib.index_folder(folder)
    assert r.skipped[0][0] == "bad.pdf" and "sample.pdf" in r.added
    assert lib.stats()["files"] == 1


def test_unexpected_exception_skips_file_and_continues(tmp_path, embedder, _sample_pdf, monkeypatch):
    folder = _folder(tmp_path, (_sample_pdf, "a.pdf"), (_sample_pdf, "b.pdf"))
    real = app.extract_pages

    def flaky(path, rel, *a, **kw):
        if rel == "a.pdf":
            yield next(real(path, rel, *a, **kw))
            raise RuntimeError("ocr blew up")
        yield from real(path, rel, *a, **kw)

    monkeypatch.setattr(app, "extract_pages", flaky)
    lib = app.Library(tmp_path / "home", embedder)
    r = lib.index_folder(folder)
    assert r.added == ["b.pdf"]
    assert r.skipped == [("a.pdf", "RuntimeError: ocr blew up")]
    assert "a.pdf" not in lib.page_counts()
    assert lib.stats()["files"] == 1


def test_interrupted_index_resumes(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path, (_sample_pdf, "a.pdf"), (_sample_pdf, "b.pdf"))
    home = tmp_path / "home"

    def boom(file, i, n):
        if i >= 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        app.Library(home, embedder).index_folder(folder, progress=boom)
    lib = app.Library(home, embedder)
    r = lib.index_folder(folder)
    assert r.added == ["b.pdf"]
    assert lib.stats()["files"] == 2


def test_hit_snippet_length(lib_with_sample):
    hits = lib_with_sample.search("brake")
    assert hits and all(len(h.snippet) <= 400 for h in hits)


def test_page_text_and_counts(lib_with_sample):
    text, diagram = lib_with_sample.page_text("sample.pdf", 1)
    assert "caliper" in text and diagram == ""
    assert "RELAY" in lib_with_sample.page_text("sample.pdf", 2)[1].upper()
    with pytest.raises(KeyError):
        lib_with_sample.page_text("sample.pdf", 99)
    assert lib_with_sample.page_counts() == {"sample.pdf": 2}
    assert lib_with_sample.pdf_path("sample.pdf").name == "sample.pdf"
    s = lib_with_sample.stats()
    assert s["files"] == 1 and s["pages"] == 2 and s["chunks"] >= 2 and s["ocr_pages"] >= 1
    assert s["last_indexed"]


def test_model_dir(monkeypatch):
    monkeypatch.delenv("SMOLAGENT_MODEL_DIR", raising=False)
    assert app.model_dir() is None
    monkeypatch.setenv("SMOLAGENT_MODEL_DIR", "/x")
    assert str(app.model_dir()) in ("/x", "\\x")


def test_embedder_shapes(embedder):
    import numpy as np

    d = embedder.embed_docs(["hello", "world"])
    assert d.shape == (2, 384) and d.dtype == np.float32
    assert abs(float(np.linalg.norm(d[0])) - 1.0) < 1e-4
    assert embedder.embed_query("hi").shape == (384,)


class _ShortEmbedder:
    """Returns no vectors, so the chunk insert raises IndexError after pages were already inserted."""

    def embed_docs(self, texts):
        import numpy as np

        return np.zeros((0, 384), dtype=np.float32)

    def embed_query(self, text):
        raise AssertionError("not used")


def test_failed_write_leaves_no_orphan_rows(tmp_path, _sample_pdf):
    folder = _folder(tmp_path, (_sample_pdf, "sample.pdf"))
    lib = app.Library(tmp_path / "home", _ShortEmbedder())
    r = lib.index_folder(folder)
    assert r.added == [] and r.skipped and r.skipped[0][0] == "sample.pdf"
    assert r.skipped[0][1].startswith("IndexError")
    s = lib.stats()
    assert s["files"] == 0 and s["pages"] == 0 and s["chunks"] == 0


def test_failed_rewrite_keeps_old_rows(tmp_path, embedder, _sample_pdf):
    folder = _folder(tmp_path, (_sample_pdf, "sample.pdf"))
    home = tmp_path / "home"
    lib = app.Library(home, embedder)
    lib.index_folder(folder)
    before = lib.stats()
    (folder / "sample.pdf").write_bytes((folder / "sample.pdf").read_bytes() + b"\n%changed\n")
    lib.embedder = _ShortEmbedder()
    r = lib.index_folder(folder)
    assert r.updated == [] and r.skipped[0][0] == "sample.pdf"
    after = lib.stats()
    assert {k: after[k] for k in ("files", "pages", "chunks")} == {k: before[k] for k in ("files", "pages", "chunks")}
    lib.embedder = embedder
    assert lib.search("caliper guide bolts")[0].page == 1


# ---- final fix wave ----
import sqlite3  # noqa: E402

from conftest import HAS_PROC_FD, open_files_under  # noqa: E402


@pytest.mark.skipif(not HAS_PROC_FD, reason="needs /proc/self/fd")
def test_library_close_releases_db_files(lib_with_sample):
    home = lib_with_sample.home
    assert open_files_under(home)  # index.db (and its WAL files) are open while the library is in use
    lib_with_sample.close()
    lib_with_sample.close()  # idempotent
    assert open_files_under(home) == []
    shutil.rmtree(home)  # what TemporaryDirectory cleanup does
    assert not home.exists()
    with pytest.raises(sqlite3.ProgrammingError):
        lib_with_sample.page_counts()

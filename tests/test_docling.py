"""Docling integration: mode selection, the 2B download, parsing fallbacks, typed chunks, the parse cache and the
indexing path. No GPU, network or Docling models needed: converters and documents are fakes shaped like Docling's."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import app


# ---- fakes shaped like docling-core's DoclingDocument -------------------------------------------------------

class BBox:
    """A bottom-left-origin box like docling-core's BoundingBox (t > b)."""

    def __init__(self, l, t, r, b):
        self.l, self.t, self.r, self.b = l, t, r, b

    def to_top_left_origin(self, page_height):
        return BBox(self.l, page_height - self.t, self.r, page_height - self.b)


def item(label, text="", page=1, box=(10, 790, 200, 760), **kw):
    prov = [SimpleNamespace(page_no=page, bbox=BBox(*box))] if page else []
    return SimpleNamespace(label=SimpleNamespace(value=label), text=text, prov=prov, **kw)


def table(md, caption="", page=2, box=(50, 700, 550, 500)):
    t = item("table", "", page, box)
    t.export_to_markdown = lambda doc=None: md
    t.caption_text = lambda doc: caption
    return t


def figure(caption, page=2, box=(50, 450, 550, 100)):
    f = item("picture", "", page, box)
    f.caption_text = lambda doc: caption
    return f


def fake_doc():
    items = [
        item("page_header", "VW Golf workshop manual"),
        item("title", "Brakes"),
        item("section_header", "Front brake caliper", level=1),
        item("text", "Loosen the two caliper guide bolts."),
        item("list_item", "Lift the caliper off the rotor.", marker="1."),
        table("| Item | Torque |\n|---|---|\n| Guide bolt | 28 Nm |", caption="Tightening torques"),
        figure("Caliper and carrier, exploded view"),
        item("page_footer", "Page 2"),
    ]
    pages = {1: SimpleNamespace(size=SimpleNamespace(height=800)), 2: SimpleNamespace(size=SimpleNamespace(height=800))}
    return SimpleNamespace(iterate_items=lambda: [(i, 0) for i in items], pages=pages)


class FakeConverter:
    def __init__(self, doc=None, error=None, calls=None, mode=""):
        self.doc, self.error, self.calls, self.mode = doc, error, calls if calls is not None else [], mode

    def convert(self, path, raises_on_error=True):
        self.calls.append((self.mode, Path(path).name))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(status=SimpleNamespace(value="success"), document=self.doc or fake_doc(), errors=[])


@pytest.fixture
def with_docling(monkeypatch, tmp_path):
    """Docling 'installed', with an empty models folder (factories stand in for the converters)."""
    monkeypatch.setattr(app, "docling_available", lambda: True)
    monkeypatch.setattr(app, "_docling_retry_tried", False)
    monkeypatch.setenv("SMOLAGENT_DOCLING_MODELS", str(tmp_path / "docling-models"))
    app._converters.clear()
    return tmp_path / "docling-models"


# ---- 1. chunks ------------------------------------------------------------------------------------------------

def test_docling_to_chunks_types_and_metadata():
    chunks = app.docling_to_chunks(fake_doc(), "/manuals/golf.pdf", "docling_standard")
    assert [c["type"] for c in chunks] == ["text", "table", "figure"]
    text, tab, fig = chunks
    assert text["heading_path"] == ["Brakes", "Front brake caliper"]
    assert text["text"].startswith("Brakes > Front brake caliper\n")
    assert "Loosen the two caliper guide bolts." in text["text"] and "1. Lift the caliper" in text["text"]
    assert "VW Golf workshop manual" not in text["text"] and "Page 2" not in text["text"]  # header/footer left out
    assert text["page"] == 1 and text["bbox"] == [10.0, 10.0, 200.0, 40.0]  # top-left origin
    assert tab["page"] == 2 and tab["caption"] == "Tightening torques"
    assert "| Guide bolt | 28 Nm |" in tab["text"] and "section: Brakes > Front brake caliper" in tab["text"]
    assert tab["bbox"] == [50.0, 100.0, 550.0, 300.0]
    assert fig["text"].startswith("Figure: Caliper and carrier") and fig["page"] == 2
    for c in chunks:
        assert c["source_path"] == "/manuals/golf.pdf" and c["parser"] == "docling_standard"
        assert set(c) >= {"type", "text", "page", "bbox", "source_path", "parser", "heading_path"}


def test_docling_to_chunks_long_text_is_split_and_missing_prov_is_none():
    long = item("text", "word " * 600, page=None)
    doc = SimpleNamespace(iterate_items=lambda: [(long, 0)], pages={})
    chunks = app.docling_to_chunks(doc, "a.pdf")
    assert len(chunks) > 1 and all(c["page"] is None and c["bbox"] is None for c in chunks)


# ---- 2. mode selection --------------------------------------------------------------------------------------

def test_choose_mode_by_hardware_and_override():
    assert app.choose_docling_mode("auto", cuda=True, available=True) == "vlm_2b"
    assert app.choose_docling_mode("auto", cuda=False, available=True) == "standard"
    assert app.choose_docling_mode("standard", cuda=True, available=True) == "standard"
    assert app.choose_docling_mode("vlm_2b", cuda=False, available=True) == "vlm_2b"
    assert app.choose_docling_mode("legacy", cuda=True, available=True) == "legacy"
    assert app.choose_docling_mode("auto", cuda=True, available=False) == "legacy"  # e.g. the installer build
    assert app.choose_docling_mode("nonsense", cuda=False, available=True) == "standard"


def test_choose_mode_mocks_torch_cuda(monkeypatch):
    monkeypatch.setattr(app, "docling_available", lambda: True)
    monkeypatch.setattr(app, "cuda_available", lambda: True)
    assert app.choose_docling_mode() == "vlm_2b"
    monkeypatch.setattr(app, "cuda_available", lambda: False)
    assert app.choose_docling_mode() == "standard"


def test_preset_id_is_the_2b_model():
    assert app.DOCLING_VLM_PRESET == "granite_docling_v2_2b"
    assert app.DOCLING_VLM_REPO == "ibm-granite/granite-docling-v2-2b"
    assert app.docling_model_path(Path("m")).name == "ibm-granite--granite-docling-v2-2b"


# ---- 3. cache key ---------------------------------------------------------------------------------------------

def test_cache_key_changes_with_mode_and_model():
    a = app.compute_cache_key("abc", "standard")
    assert a == app.compute_cache_key("abc", "standard")
    assert a != app.compute_cache_key("abc", "vlm_2b")
    assert a != app.compute_cache_key("abd", "standard")
    assert app.compute_cache_key("abc", "vlm_2b") != app.compute_cache_key("abc", "vlm_2b", "granite_docling_v2_500m")


def test_parse_cache_round_trip(tmp_path):
    app.save_cached_parse(tmp_path, "k", [{"type": "text", "text": "x", "page": 1}])
    assert app.load_cached_parse(tmp_path, "k") == [{"type": "text", "text": "x", "page": 1}]
    assert app.load_cached_parse(tmp_path, "missing") is None
    (tmp_path / "bad.json.gz").write_bytes(b"not gzip")
    assert app.load_cached_parse(tmp_path, "bad") is None


# ---- 4. model download and fallback -------------------------------------------------------------------------

def test_ensure_models_failure_is_reported_not_raised(tmp_path):
    def boom(**kw):
        raise OSError("no network")
    st = app.ensure_docling_models(output_dir=tmp_path, downloader=boom)
    assert st["status"] == "failed" and "no network" in st["error"]


def test_ensure_models_downloads_the_2b_and_then_reports_present(tmp_path):
    seen = {}

    def fake_download(output_dir, force, progress, with_granite_docling_v2_2b):
        seen.update(force=force, two_b=with_granite_docling_v2_2b)
        d = Path(output_dir) / "ibm-granite--granite-docling-v2-2b"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"0" * 10)
    pcts = []
    st = app.ensure_docling_models(lambda pct, text: pcts.append((pct, text)), output_dir=tmp_path,
                                   downloader=fake_download)
    assert st["status"] == "downloaded" and seen == {"force": False, "two_b": True}
    assert pcts[0] == (0, "Downloading Docling document-understanding model (2B)") and pcts[-1][0] == 100
    again = app.ensure_docling_models(output_dir=tmp_path, downloader=lambda **kw: pytest.fail("downloaded twice"))
    assert again["status"] == "present"


def test_ensure_models_without_docling_is_unavailable(tmp_path):
    assert app.ensure_docling_models(output_dir=tmp_path)["status"] == "unavailable"


def test_core_records_a_failed_download_and_keeps_going(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    monkeypatch.setattr(app, "ensure_docling_models", lambda progress=None: {"status": "failed", "error": "offline"})
    core = app.Core(home=tmp_path)
    try:
        assert core.ensure_docling()["status"] == "failed"
        s = app.load_settings()
        assert (s.docling_model_status, s.docling_model_error) == ("failed", "offline")
        assert s.parser_mode == "auto"  # Auto still resolves to Standard on CPU (or per manual on a GPU)
    finally:
        core.library.close()


def test_vlm_oom_retries_once_with_standard(with_docling, _sample_pdf):
    calls = []

    def factory(mode, models_dir, ocr):
        err = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB") if mode == "vlm_2b" else None
        return FakeConverter(error=err, calls=calls, mode=mode)
    doc, used, events = app.docling_parse(_sample_pdf, "vlm_2b", converter_factory=factory)
    assert used == "standard" and [c[0] for c in calls] == ["vlm_2b", "standard"]
    assert "ran out of GPU memory" in events[0]


def test_vlm_missing_model_tries_one_download_then_standard(with_docling, _sample_pdf):
    calls, ensured = [], []

    def factory(mode, models_dir, ocr):
        err = FileNotFoundError("Model 'ibm-granite/granite-docling-v2-2b' not found in artifacts_path.") \
            if mode == "vlm_2b" else None
        return FakeConverter(error=err, calls=calls, mode=mode)
    ensure = lambda: ensured.append(1) or {"status": "failed", "error": "offline"}  # noqa: E731
    _doc, used, events = app.docling_parse(_sample_pdf, "vlm_2b", converter_factory=factory, ensure=ensure)
    assert used == "standard" and ensured == [1] and "isn't downloaded" in events[0]
    _doc, used, _ = app.docling_parse(_sample_pdf, "vlm_2b", converter_factory=factory, ensure=ensure)
    assert used == "standard" and ensured == [1]  # one download attempt per app run, not per manual


def test_corrupt_password_and_missing_pdfs_raise_clear_errors(with_docling, tmp_path, corrupt_pdf):
    import pymupdf

    factory = lambda mode, d, ocr: FakeConverter(mode=mode)  # noqa: E731
    with pytest.raises(app.IngestError, match="damaged"):
        app.docling_parse(corrupt_pdf, "standard", converter_factory=factory)
    with pytest.raises(app.IngestError, match="not found"):
        app.docling_parse(tmp_path / "nope.pdf", "standard", converter_factory=factory)
    locked = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    doc.save(locked, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()
    with pytest.raises(app.IngestError, match="password-protected"):
        app.docling_parse(locked, "standard", converter_factory=factory)


def test_image_only_pages_turn_ocr_on_in_auto(with_docling, _sample_pdf, tmp_path):
    seen = []
    factory = lambda mode, d, ocr: seen.append(ocr) or FakeConverter(mode=mode)  # noqa: E731
    app.docling_parse(_sample_pdf, "standard", ocr="auto", converter_factory=factory)  # page 2 is an image only
    text_only = tmp_path / "text.pdf"
    import pymupdf
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Torque the wheel bolts to 120 Nm in a star pattern, then check again.")
    d.save(text_only)
    d.close()
    app.docling_parse(text_only, "standard", ocr="auto", converter_factory=factory)
    app.docling_parse(text_only, "standard", ocr="on", converter_factory=factory)
    assert seen == [True, False, True]


def test_failed_conversion_status_is_an_ingest_error(with_docling, _sample_pdf):
    class Failing:
        def convert(self, path, raises_on_error=True):
            return SimpleNamespace(status=SimpleNamespace(value="failure"), document=None,
                                   errors=[SimpleNamespace(error_message="layout model crashed")])
    with pytest.raises(app.IngestError, match="layout model crashed"):
        app.docling_parse(_sample_pdf, "standard", converter_factory=lambda m, d, o: Failing())


# ---- 6. the indexing pipeline -------------------------------------------------------------------------------

def _folder(tmp_path, pdf):
    folder = tmp_path / "pdfs"
    folder.mkdir(exist_ok=True)
    shutil.copy(pdf, folder / "sample.pdf")
    return folder


def _docling_library(tmp_path, embedder, calls, mode="standard"):
    lib = app.Library(tmp_path / "home", embedder, parser_mode=mode)
    lib.docling_factory = lambda m, d, ocr: FakeConverter(calls=calls, mode=m)
    return lib


def test_index_with_docling_stores_typed_chunks_with_metadata(with_docling, tmp_path, embedder, _sample_pdf):
    calls = []
    lib = _docling_library(tmp_path, embedder, calls)
    try:
        r = lib.index_folder(_folder(tmp_path, _sample_pdf))
        assert r.added == ["sample.pdf"] and calls == [("standard", "sample.pdf")]
        rows = lib._db.execute("SELECT kind, page, meta_json FROM chunks ORDER BY page, chunk_idx").fetchall()
        kinds = [k for k, _p, _m in rows]
        assert {"text", "table", "figure", "diagram"} <= set(kinds)  # diagram: the legacy OCR labels are kept
        tab = json.loads(next(m for k, _p, m in rows if k == "table"))
        assert tab["parser"] == "docling_standard" and tab["bbox"] == [50.0, 100.0, 550.0, 300.0]
        assert tab["heading_path"] == ["Brakes", "Front brake caliper"] and tab["caption"] == "Tightening torques"
        src = json.loads(lib._db.execute("SELECT meta_json FROM sources WHERE key='sample.pdf'").fetchone()[0])
        assert src["parser"] == "docling_standard" and src["setting"] == "standard"
        log = lib.parse_log[0]
        assert log["parser"] == "docling_standard" and log["chunks"]["table"] == 1 and "seconds" in log
        st = lib.stats()
        assert st["parsers"] == {"docling_standard": 1} and st["chunk_kinds"]["table"] == 1
        hits = lib.search("guide bolt tightening torque", kinds=["table"])
        assert hits and hits[0].kind == "table" and hits[0].page == 2
        assert hits[0].meta["caption"] == "Tightening torques" and hits[0].citation == "(sample.pdf, p.2)"
        out = app.SearchManualsTool(lib).forward("guide bolt tightening torques", zone="all")
        assert "(sample.pdf, p.2) [table]" in out and "[§ Brakes > Front brake caliper]" in out
    finally:
        lib.close()


def test_reindex_reuses_the_parse_cache_and_mode_switch_does_not(with_docling, tmp_path, embedder, _sample_pdf):
    calls = []
    lib = _docling_library(tmp_path, embedder, calls)
    folder = _folder(tmp_path, _sample_pdf)
    try:
        lib.index_folder(folder)
        assert lib.index_folder(folder).updated == []  # unchanged file: skipped as before
        assert lib.index_folder(folder, force=True).updated == ["sample.pdf"]
        assert len(calls) == 1 and lib.parse_log[0]["cached"] is True  # Re-index all: from the cache
        lib.parser_mode = "vlm_2b"
        lib.index_folder(folder, force=True)
        assert calls[-1] == ("vlm_2b", "sample.pdf")  # another mode is another cache key
        assert lib.stats()["parsers"] == {"docling_vlm_2b": 1}
    finally:
        lib.close()


def test_docling_failure_falls_back_to_legacy_chunks(with_docling, tmp_path, embedder, _sample_pdf):
    lib = app.Library(tmp_path / "home", embedder, parser_mode="standard")
    lib.docling_factory = lambda m, d, ocr: FakeConverter(error=RuntimeError("tableformer exploded"), mode=m)
    try:
        r = lib.index_folder(_folder(tmp_path, _sample_pdf))
        assert r.added == ["sample.pdf"] and not r.skipped  # the manual is still in the library
        assert {k for (k,) in lib._db.execute("SELECT kind FROM chunks")} == {"text", "diagram"}
        assert "tableformer exploded" in lib.parse_log[0]["fallbacks"][0]
        assert lib.search("caliper guide bolts")[0].page == 1
    finally:
        lib.close()


def test_standard_without_models_uses_legacy_and_never_converts(with_docling, tmp_path, embedder, _sample_pdf):
    lib = app.Library(tmp_path / "home", embedder, parser_mode="standard")  # no factory, empty models folder
    try:
        assert lib.effective_parser() == "legacy"
        lib.index_folder(_folder(tmp_path, _sample_pdf))
        assert "aren't downloaded" in lib.parse_log[0]["fallbacks"][0]
        assert lib.stats()["parsers"] == {"legacy": 1}
    finally:
        lib.close()


# ---- 7. legacy regression -----------------------------------------------------------------------------------

def test_legacy_mode_is_unchanged(with_docling, tmp_path, embedder, _sample_pdf):
    calls = []
    lib = _docling_library(tmp_path, embedder, calls, mode="legacy")
    try:
        lib.index_folder(_folder(tmp_path, _sample_pdf))
        assert calls == []
        rows = lib._db.execute("SELECT kind, page, meta_json FROM chunks ORDER BY id").fetchall()
        assert {(k, p) for k, p, _m in rows} == {("text", 1), ("diagram", 2)} and all(m is None for *_x, m in rows)
        h = lib.search("relay 167")[0]
        assert (h.page, h.kind, h.meta) == (2, "diagram", {})
    finally:
        lib.close()


def test_store_without_meta_json_gets_the_column(tmp_path):
    import sqlite3

    db = tmp_path / "carlib.db"
    conn = app.open_store(db)
    conn.close()
    raw = sqlite3.connect(db)  # a store made before this change: no meta_json on chunks
    raw.executescript("CREATE TABLE c2 AS SELECT id, source_id, kind, page, segment_id, section_id, chunk_idx, text, "
                      "emb, ref FROM chunks; DROP TABLE chunks; ALTER TABLE c2 RENAME TO chunks;")
    raw.close()
    conn = app.open_store(db)
    assert "meta_json" in {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
    conn.close()


# ---- settings -----------------------------------------------------------------------------------------------

def test_parser_settings_validate_and_status_is_not_settable():
    s = app.apply_settings_patch(app.Settings(), {"parser_mode": "vlm_2b", "docling_ocr": "on"})
    assert (s.parser_mode, s.docling_ocr) == ("vlm_2b", "on")
    with pytest.raises(ValueError, match="parser_mode must be one of"):
        app.apply_settings_patch(app.Settings(), {"parser_mode": "smoldocling"})
    with pytest.raises(ValueError, match="unknown setting"):
        app.apply_settings_patch(app.Settings(), {"docling_model_status": "ready"})


def test_core_keeps_the_library_parser_in_step(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    try:
        core.update_settings(lambda s: app.replace(s, parser_mode="standard", docling_ocr="off"))
        assert (core.library.parser_mode, core.library.docling_ocr) == ("standard", "off")
        st = app.state_dict(core, with_status=False)["docling"]
        assert st["setting"] == "standard" and st["model_id"] == "granite_docling_v2_2b"
        assert st["active"] == "legacy"  # conftest: Docling isn't installed in tests
    finally:
        core.library.close()


# ---- 5. a real conversion, when Docling and its models are on this machine -----------------------------------

@pytest.mark.skipif(not Path(app.data_dir() / "models" / "docling").is_dir(), reason="Docling models not downloaded")
def test_real_docling_standard_parse(monkeypatch, _sample_pdf):
    pytest.importorskip("docling")
    monkeypatch.setattr(app, "docling_available", lambda: True)
    monkeypatch.delenv("SMOLAGENT_DOCLING_MODELS", raising=False)
    if not app.docling_standard_ready():
        pytest.skip("Docling Standard models not downloaded")
    doc, used, _ = app.docling_parse(_sample_pdf, "standard")
    chunks = app.docling_to_chunks(doc, str(_sample_pdf))
    assert used == "standard" and any("caliper guide bolts" in c["text"] for c in chunks)


def test_real_docling_document_shape():
    """docling_to_chunks against docling-core's own classes (runs wherever Docling is installed, e.g. CI)."""
    pytest.importorskip("docling_core")
    from docling_core.types.doc import (BoundingBox, CoordOrigin, DocItemLabel, DoclingDocument, ProvenanceItem,
                                        Size, TableCell, TableData)

    doc = DoclingDocument(name="t")
    doc.add_page(page_no=3, size=Size(width=600, height=800))

    def pv(l, t, r, b):
        return ProvenanceItem(page_no=3, bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.BOTTOMLEFT),
                              charspan=(0, 1))
    doc.add_title("Brakes", prov=pv(10, 790, 200, 770))
    doc.add_heading("Front caliper", level=1, prov=pv(10, 760, 200, 740))
    doc.add_text(label=DocItemLabel.TEXT, text="Loosen the guide bolts.", prov=pv(10, 730, 300, 710))
    rows = [["Item", "Torque"], ["Guide bolt", "28 Nm"]]
    cells = [TableCell(text=t, start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c,
                       end_col_offset_idx=c + 1, column_header=r == 0) for r, row in enumerate(rows) for c, t in enumerate(row)]
    cap = doc.add_text(label=DocItemLabel.CAPTION, text="Tightening torques")
    doc.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=cells), prov=pv(50, 700, 550, 500), caption=cap)
    doc.add_picture(prov=pv(50, 450, 550, 100))
    text, tab, fig = app.docling_to_chunks(doc, "x.pdf")
    assert (text["type"], text["page"], text["bbox"]) == ("text", 3, [10.0, 70.0, 300.0, 90.0])
    assert text["heading_path"] == ["Brakes", "Front caliper"]
    assert tab["type"] == "table" and tab["caption"] == "Tightening torques" and "| Guide bolt | 28 Nm" in tab["text"]
    assert tab["text"].count("Tightening torques") == 1
    assert fig["type"] == "figure" and fig["bbox"] == [50.0, 350.0, 550.0, 700.0]


def test_model_missing_errors_are_recognised():
    assert app._is_model_missing(FileNotFoundError("Model 'x' not found in artifacts_path."))
    assert app._is_model_missing(RuntimeError("The value of self.artifacts_path=... is not valid. When defined, it "
                                              "must point to a folder containing all models"))
    assert not app._is_model_missing(RuntimeError("tableformer exploded"))
    assert app._is_oom(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    assert app._is_oom(type("OutOfMemoryError", (RuntimeError,), {})("boom"))

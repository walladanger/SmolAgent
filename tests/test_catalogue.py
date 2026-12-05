"""Catalogue v2, part 1 (catalogue rules): what every page and figure is, where it is on the car, and a picture
picker that never shows a figure from another area of the car."""
import sqlite3
from pathlib import Path

import pytest

import app

FIXTURES = Path(__file__).parent / "fixtures"


# ---- Task 1: store schema v2 ----
def test_new_store_is_schema_2(tmp_path):
    conn = app.open_store(tmp_path / "c.db")
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(figures)")}
    assert {"section_id", "procedure_id", "system", "zone", "side", "view", "description", "svg_sha"} <= cols
    pcols = {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
    assert {"rep_gr", "system", "zone", "side", "kinds_json", "summary", "clean_json", "clean_text", "svg_sha",
            "cat_by", "cat_state"} <= pcols
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"systems", "parts", "part_mentions", "catalogue_flags"} <= names
    assert conn.execute("SELECT name, default_zone FROM systems WHERE rep_gr=19").fetchone() == (
        "Cooling system", "engine_bay")
    assert conn.execute("SELECT default_zone FROM systems WHERE rep_gr=55").fetchone() == (None,)
    conn.close()


def test_v1_store_migrates_and_keeps_rows(tmp_path):
    path = tmp_path / "v1.db"
    raw = sqlite3.connect(path)
    raw.executescript((FIXTURES / "store_v1.sql").read_text())
    raw.execute("INSERT INTO meta VALUES('schema_version','1')")
    raw.execute("INSERT INTO sources(id, kind, key) VALUES(1,'manual','a.pdf')")
    raw.executemany("INSERT INTO pages(source_id, page, text, diagram_text, has_images) VALUES(1,?,?,'',0)",
                    [(i, f"page {i}") for i in (1, 2, 3)])
    raw.commit()
    raw.close()
    conn = app.open_store(path)
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 3
    assert "zone" in {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
    conn.close()
    conn = app.open_store(path)  # reopening a migrated store is a no-op
    assert conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0] == len(app.SYSTEM_SEED)
    conn.close()


# ---- Task 2: repair group, system, zone ----
def test_repair_group_variants():
    assert app.repair_group("Passat CC 2009 ➤\nCooling system - Edition 05.2013\n19 – Cooling system\nRep. gr. 19") == 19
    assert app.repair_group("Rep. Gr.55 Bonnet, lids") == 55
    assert app.repair_group("RG 47 Brakes") == 47
    assert app.repair_group("Index") is None
    assert app.repair_group("Remove heat shield ⇒ Rep. gr. 26.") is None  # a cross-reference, not this page's group


def test_zone_from_titles_beats_group_default():
    assert app.zone_for(["Rear lid", "Removing and installing rear lid lock"], None) == ("rear", None)
    assert app.zone_for(["Bonnet", "Bonnet lock"], None) == ("front", None)
    assert app.zone_for(["Lock carrier", "Service position"], "front") == ("front", None)
    assert app.zone_for(["Radiator"], "engine_bay") == ("engine_bay", None)
    assert app.zone_for(["Front left wheel housing liner"], None) == ("wheel", "left")
    assert app.zone_for(["Something"], None) == (None, None)
    assert app.zone_for(["Something"], "cabin") == ("cabin", None)


# ---- Task 3: noise lines and clean text ----
def test_running_header_and_page_number_are_noise():
    pages = {i: [[43, 20, 300, 30, "Passat CC 2009 ➤"], [500, 800, 540, 810, f"Page {i}"],
                 [43, 100, 300, 110, f"– Remove bolt -{i}-."]] for i in range(1, 11)}
    noise = app.noise_keys(pages)
    got = app.clean_lines(pages[3], noise)
    assert [ln[4] for ln in got] == ["– Remove bolt -3-."] and got[0][5] == "step"


def test_line_on_few_pages_is_kept():
    pages = {i: [[43, 100, 300, 110, "Body"]] for i in range(1, 11)}
    pages[1].append([43, 20, 300, 30, "Once only"])
    assert "Once only" in app.clean_text(app.clean_lines(pages[1], app.noise_keys(pages)))


def test_line_kinds():
    lines = [[43, 100, 300, 110, "Radiator, removing"], [43, 120, 300, 130, "1 - Radiator"],
             [55, 140, 300, 150, "❑ 5 Nm"], [43, 160, 300, 170, "Caution"], [43, 180, 300, 190, "Plain text."]]
    got = app.clean_lines(lines, set(), title="Radiator, removing")
    assert [ln[5] for ln in got] == ["heading", "legend", "note", "warning", "body"]


def test_short_manual_has_no_noise():
    pages = {1: [[43, 20, 300, 30, "Title"]], 2: [[43, 20, 300, 30, "Title"]]}
    assert app.noise_keys(pages) == set()  # fewer than 3 pages with the line: nothing can be called running

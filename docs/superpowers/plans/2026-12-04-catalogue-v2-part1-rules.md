# Catalogue v2, part 1 (catalogue rules) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every page and figure in the store knows its repair group, system and place on the car; legends and
steps are tied to the right figure; pages are kept as vector SVG with a clean-text version; the step-card picture
picker uses all of that and never shows a figure from another area of the car.

**Architecture:** Pure functions in `app.py` (rules: repair group, system, zone, noise lines, legend/step to
figure) feed the existing import (`page_extras` → `_write_extras`); a schema-v2 migration adds the columns and
tables; `Library.recatalogue()` re-runs the rules from stored data so existing stores upgrade without re-OCR;
`pick_figure()` replaces the word-overlap fallback behind `/api/figure-for`; a `catalogue` tool lets the model flip
through the manual.

**Tech Stack:** Python 3.12, SQLite (FTS5, sqlite-vec), PyMuPDF (`Page.get_svg_image`), vtracer 1.0 (`Config.bw()
.convert_bytes`), the v0.3-style tool classes wrapped into `AgentTool` by `store_tools()`, vanilla JS in
`ui/app.js`, pytest. Base: branch `V4.16-Stage4-e7e4c` (own agent loop, `answer_check`, Stage 4 answers).

**Spec:** `docs/superpowers/specs/2026-12-04-catalogue-v2-evidence-design.md` (sections 6.1–6.3, 6.7, 6.8;
delivery 6.11 item 1).

## Global Constraints

- Single file `app.py`; UI stays vanilla in `ui/`; no build step. Python 3.12. Windows first; Linux CI green.
- New dependencies within B2: at most +40 MB installed and +0.5 s import. vtracer measured: 3.2 MB.
- No PDF is opened at question time (existing test patches `pymupdf.open` to raise; keep it green).
- Store schema goes from 1 to 2; a v1 store opens, migrates in place, keeps every row.
- Rules beat the model for system and zone (spec 7.3); a repair group not in the `systems` table is flagged,
  never guessed.
- Header/footer rule: the same text (digits ignored) at the same position (±6 pt vertically) on ≥ 30 % of a
  manual's pages.
- Zones: `front`, `engine_bay`, `cabin`, `rear`, `underbody`, `roof`, `wheel`; sides: `left`, `right`, `centre`,
  NULL.
- The picker never returns a figure whose zone differs from the step's zone when both are known; no match → no
  figure.
- Commits end with the two trailer lines from the session reminder. Push to a numbered branch
  `V4.<n>-catalogue-rules-<short id>` (owner's naming) only after the suite is green.

## Review Focus

1. **A page with no "Rep. gr." header** (cover, index, wiring legend pages): system NULL, no flag storm (one flag
   per manual listing the pages), picker falls back to section/procedure only. Test in Task 2.
2. **Rep. Gr. 55 pages** (bonnet *and* rear lid): zone must come from titles, never the group default. Test in
   Task 2.
3. **A page whose legend sits beside the figure** (the current fixture) as well as below it: both assign to the
   right figure. Test in Task 4.
4. **A store made by schema v1 with manuals whose PDFs have since moved**: migration and `recatalogue` still
   succeed; SVG is skipped with a count, not an error. Test in Task 7.
5. **Cross-referenced pages** (radiator procedure ⇒ lock carrier service position, body front): allowed by the
   picker; the rear-lid page with legend "Lock" never is. Test in Task 8 and Task 11.

---

### Task 1: Store schema v2 and migration

**Files:**
- Modify: `app.py` (`STORE_SCHEMA_VERSION`, `_STORE_SCHEMA`, `open_store`)
- Test: `tests/test_catalogue.py` (new)

**Interfaces:**
- Produces: `STORE_SCHEMA_VERSION = 2`; `SYSTEM_SEED: dict[int, tuple[str, str]]` (rep_gr → (system name, default
  zone)); `_add_columns(conn, table: str, cols: dict[str, str]) -> None` (adds missing columns only); new columns
  on `pages` (`rep_gr INTEGER, system TEXT, zone TEXT, side TEXT, kinds_json TEXT, summary TEXT, clean_json TEXT,
  clean_text TEXT, svg_sha TEXT, cat_by TEXT, cat_state TEXT`) and `figures` (`section_id INTEGER, procedure_id
  INTEGER, system TEXT, zone TEXT, side TEXT, view TEXT, description TEXT, svg_sha TEXT, cat_by TEXT, cat_state
  TEXT`); tables `systems`, `parts`, `part_mentions`, `catalogue_flags` exactly as spec 6.2; `meta.catalogue_version`.

- [ ] **Step 1: Write the failing tests**

```python
def test_new_store_is_schema_2(tmp_path):
    conn = app.open_store(tmp_path / "c.db")
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(figures)")}
    assert {"section_id", "procedure_id", "system", "zone", "side", "view", "description", "svg_sha"} <= cols
    assert conn.execute("SELECT name, default_zone FROM systems WHERE rep_gr=19").fetchone() == ("Cooling system", "engine_bay")

def test_v1_store_migrates_and_keeps_rows(tmp_path):
    path = tmp_path / "v1.db"
    raw = sqlite3.connect(path)
    raw.executescript((FIXTURES / "store_v1.sql").read_text())  # today's schema-1 DDL, FTS triggers included
    raw.execute("INSERT INTO meta VALUES('schema_version','1')")
    raw.execute("INSERT INTO sources(id, kind, key) VALUES(1,'manual','a.pdf')")
    raw.executemany("INSERT INTO pages(source_id, page, text, diagram_text, has_images) VALUES(1,?,?,'',0)",
                    [(i, f"page {i}") for i in (1, 2, 3)])
    raw.commit(); raw.close()
    conn = app.open_store(path)
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 3  # rows kept
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/test_catalogue.py -v` → FAIL (`'1' != '2'`).
- [ ] **Step 3: Implement.** Add the columns with `_add_columns` (ALTER TABLE ADD COLUMN for missing names) after
  `executescript`; create the four tables in `_STORE_SCHEMA`; seed `systems` with `INSERT OR IGNORE` from
  `SYSTEM_SEED` (VW numbering: 00 Technical data/None, 01 Self-diagnosis/None, 10 Engine removal/engine_bay,
  13 Crankshaft group/engine_bay, 15 Cylinder head/engine_bay, 17 Lubrication/engine_bay, 19 Cooling system/
  engine_bay, 20 Fuel supply/underbody, 21 Turbocharging/engine_bay, 24 Fuel injection/engine_bay, 26 Exhaust/
  underbody, 27 Starter and generator/engine_bay, 28 Ignition/engine_bay, 30 Clutch/engine_bay, 34 Gearbox/
  engine_bay, 39 Final drive/underbody, 40 Front suspension/wheel, 42 Rear suspension/wheel, 44 Wheels and tyres/
  wheel, 45 ABS/wheel, 46 Brakes mechanical/wheel, 47 Brakes hydraulic/wheel, 48 Steering/engine_bay, 50 Body
  front/front, 51 Body centre/cabin, 53 Body rear/rear, 55 Bonnet and lids/None, 57 Front doors/cabin, 58 Rear
  doors/cabin, 60 Sunroof/roof, 63 Bumpers/None, 64 Glass/None, 66 Exterior equipment/None, 68 Interior
  equipment/cabin, 69 Occupant protection/cabin, 70 Interior trim/cabin, 72 Seats/cabin, 80 Heating/cabin,
  87 Air conditioning/engine_bay, 90 Instruments/cabin, 92 Wipers and washers/front, 94 Lights/None, 97 Wiring/
  None); `None` default zone means titles decide. Set `schema_version` to `"2"` with UPDATE when a v1 store
  opens. Save the v1 DDL used by the test in `tests/fixtures/store_v1.sql` (copy of today's `_STORE_SCHEMA`).
- [ ] **Step 4: Run** `pytest tests/test_catalogue.py tests/test_store.py -v` → PASS.
- [ ] **Step 5: Commit** `feat(store): schema v2 with catalogue columns and tables`.

### Task 2: Repair group, system and zone rules

**Files:** Modify `app.py` (new section `# ---- catalogue rules (catalogue v2) ----` after `step_refs`); Test
`tests/test_catalogue.py`.

**Interfaces:**
- Produces: `repair_group(text: str) -> int | None` (first "Rep. gr. NN" / "Rep. Gr. NN" / "RG NN" in the page's
  top 15 % lines or full text); `ZONE_WORDS: list[tuple[str, str]]` (regex, zone);
  `SIDE_WORDS: list[tuple[str, str]]`; `zone_for(titles: list[str], default_zone: str | None) -> tuple[str | None,
  str | None]` (zone, side).

- [ ] **Step 1: Failing tests**

```python
def test_repair_group_variants():
    assert app.repair_group("Passat CC 2009 ➤\nCooling system - Edition 05.2013\n19 – Cooling system\nRep. gr. 19") == 19
    assert app.repair_group("Rep. Gr.55 Bonnet, lids") == 55
    assert app.repair_group("Index") is None

def test_zone_from_titles_beats_group_default():
    assert app.zone_for(["Rear lid", "Removing and installing rear lid lock"], None) == ("rear", None)
    assert app.zone_for(["Bonnet", "Bonnet lock"], None) == ("front", None)
    assert app.zone_for(["Lock carrier", "Service position"], "front") == ("front", None)
    assert app.zone_for(["Radiator"], "engine_bay") == ("engine_bay", None)
    assert app.zone_for(["Front left wheel housing liner"], None) == ("wheel", "left")
    assert app.zone_for(["Something"], None) == (None, None)
```

- [ ] **Step 2:** run → FAIL (`AttributeError: repair_group`).
- [ ] **Step 3: Implement.** Keyword table (case-insensitive, first match over titles from most specific to
  least): rear lid|tailgate|boot|luggage compartment|rear bumper|tail light → rear; bonnet|lock carrier|grille|
  front bumper|headlight|front end → front; wheel housing|wheel bearing|brake caliper|brake disc|brake pad|hub|
  strut|shock absorber → wheel; dash|seat|door trim|headliner|console|instrument → cabin; sunroof|roof → roof;
  underbody|exhaust|fuel tank|heat shield → underbody; radiator|engine|coolant|turbo|intake|timing → engine_bay.
  Side: "left"/"LH" → left, "right"/"RH" → right. Titles that match nothing → `default_zone`.
- [ ] **Step 4:** run → PASS.  **Step 5: Commit** `feat(catalogue): repair group and zone rules`.

### Task 3: Noise lines and clean text

**Files:** Modify `app.py` (catalogue rules section); Test `tests/test_catalogue.py`.

**Interfaces:**
- Consumes: per-page lines `[x0, y0, x1, y1, text]` (from `_page_lines`, stored as `pages.lines_json`).
- Produces: `noise_keys(pages_lines: dict[int, list[list]], min_share: float = 0.30) -> set[tuple[int, str]]`
  (key = (round(y0 / 6), text with digits removed and whitespace collapsed)); `clean_lines(lines: list[list],
  noise: set) -> list[list]` returning `[x0, y0, x1, y1, text, kind]` with kind in `heading|step|legend|note|
  table|warning|body` (step = `_STEP_MARK`, legend = `_ITEM_RE`, note = checkbox glyph start, warning =
  "Caution"/"Note"/"WARNING" start, heading = `_page_title` text); `clean_text(lines) -> str`.

- [ ] **Step 1: Failing tests**

```python
def test_running_header_and_page_number_are_noise():
    pages = {i: [[43, 20, 300, 30, "Passat CC 2009 ➤"], [500, 800, 540, 810, f"Page {i}"],
                 [43, 100, 300, 110, f"– Remove bolt -{i}-."]] for i in range(1, 11)}
    noise = app.noise_keys(pages)
    got = app.clean_lines(pages[3], noise)
    assert [l[4] for l in got] == ["– Remove bolt -3-."] and got[0][5] == "step"

def test_line_on_few_pages_is_kept():
    pages = {i: [[43, 100, 300, 110, "Body"]] for i in range(1, 11)}
    pages[1].append([43, 20, 300, 30, "Once only"])
    assert "Once only" in app.clean_text(app.clean_lines(pages[1], app.noise_keys(pages)))
```

- [ ] **Step 2:** FAIL.  **Step 3:** implement.  **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(catalogue): header/footer noise and clean text`.

### Task 4: Legend and step positions, assigned to the right figure

**Files:** Modify `app.py` (`LegendItem` gains `y: float | None = None`; `parse_legend` records each item's
centre y; new `figure_for_y`, `step_lines_y`); Test `tests/test_catalogue.py` (reuse `legend_pdf` fixture from
`tests/test_pages.py` and add `two_figure_pdf`).

**Interfaces:**
- Produces: `figure_for_y(figures: list[Figure], y: float) -> int | None` (index): the figure whose vertical span
  contains `y`; else the nearest figure ending above `y`; else the nearest by distance; None when no figures.
  `step_lines_y(steps: list[str], lines: list[list]) -> list[float | None]` (y of the line where each step
  starts, matched on its first 24 characters).

- [ ] **Step 1: Failing tests**

```python
def test_legend_beside_figure(legend_pdf):
    with fitz.open(legend_pdf) as doc:
        figs = app.figure_boxes(doc[0]); items = app.parse_legend(doc[0], figs)
    assert all(app.figure_for_y(figs, it.y) == 0 for it in items)

def test_two_figures_each_get_their_legend(two_figure_pdf):
    # figure A at y 60–300 with legend "1 - Radiator" below it at y 320; figure B at 420–660, legend "1 - Fan" at 680
    with fitz.open(two_figure_pdf) as doc:
        figs = app.figure_boxes(doc[0]); items = app.parse_legend(doc[0], figs)
    assert [(it.name, app.figure_for_y(figs, it.y)) for it in items] == [("Radiator", 0), ("Fan", 1)]
```

- [ ] **Step 2:** FAIL.  **Step 3:** implement; `parse_legend` must also accept items below a figure (x not left
  of `fig_left`) when the line sits below that figure's bottom edge — keep the existing beside-the-figure rule.
  Restarted numbering ("1 - Fan" after "1 - Radiator") starts a new list instead of clearing the first: keep
  items from both lists.
- [ ] **Step 4:** run `pytest tests/test_catalogue.py tests/test_pages.py tests/test_store_import.py -v` → PASS.
- [ ] **Step 5: Commit** `feat(catalogue): legends and steps tied to their own figure`.

### Task 5: SVG pages and traced figures at import

**Files:** Modify `app.py` (`page_extras`), `requirements.txt` (`vtracer==1.0.0`), `packaging/smolagent.spec`
(collect `vtracer` binaries if PyInstaller misses the abi3 module); Test `tests/test_catalogue.py`.

**Interfaces:**
- Produces in the `page_extras` dict: `"svg": str | None` (media sha of `pdf_page.get_svg_image(text_as_path=
  False)` encoded UTF-8, kind `page_svg`, ext `svg`; None when over `PAGE_SVG_MAX_BYTES = 6_000_000`) and
  `"traces": list[str | None]` (per figure, `vtracer.Config.bw().convert_bytes(crop_png)` as kind `figure_svg`;
  None on any exception or when vtracer isn't importable). `trace_figure(png: bytes) -> str | None`.
  `_MIME["svg"] = "image/svg+xml"`.

- [ ] **Step 1: Failing test**

```python
def test_page_svg_and_trace_stored(legend_pdf, tmp_path):
    media = app.MediaStore(tmp_path / "m"); rows = []
    with fitz.open(legend_pdf) as doc:
        ex = app.page_extras(doc[0], app.Page("o.pdf", 1, doc[0].get_text(), "", True), media, rows, None)
    assert ex["svg"] and media.path(ex["svg"]).read_text("utf-8").lstrip().startswith("<svg")
    assert "Cover Plate" in media.path(ex["svg"]).read_text("utf-8")  # text stays text
    assert len(ex["traces"]) == 1 and ex["traces"][0]
    assert {r[3] for r in rows} >= {"page_svg", "figure_svg"}
```

- [ ] **Step 2:** FAIL.  **Step 3:** implement (use the existing `MediaStore` path helper name if it differs from
  `path`).  **Step 4:** PASS, then `python -c "import time,importlib;t=time.time();import vtracer;print(time.time()-t)"`
  → under 0.5 s.  **Step 5: Commit** `feat(catalogue): vector SVG pages and traced figures at import`.

### Task 6: Parts and mentions

**Files:** Modify `app.py`; Test `tests/test_catalogue.py`.

**Interfaces:**
- Produces: `normalise_part(name: str) -> str` (lower case, part codes `-G341-` removed, plural `s` stripped from
  the last word, whitespace collapsed); `COMMON_PART_WORDS = {"bolt","nut","lock","seal","cover","clip","bracket",
  "screw","washer","gasket","o-ring","retainer"}`.

- [ ] **Step 1: Failing test**

```python
def test_normalise_part():
    assert app.normalise_part("Radiator -1-") == "radiator"
    assert app.normalise_part("Guide Pins") == "guide pin"
    assert app.normalise_part("Left Front Body Acceleration Sensor -G341-") == "left front body acceleration sensor"
```

- [ ] **Steps 2–5:** FAIL → implement → PASS → commit `feat(catalogue): part name normalisation`.

### Task 7: Writing the catalogue at import, and `recatalogue` for existing stores

**Files:** Modify `app.py` (`_write_extras`, `Library`), Test `tests/test_catalogue.py`.

**Interfaces:**
- Consumes: Tasks 1–6.
- Produces: in `_write_extras`, per page: `rep_gr`, `system` (from `systems`), `zone`/`side` (from `zone_for`
  over [section titles up the tree…, page title]), `clean_json`, `clean_text`, `svg_sha`, `cat_by='rules'`,
  `cat_state='ok'`; per figure: `section_id`, `procedure_id`, `system`, `zone`, `side`, `svg_sha`; legend
  `figure_id` via `figure_for_y`; step `figure_id` via `step_lines_y` + `figure_for_y`; `parts` upserted by
  normalised name (system/zone of the first mention) and `part_mentions` for every legend item, step mention
  (legend name found in step text) and spec; a `catalogue_flags` row `('source', sid, 'no repair group on pages
  …')` when ≥ 1 page has none, and one per unknown repair group. `CATALOGUE_VERSION = 1` written to `meta`.
  `Library.recatalogue(rel: str | None = None, on_progress=None) -> dict` re-runs the same writes from stored
  `pages.text`, `lines_json`, `meta_json`, sections and steps (SVG and traces only when the PDF still exists;
  returns `{"manuals": n, "pages": n, "svg_skipped": n}`); `Library.catalogue_outdated() -> bool`.
  Core starts `recatalogue()` in the import worker at start-up when `catalogue_outdated()`.

- [ ] **Step 1: Failing tests** — import a three-page synthetic manual built by fixture `radiator_manual_pdf`:
  p.1 "Rep. gr. 19 / Radiator, removing and installing" with a figure, legend "1 - Radiator", "2 - Bolt ❑ 5 Nm"
  and step "– Move lock carrier to service position ⇒ page 3."; p.2 "Rep. gr. 55 / Rear lid lock" with a figure
  and legend "1 - Lock", "2 - Bolt ❑ 20 Nm"; p.3 "Rep. gr. 50 / Lock carrier, service position" with a figure and
  legend "1 - Lock carrier". Assert pages' `(rep_gr, system, zone)` = `(19, "Cooling system", "engine_bay")`,
  `(55, "Bonnet and lids", "rear")`, `(50, "Body front", "front")`; figures carry the same zones; legend items
  point at their page's figure; `parts` has "radiator" with zone engine_bay and "lock" with zone rear; the
  running header is absent from `clean_text`. Second test: open a store, delete the catalogue columns' values,
  move the PDF away, run `recatalogue()` → zones back, `svg_skipped == 1`.
- [ ] **Step 2:** FAIL.  **Step 3:** implement.  **Step 4:** full suite `pytest -q` → all pass.
- [ ] **Step 5: Commit** `feat(catalogue): catalogue written at import; recatalogue for existing stores`.

### Task 8: The picture picker

**Files:** Modify `app.py` (new `pick_figure`, `area_for`; `_name_score` symmetric; `/api/figure-for` calls
`pick_figure`), `ui/app.js` (`aiFigure`: pass `step` text and show "No manual figure for this step" when nothing
comes back); Test `tests/test_catalogue.py`.

**Interfaces:**
- Produces: `area_for(library, text: str) -> dict | None` (`{"system", "zone", "side", "part"}` from the longest
  `parts` name contained in `normalise_part(text)`; None when none); `pick_figure(library, file: str, page: int |
  None, part: str, step_text: str = "") -> dict | None` returning the existing shape `{file, page, figure, item,
  legend}` plus `"why"` in `step|procedure|cross_ref|section|area`. Order: figures linked to the step → figures
  of the step's procedure → figures on pages named by the procedure's `refs_json` (`cross_ref`) → same section →
  same system **and** zone. Candidates whose zone differs from the step's zone (the step page's zone, else
  `area_for(part + step_text)`) are dropped. Within a tier, best symmetric name score wins:
  `|a∩b| / max(|a|,|b|)` over tokens, with tokens in `COMMON_PART_WORDS` worth 0.25; minimum 0.5.

- [ ] **Step 1: Failing tests** (on `radiator_manual_pdf`)

```python
def test_radiator_steps_never_get_the_rear_lid(lib_with_radiator):
    for part in ["Lock carrier", "Move lock carrier to service position", "Bolt", "Radiator", "Remove the lock"]:
        got = app.pick_figure(lib_with_radiator, "radiator.pdf", 1, part, "– Move lock carrier to service position ⇒ page 3.")
        assert got is None or got["page"] != 2

def test_cross_reference_page_allowed(lib_with_radiator):
    got = app.pick_figure(lib_with_radiator, "radiator.pdf", 1, "Lock carrier", "– Move lock carrier to service position ⇒ page 3.")
    assert got["page"] == 3 and got["why"] == "cross_ref"

def test_common_word_alone_does_not_match():
    assert app._name_score("Remove the lock carrier", "Lock") < 0.5
```

- [ ] **Steps 2–4:** FAIL → implement → PASS (`pytest tests/test_catalogue.py tests/test_markup.py tests/test_server.py -v`).
- [ ] **Step 5: Commit** `fix(figures): catalogue-based picker; never another area of the car`.

### Task 9: Search knows the catalogue; the `catalogue` tool

**Files:** Modify `app.py` (`Hit` gains `system: str = ""`, `zone: str = ""`; `Library.search(..., systems=None,
zones=None)`; `Library.catalogue(file=None, section=None, page=None) -> dict`; `CatalogueTool` in the same class style as
`OpenEvidenceTool` (`name`, `description`, `inputs`, `forward`), registered in `store_tools()` with `wrap(...)` when
`hasattr(library, "catalogue")`; `SearchManualsTool` output shows `[system · zone]`); Test
`tests/test_catalogue.py`.

**Interfaces:**
- `Library.catalogue()`: no args → `{"manuals": [{"file", "sections": [{"id", "title", "pages": [a, b], "system"}]}]}`;
  `file` + `section` → that section's pages `[{"page", "title", "system", "zone", "figures": n, "kinds": [...]}]`;
  `file` + `page` → `{"page", "title", "system", "zone", "figures": [{"idx", "parts": [names], "zone"}], "steps":
  [text], "specs": [{"item", "value"}]}`. `CatalogueTool.name = "catalogue"`; description: "Browse the manuals
  like a book: no arguments for the table of contents; file and section for its pages; file and page for what is
  on that page (figures, parts, steps, specs) and where on the car it is." Output capped at
  `READ_PAGE_MAX_CHARS`.
- Search: when `area_for(query)` finds an area and no `zones` filter is given, hits from other zones sink below
  same-zone hits (stable within each group) and carry their zone so the model sees it.

- [ ] **Step 1: Failing tests:** `search("radiator lock carrier")` on the radiator store returns no page-2 hit
  above a page-1 or page-3 hit; `search(..., zones=["rear"])` returns only page 2; `catalogue()` lists the three
  sections; `catalogue(file="radiator.pdf", page=2)` shows zone "rear" and part "Lock"; the tool's text output for
  page 1 contains "Cooling system" and "engine_bay".
- [ ] **Steps 2–5:** FAIL → implement → PASS (`pytest -q tests/test_catalogue.py tests/test_store_tools.py
  tests/test_agent.py`) → commit `feat(catalogue): search by area and the catalogue tool`.

### Task 10: The viewer shows the vector page

**Files:** Modify `app.py` (`/api/page/...` meta adds `"svg": "/api/media/<sha>"` when `pages.svg_sha` is set;
`/api/media/<sha>` serves `image/svg+xml`), `ui/app.js` (page image source prefers `svg`, falls back to the JPEG;
figure trace overlay switches in when the zoom passes the figure's native scale, with a "vector trace" label and
click to show the original); Test `tests/test_server.py` (new test) and a manual check.

- [ ] **Step 1: Failing test:** `GET /api/page/<file>/1` on an imported store returns `svg`; `GET` that URL returns
  status 200, `Content-Type: image/svg+xml`, body starting with `<svg`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Manual check:** run the app from source on the synthetic manual (`python app.py --no-window`),
  open a step's page, zoom to 6×: text stays sharp; figure switches to the labelled trace; one click shows the
  original.
- [ ] **Step 6: Commit** `feat(viewer): vector pages and traced figures`.

### Task 11: Radiator regression, docs, push

**Files:** `tests/test_catalogue.py` (end-to-end through the server's `/api/figure-for` for every step of a
scripted radiator answer), `docs/roadmap/ROADMAP-v0.4.md` (status board line "Catalogue v2 part 1 (built …)",
progress-log row), `docs/HANDOFF.md` (catalogue section: tables, rules, picker order).

- [ ] **Step 1:** end-to-end test: scripted structured answer with steps "Move lock carrier to service position"
  (page 1), "Remove bolts" (page 1), "Remove radiator" (page 1) → `/api/figure-for` for each returns page 1 or 3,
  never 2.
- [ ] **Step 2:** `pytest -q` → all pass; record the count.
- [ ] **Step 3:** docs updates; commit `docs(roadmap): catalogue v2 part 1`.
- [ ] **Step 4:** push branch `V4.<n>-catalogue-rules-<short id>` (owner picks `<n>` from his sequence; ask if
  unknown) with `git push -u origin <branch>`.

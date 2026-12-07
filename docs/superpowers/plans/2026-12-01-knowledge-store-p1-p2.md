# Knowledge store P1–P2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move SmolAgent's library onto one SQLite knowledge store (`carlib.db` + media folder) that holds the
manuals (P1) and the CarApp/Revline diagnostic data (P2), so no PDF is opened at question time and search stays
fast as the library grows.

**Architecture:** A new STORE section in `app.py` owns the schema, the media store and the importers;
`Library` keeps its public methods but reads and writes the store. Search is FTS5 + sqlite-vec + an exact
`codes` table fused with RRF. Page, figure and legend services read precomputed rows and media files. The
diagnostic pack is a linked source (folder / address / GitHub release) re-imported only when its version changes.

**Tech Stack:** Python 3.12, sqlite3 (FTS5), sqlite-vec 0.1.9, PyMuPDF, fastembed bge-small-en-v1.5, keyring,
vanilla JS UI.

**Spec:** `docs/superpowers/specs/2026-12-01-knowledge-store-design.md` (roadmap: `docs/roadmap/ROADMAP-v0.4.md`
Stage 7, moved up to run after Stage 1).

## Global Constraints

- Single-file Python stays `app.py`; UI stays vanilla in `ui/`; no build step. Windows first, Linux CI passes.
- Add `sqlite-vec` (0.1.9, `win_amd64` wheel; PyInstaller bundles its DLL). Remove `rank-bm25`. New deps within
  B2 (≤ +40 MB, ≤ +0.5 s import).
- Store file `<library>/carlib.db` (WAL); media at `<root>/<sha256[:2]>/<sha256>.<ext>`; default library folder
  `data_dir()/library`; never written on a network drive.
- Chunking unchanged: 1,000 chars, 150 overlap, kinds `text`/`diagram`; embedder `BAAI/bge-small-en-v1.5`, 384-d.
- `RRF_K = 60`, `CANDIDATES = 30`, over-fetch 100 when filters are set.
- Specs are stored verbatim as printed; `checked = 1` only when the value string occurs in the page text
  (whitespace normalised). Units: Nm, lb·ft, mm, bar, kPa, °C, L, ml, V, Ω, A.
- Citations: manual `(File.pdf, p.N)` with N = PDF page. Evidence ids: `pg:<source>:<page>`, `fig:<id>`,
  `tbl:<id>`, `spec:<id>`, `step:<id>`, `seg:<id>@<cue_ms>`, `dtc:<make>:<code>`, `diag:<table>:<id>`.
- API keys and the GitHub token never reach a log, export or chat file.
- Every commit ends with the session's two trailer lines.

## Review Focus

1. **Odd search text** (`"-G341-"`, `M14 x 1.5`, a lone `*`, unbalanced quotes, `P0300?`): no SQLite error, sensible
   hits → test in Task 3.
2. **sqlite-vec fails to load in the exe**: numpy batched fallback returns the same top hits → test in Task 3.
3. **Re-import while a chat reads pages**: readers see the old rows until the new source commits → test in Task 2.
4. **Library folder on a network drive or a OneDrive-synced path**: refused with a clear message, nothing
   written → test in Task 8.
5. **Pack source unreachable, truncated or sha256 mismatch**: previous data stays, error shown, no partial import
   → test in Task 11.

---

## P1: store core and manuals

### Task 1: Store schema, media store, vector extension

**Files:** Modify `app.py` (new `# ===== STORE =====` section after INDEX); Test `tests/test_store.py`.

**Interfaces:**
- Produces: `STORE_SCHEMA_VERSION = 1`; `open_store(path: Path) -> sqlite3.Connection` (WAL, foreign keys on,
  creates every table in spec 6.2 incl. `chunks_fts`, `diag_fts`, `chunks_vec` when the extension loads, `meta`
  rows `schema_version`, `embed_model`, `embed_dim`); `vec_loaded(conn) -> bool`;
  `class MediaStore(local: Path, bulk: Path)` with `put(data: bytes, ext: str, kind: str, conn, root="local") ->
  str`, `put_file(path: Path, ext: str, kind: str, conn, root="bulk") -> str`, `path(sha: str, conn) -> Path`;
  `is_network_path(p: Path) -> bool`.

- [ ] **Step 1: Write failing tests**
  - `test_open_store_creates_schema`: tables `sources, pages, sections, figures, legend_items, specs, tables_,
    procedures, steps, chunks, codes, segments, sentences, scene_cuts, links, owners, consents, fitments, media,
    cars, car_events, pack_rows, dtc, dtc_detail` exist; `meta.schema_version == "1"`; reopening is a no-op.
  - `test_media_put_is_content_addressed`: same bytes twice → same sha, one file at `<root>/<sha[:2]>/<sha>.jpg`,
    one `media` row.
  - `test_video_source_needs_owner_and_consent`: inserting `sources(kind='video')` without `consent_id` raises
    `sqlite3.IntegrityError` (trigger).
- [ ] **Step 2:** `pytest tests/test_store.py -v` → FAIL (`open_store` not defined).
- [ ] **Step 3:** Implement. `sqlite_vec.load(conn)` inside try; on failure `vec_loaded` is False and
  `chunks_vec` is not created. FTS5 `chunks_fts(text, content='chunks', content_rowid='id', tokenize=
  "unicode61 remove_diacritics 2")` with insert/delete triggers on `chunks`.
- [ ] **Step 4:** tests PASS. **Step 5:** commit `feat(store): schema v1, media store, sqlite-vec`.

### Task 2: Library writes manuals into the store

**Files:** Modify `app.py` (`Library.__init__`, `index_folder`, `_write_file`, `page_text`, `page_counts`,
`diagram_pages`, `pdf_path`, `manuals`, `stats`, `close`); Tests `tests/test_index.py` (unchanged, must pass),
`tests/test_store.py`.

**Interfaces:**
- Consumes: Task 1.
- Produces: `Library(home: Path, embedder: Embedder, folder: Path | None = None)` (store at
  `(folder or home / "library") / "carlib.db"`); `index_folder(folder, progress=None, fitment: dict | None =
  None)`; `@dataclass Fitment(make=None, model=None, model_code=None, year_from=None, year_to=None, engine=None,
  gearbox=None, market=None)`; `Library.source_id(file: str) -> int`.

- [ ] **Step 1: Failing tests**
  - all of `tests/test_index.py` against the new store (no edits to that file).
  - `test_sections_from_bookmarks`: a PDF with a 2-level TOC → `sections` rows with `page_from/page_to`, every
    chunk has `section_id` of the section covering its page.
  - `test_fitment_saved_per_source`: `index_folder(..., fitment={"make": "VW", "engine": "CBFA"})` → one
    `fitments(target='source')` row.
  - `test_readers_see_old_rows_during_reimport` (Review Focus 3): while a re-import of a changed PDF is paused
    inside its transaction (monkeypatched embedder blocks), a second connection's `page_text` returns the old text.
- [ ] **Step 2:** FAIL. **Step 3:** Implement: one transaction per source; chunks inserted with `emb`, FTS via
  triggers, vectors into `chunks_vec` (rowid = chunk id) when loaded; `pages.label` from `page.get_label()` else
  NULL. **Step 4:** PASS (whole suite). **Step 5:** commit `feat(store): library writes manuals to the store`.

### Task 3: Search on the store

**Files:** Modify `app.py` (`Hit`, `Library.search`, `_fts_query`, `_vec_search`); remove `rank_bm25`;
Test `tests/test_store_search.py`.

**Interfaces:**
- Produces: `Library.search(query: str, k: int = 8, kinds: list[str] | None = None, tiers: list[str] | None =
  None, vehicle: dict | None = None) -> list[Hit]`; `Hit` gains defaulted fields `evidence_id: str = ""`,
  `source_title: str = ""`, `tier: str = "manual"`, `owner: str = ""`, `cue_ms: int | None = None`,
  `attribution: str = ""`; `_fts_query(text: str) -> str` (quoted OR of tokens; "" when none).

- [ ] **Step 1: Failing tests**
  - existing `test_keyword_search_finds_page`, `test_paraphrase_search_finds_page`, `test_diagram_label_search`
    still pass.
  - `test_code_exact_hit_first`: a page containing `-G341-` ranks first for query `G341`.
  - `test_odd_queries_never_raise` (Review Focus 1): for each of `'"-G341-"', 'M14 x 1.5', '*', '"', 'P0300?',
    ''` → returns a list (possibly empty), no exception.
  - `test_numpy_fallback_matches_vec` (Review Focus 2): with `vec_loaded` forced False the top hit equals the
    vec result.
  - `test_vehicle_filter`: a CCTA-only source is excluded for `vehicle={"engine": "CBFA"}`; sources without
    fitments are kept.
  - `test_first_search_fast`: 20,000 synthetic chunks; first `search()` after opening < 0.3 s.
- [ ] **Step 2:** FAIL. **Step 3:** Implement: codes → FTS5 `bm25()` top 30 → vec KNN top 30 (or numpy over
  `emb` in batches of 4,096) → RRF → filters → one hit per page. **Step 4:** PASS. **Step 5:** commit
  `feat(store): FTS5 + vector + code search`.

### Task 4: Import renders, figures, legends, specs, tables, procedures, codes

**Files:** Modify `app.py` (`_import_page_extras(conn, media, source_id, doc, page_no)`, `extract_specs`,
`extract_steps`, `extract_codes`); Test `tests/test_store_import.py`.

**Interfaces:**
- Consumes: `render_page_jpeg` logic, `figure_boxes`, `parse_legend`, `page_meta` title logic (refactored to take a
  `pymupdf.Page`).
- Produces: `extract_specs(page_text: str, legend: list[LegendItem], tables: list[list[list[str]]]) ->
  list[dict]` (keys `item, part, part_code, value, value_num, unit, notes, method, checked`);
  `extract_steps(lines: list[str]) -> list[str]`; `extract_codes(text: str) -> list[tuple[str, str]]` (code, kind).

- [ ] **Step 1: Failing tests**
  - `test_legend_spec_verbatim`: legend text `"7 - Nut\n60 Nm\nM14 x 1.5\nAlways replace if removed"` → one spec
    `{"item": "7", "part": "Nut", "value": "60 Nm", "value_num": 60.0, "unit": "Nm", "checked": 1}` with notes
    containing `"M14 x 1.5"` and `"Always replace if removed"`.
  - `test_unchecked_spec_flagged`: a value not present in the page text → `checked == 0`.
  - `test_part_code_and_dtc_codes`: `"Left Front Body Acceleration Sensor -G341-"` and `"P0300"` →
    `("G341","part_code")`, `("P0300","dtc")`.
  - `test_steps_from_dashed_lines`: `["– Remove bolts -1-.", "– Lift off caliper."]` → two steps, verbatim.
  - `test_import_writes_render_and_figures`: after indexing `legend_pdf`, every page has `render_sha` whose file
    exists; `figures` and `legend_items` rows match `page_meta` output.
- [ ] **Step 2:** FAIL. **Step 3:** Implement; renders at 200 dpi greyscale sharpened (as `render_page_jpeg`);
  figure crops at 2×; `find_tables` rows into `tables_`. **Step 4:** PASS. **Step 5:** commit
  `feat(store): figures, legends, specs, tables, steps and codes at import`.

### Task 5: Page services read the store (no PDF at question time)

**Files:** Modify `app.py` (`render_page`, `render_page_jpeg`, `page_meta`, `find_figure`, `locate_part`,
`describe_point`, Core figure thumbnails); Test `tests/test_store_pages.py`, existing `tests/test_pages.py`.

**Interfaces:** Consumes Tasks 2 and 4. `render_page_jpeg(library, file, page, dpi=200) -> Path` returns the
stored render (resized from it when `dpi` differs).

- [ ] **Step 1: Failing test** `test_no_pdf_opened_after_import`: index, then monkeypatch `pymupdf.open` to raise,
  then call `render_page_jpeg`, `page_meta`, `find_figure`, `locate_part` (fake vision), `describe_point`, and a
  Core ask with the scripted model → all succeed. Existing `tests/test_pages.py` passes.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** commit
  `feat(store): page and figure services read the store`.

### Task 6: Migration from v0.3 `index.db`

**Files:** Modify `app.py` (`migrate_index_db(old: Path, lib: Library) -> int`); Test `tests/test_store.py`.

- [ ] **Step 1: Failing test** `test_migration_reuses_ocr_and_embeddings`: build a v0.3-style `index.db` (old
  schema) for the sample PDF; monkeypatch `ocr_png` and `Embedder.embed_docs` to raise; open the new Library →
  pages and chunks copied (counts equal), sections/renders/figures created.
- [ ] **Step 2:** FAIL. **Step 3:** Implement (match by file sha256). **Step 4:** PASS. **Step 5:** commit
  `feat(store): migrate v0.3 index.db without re-OCR`.

### Task 7: Store tools

**Files:** Modify `app.py` (AGENT: `SearchTool`, `OpenTool`, `GetSpecTool`, `GetTableTool`, `ListSourcesTool`;
`build_agent`); Test `tests/test_store_tools.py`, existing `tests/test_agent.py`.

**Interfaces:** Tool names `search` (alias `search_manuals`), `open` (alias `read_page`), `get_spec`,
`get_table`, `list_sources` (alias `list_manuals`). `Library.open_evidence(evidence_id: str) -> dict` (`text`,
`images: list[str]` media shas, `citation`). Output lines start with the tier in brackets, e.g. `[manual]`.

- [ ] **Step 1: Failing tests** `test_get_spec_returns_verbatim_with_citation` (`"60 Nm"`, `"(legend.pdf, p.1)"`,
  `spec:` id); `test_open_page_and_figure_evidence`; `test_aliases_still_work` (scripted model calling
  `search_manuals` still answers). **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** commit
  `feat(store): search/open/get_spec/get_table tools`.

### Task 8: Settings, back up, network refusal, Library screen

**Files:** Modify `app.py` (`Settings.library_folder: str = ""`, `Settings.video_folder: str = ""`,
`Settings.clip_lead_in_s: float = 3.0`; `/api/library/backup`; Core opens the store from settings),
`ui/index.html`, `ui/app.js` (Library screen: folder fields, **Back up library**); Test `tests/test_store.py`,
`tests/test_library.py`.

- [ ] **Step 1: Failing tests** `test_network_folder_refused` (Review Focus 4: UNC path and a path under
  `%OneDrive%` → `StoreLocationError`, nothing created); `test_backup_copies_db_and_missing_media`;
  `test_settings_roundtrip_library_fields`. **Step 2:** FAIL. **Step 3:** Implement (SQLite backup API; media
  copied by hash). **Step 4:** PASS. **Step 5:** commit `feat(store): library folder, back up, network guard`.

### Task 9: Packaging and scale check

**Files:** Modify `requirements.txt` (+`sqlite-vec==0.1.9`, −`rank-bm25`), `packaging/smolagent.spec`
(collect `sqlite_vec` binaries), `.github/workflows/build-windows.yml` (exe self-test loads the extension),
`app.py` (`--store-bench N`); Test `tests/test_store_search.py`.

- [ ] **Step 1:** `test_store_bench_cli_small`: `--store-bench 50000` writes a JSON report with
  `first_search_ms`, `p50_ms`, `p95_ms`, `rss_mb`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS;
  run `--store-bench 1000000` once and record numbers in the spec (target ≤ 2 s, ≤ 1 GB; else int8). **Step 5:**
  commit `build(store): sqlite-vec bundled; store bench`.

## P2: diagnostic data

### Task 10: Pack import

**Files:** Modify `app.py` (`import_pack(lib: Library, pack_bytes: bytes, index_meta: dict | None) -> dict`);
Test `tests/test_pack.py` (fixture: a small pack built in the test with every key and the trailing `make` tag).

- [ ] **Step 1: Failing tests** `test_pack_typed_tables` (dtc, dtc_detail, adaptation, actuator, basic_setting,
  coding, coding_values, diag_models, formulas, strings, service_procs row counts equal the pack's);
  `test_pack_rows_keep_unknown_keys`; `test_dtc_detail_engine_fitments` (CBFA/CCTA rows get `fitments.engine`);
  `test_reimport_replaces_rows`. **Step 2:** FAIL. **Step 3:** Implement (`diag_fts` filled; `dtc` chunks
  embedded; codes added). **Step 4:** PASS. **Step 5:** commit `feat(store): import the Revline pack`.

### Task 11: Linked pack source

**Files:** Modify `app.py` (`Settings.pack_source_kind: str = ""` (`folder|address|github`),
`Settings.pack_source: str = ""`; `PackSource.check(settings) -> PackCheck(version, sha256, changed: bool)`;
`PackSource.fetch(...) -> bytes`; GitHub token in keyring service `SmolAgent`, user `github-pack`; start-up check
in a background thread; `/api/pack/check`, `/api/pack/token`); Test `tests/test_pack.py`.

- [ ] **Step 1: Failing tests** `test_folder_source_imports_once` (second check → `changed False`, no re-import);
  `test_address_source_with_local_http_server`; `test_github_release_source` (fake API: `releases/tags/latest`
  → asset download with `Accept: application/octet-stream`, token header sent, token absent from logs);
  `test_bad_sha_or_truncated_keeps_old_data` (Review Focus 5). **Step 2:** FAIL. **Step 3:** Implement.
  **Step 4:** PASS. **Step 5:** commit `feat(store): linked diagnostic pack source`.

### Task 12: Diagnostic tools and settings UI

**Files:** Modify `app.py` (`LookupDtcTool`, `LookupDiagTool`), `ui/index.html`, `ui/app.js` (Settings →
Library → Diagnostic pack source: kind, path/URL, token field, **Check now**, status line with version and
counts); Test `tests/test_pack.py`, `tests/test_ui.py`.

- [ ] **Step 1: Failing tests** `test_lookup_dtc_filters_by_engine` (P0300 on CBFA shows CBFA detail, not
  CCTA-only); `test_lookup_diag_finds_adaptation_by_words`; UI test: the panel posts `/api/pack/check` and shows
  the version. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** commit
  `feat(store): lookup_dtc and lookup_diag; pack source settings`.

After Task 12: tick the roadmap's knowledge-store line, add progress-log rows, push.

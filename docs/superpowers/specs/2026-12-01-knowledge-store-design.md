# SmolAgent car library database: design

> Status: **approved by the owner** (2026-12-01). This is the design for `ROADMAP-v0.4.md` **Stage 7
> (knowledge store v1)** and the video item that was planned for v0.5. By the owner's approval it is built
> right after Stage 0 (stress test) and Stage 1 (logs): phases P1–P2 first, P3–P4 after Stage 6.
> Plan: `docs/superpowers/plans/2026-12-01-knowledge-store-p1-p2.md`.

## 1. Intent (owner's words, 2026-12-01)

- "We need a database for the information. Reading from PDFs is silly. I have a few different types of data and
  all will grow exponentially. There will be video too."
- The database "can be local or online, either or. It doesn't have to be included in the app." "We can always
  upgrade the database later."
- Video: "Download YouTube videos with consent from the owner so long as we clearly state the source and original
  owner." Example: a VW master mechanic who makes how-to videos: "totally priceless".
- Revline (the owner's Android diagnostic app) **should be fed from this database too**.
- Scope for this track: **the RAG / library database only**. The Revline cloud agent (settings help, in-car
  coding and adaptations) is a separate project run in another session.

**Why.** Today every kind of car knowledge lives in a different shape: manual PDFs that SmolAgent re-opens for
figures and renders, a 388 MB SQLite dump of TSVs and a 95 MB JSON pack for Revline, and soon video. None of it
is queryable together, none of it says which car it applies to, and the current search loads everything into
RAM. The owner wants one place that holds all of it, extracted once, searchable fast, growing without slowing
down, and shared by SmolAgent and Revline.

## 2. What exists today (checked in code, `build/v0.3` at 120aa64)

- `Library` (`app.py`, INDEX section) owns `data_dir()/index.db` with three tables: `files`, `pages`
  (`text`, `diagram_text` from OCR), `chunks` (`text`, `emb` = bge-small-en-v1.5 float32 384-d BLOB).
  Text and OCR are already done at import; `read_page` reads the DB, not the PDF.
- `Library.search()` on first use loads **every chunk row and every embedding** into RAM, stacks a numpy matrix
  and builds `rank_bm25.BM25Okapi` in Python; any index change drops the cache. Fine at ~6,400 chunks (8 VW CC
  manuals); grows linearly in time and memory with every manual.
- **The PDF is still opened at question time** in 8 places: `render_page`, `render_page_jpeg` (cached JPEG after
  first view), `page_meta` (figure boxes and legends, cached JSON after first view), `find_figure` (opens and
  re-reads pages on every call), `locate_part`, `describe_point`, the figure thumbnails in `Core` (opens the PDF
  for each search hit), and `spec_sheet_text` (owner uploads, not manuals).
- Revline data (`walladanger/obd-decode-project-vw`): decoded tables as TSVs in `out/`, a raw
  `carapp.sqlite3` (45 untyped tables, make baked into table names, no keys or indexes), and
  `out/packs/revline-all.pack`: gzip JSON, format `revline-pack` schema 1, all makes, ~1.49 M rows, built by
  `tools/build_revline_pack.py` (table shapes documented in its header), loaded whole by Revline 0.1.9.
- Manual-derived JSON for Revline (`packs-extra/vag/*.json`) is extracted by `tools/extract_vw_manuals.py`
  with a verbatim rule: every cell line is checked against the page's own text.
- Sample manual checked: `2014_CC_Body_QSB.pdf`: 219 pages, real text layer, 224 bookmarks, 154 images. Most
  torque values sit in **figure legends** ("7 - Nut / 60 Nm / M14 x 1.5 / Always replace if removed"), not in
  tables (`find_tables` finds 3 tables in the first 60 pages that mention Nm). Printed page numbers differ from
  PDF page indexes (printed 16 = PDF p.22).

## 2a. How this maps onto ROADMAP-v0.4 Stage 7

| Stage 7 asks for | Here |
|---|---|
| K2: the owner's data types | Manuals (PDF), decoded diagnostic data (CarApp / Revline pack), expert videos; later photos, notes, datalogs. |
| SQLite as system of record, typed tables | 6.2 |
| documents → pages → regions (text, figure, table) | `sources` → `pages` → `figures`, `tables_`, chunks |
| procedures and steps with step ids (for D10) | `procedures`, `steps` (6.2) |
| specs, parts, vehicle notes, photos and media | `specs`, `legend_items` (parts) + `codes`, `cars`/`car_events`, `media` |
| a stable **evidence id** with a renderable source | evidence ids (6.2), `open(evidence_id)` (6.5) |
| hybrid index moved onto the store, vector index measured | 6.3, 6.7 |
| store tools `search`, `open`, `get_table`, `get_spec`, `notes.read/write` | 6.5 (same names) |
| importers; existing PDF library migrates without re-indexing | 6.4 step 9 |
| v0.5 video: segments + keyframes, "video X @ 03:12–03:40" with a transcript quote | 6.4 Videos, exact clip start |

Trust levels use the D8 source tiers: manual · owner's data · calculation · datasheet · technical reference ·
forum/anecdote · assumption. A permissioned expert's video is tier **technical reference**, shown as
"Master tech tip" (my call, section 8).

## 3. Goals, non-goals, anti-goals

**Goals**
1. One library: manuals, diagnostic data (CarApp/Revline), expert videos; later photos and the owner's notes.
2. All extraction happens **at import**. At question time SmolAgent only queries the DB and reads cached media
   files: **no PDF is opened** to answer, view a page, show a figure or locate a part.
3. Search stays fast as the library grows: no step that loads every row into RAM; target sizes ~1 M text chunks,
   several million diagnostic rows, thousands of videos.
4. Every row knows **where it came from** (file + PDF page + printed page, video + timestamp, pack + table) and
   **which cars it applies to** (make, model, model code, years, engine code, gearbox).
5. Every source has a **D8 source tier** shown to the model and the owner: manual (authority for specs and
   procedures) first; a named owner who gave permission (e.g. the VW master mechanic) is technical reference,
   shown as "Master tech tip"; web sources carry their own tier.
6. Videos carry their owner, original link and permission record everywhere they appear.
7. SmolAgent's agent gets direct tools on the data (specs, fault codes, coding/adaptation names, videos).
8. Revline is fed from this database (pack export), so a wrong text is fixed in one place.
9. Plain, portable schema: the same tables move to Postgres later if several apps ever need to write at once.

**Non-goals (this track)**
- The Revline cloud agent, anything that writes to a car, ECU coding or flashing (other session).
- A server or cloud database now; Postgres now.
- Raw reverse-engineering tables (BasLib items, lib strings, offsets): they stay in the decode repo's
  `carapp.sqlite3`. This database holds the cleaned, pack-level data.
- Editing or re-publishing videos; downloading any video without an owner and permission record.
- Changing the v0.4 harness, UI style or model handling.

**Anti-goals (failure even if it "works")**
- An answer cites a page or moment the library can't point back to.
- A video or web value silently replaces a manual spec.
- A video appears anywhere without its owner, link and "used with permission" note.
- The first question of a session gets slower each time a manual or video is added.
- Search quality on the v0.4 bench drops below v0.3.
- Data only one app can read (opaque blobs where a table would do).

## 4. Constraints

- Windows first, Python 3.12, Linux CI must pass. Single-file app stays `app.py`; UI stays vanilla in `ui/`.
- Local-first: everything works offline once imported. Cloud is never required.
- SQLite must not be **written** over a network share (SMB locking is unreliable). Media files may live on the NAS.
- Large downloads (ffmpeg, Whisper model) happen on first use, like the engine; the installer stays small.
- Owner rules carried over: verbatim specs, no citation no claim, web only when switched on, API keys never logged.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **1 (chosen)** | **One SQLite file + content-addressed media folder.** FTS5 for keywords, sqlite-vec for vectors, media files named by SHA-256, DB stores pointers. | No server, one file to copy or back up, fits local-first and single-file preferences, SmolAgent already uses SQLite. Limits: one writer at a time; other machines get a copy or an export, not live writes. |
| 2 | Postgres + pgvector on the NAS, media on a NAS share, small API in front (via the Cloudflare tunnel). | Many apps read and write live from anywhere. Costs: a server to run and back up; nothing works when the NAS is down; the phone still needs an offline slice. |
| 3 | Qdrant for vectors + SQLite/Postgres for the rest. | Best vector search at very large scale, but two stores to keep in sync for no gain at this size. |

Cloud databases were dropped (owner prefers local; video storage is where cloud gets expensive).
**Owner picked 1** (2026-12-01), with the upgrade path to 2 kept open by a portable schema.

## 6. Design

### 6.1 Files on disk

```
<library>/                          Settings → Library → "Library folder"   (default data_dir()/library)
  carlib.db                         the database (WAL mode)
  media/ab/abcdef…​.jpg               renders, figure crops, keyframes, consent evidence (local root)
<video folder>/ab/abcdef…​.mp4        Settings → Library → "Video folder"   (default <library>/media; may be a NAS path)
```

- Media path = `<root>/<sha256[:2]>/<sha256>.<ext>`. Same bytes = same file; a move to the NAS is a copy plus a
  setting change, no DB rewrite.
- Two roots: `local` (small, hot: renders, crops, keyframes) and `bulk` (video originals).
- The app refuses to open `carlib.db` for writing on a network drive (UNC path or `GetDriveType == REMOTE`) and
  says why.
- **Back up library** (button): SQLite online backup API to a chosen folder + copy media files missing there
  (by hash). Restore = point "Library folder" at the backup.

### 6.2 Schema (version 1)

All tables carry `INTEGER PRIMARY KEY` ids unless noted; foreign keys on; `meta` holds `schema_version`,
`embed_model`, `embed_dim`, `created_at`.

**Sources, owners, permission, fitment**
```sql
media(sha256 TEXT PRIMARY KEY, root TEXT CHECK(root IN('local','bulk')), ext TEXT, mime TEXT, kind TEXT,
      bytes INTEGER, width INTEGER, height INTEGER, duration_ms INTEGER, added_at TEXT);
owners(id, name TEXT, channel TEXT, url TEXT, tier TEXT /* D8 tier */, note TEXT);
consents(id, owner_id REFERENCES owners, granted_at TEXT NOT NULL, scope TEXT NOT NULL,
         evidence_sha256 REFERENCES media NULL, recorded_at TEXT, revoked_at TEXT NULL, note TEXT);
sources(id, kind TEXT CHECK(kind IN('manual','video','diag_pack','note')), title TEXT, owner_id NULL,
        tier TEXT /* D8 */, origin TEXT /* file path or URL */, sha256 TEXT UNIQUE, consent_id NULL,
        published_at TEXT, added_at TEXT, status TEXT /* ok|error|removed */, meta_json TEXT);
fitments(id, target TEXT /* source|chunk|spec|dtc_detail|segment */, target_id INTEGER,
         make TEXT, model TEXT, model_code TEXT, year_from INTEGER, year_to INTEGER,
         engine TEXT, gearbox TEXT, market TEXT);          -- NULL field = any
```
Fitment rule: a row's own fitments win; otherwise its source's; no fitments = applies to any car. A row matches a
car when any of its fitment rows matches field by field (NULL = wildcard, year within range).
`kind='video'` sources require `owner_id` and `consent_id` (enforced in code and by a trigger).

**Manuals**
```sql
pages(source_id, page INTEGER /* 1-based PDF index */, label TEXT /* printed number */, text TEXT,
      diagram_text TEXT, has_images INTEGER, render_sha REFERENCES media, PRIMARY KEY(source_id, page));
sections(id, source_id, parent_id NULL, level INTEGER, title TEXT, page_from INTEGER, page_to INTEGER);
figures(id, source_id, page, idx, x REAL, y REAL, w REAL, h REAL /* UNIT_DPI px, as page_meta today */,
        crop_sha REFERENCES media, title TEXT);
legend_items(id, figure_id, item TEXT, part TEXT, part_code TEXT, lines TEXT /* verbatim lines under the item */);
specs(id, source_id, page, section_id NULL, figure_id NULL, item TEXT, part TEXT, part_code TEXT,
      value TEXT /* verbatim as printed */, value_num REAL, unit TEXT, notes TEXT,
      method TEXT CHECK(method IN('legend','table','text')), checked INTEGER /* 1 = value found verbatim in page text */);
tables_(id, source_id, page, idx, x REAL, y REAL, w REAL, h REAL, rows_json TEXT);   -- find_tables output
procedures(id, source_id, section_id, title TEXT, page_from INTEGER, page_to INTEGER);
steps(id, procedure_id, idx INTEGER, text TEXT /* verbatim */, page INTEGER, figure_id NULL,
      refs_json TEXT /* cross-references found in the step, e.g. "see page 24", for follow_refs */);
```
Procedures come from sections whose pages hold numbered or dashed instruction lines ("– Remove …",
"1 - Bolt"); each line is a step with a stable id, so a D10 job can say which manual step it keeps, changes
or drops.

**Evidence ids** (stable, human-readable, used in citations and by `open`):
`pg:<source>:<page>` · `fig:<id>` · `tbl:<id>` · `spec:<id>` · `step:<id>` · `seg:<id>@<cue_ms>` ·
`dtc:<make>:<code>` · `diag:<table>:<id>`. `open(evidence_id)` returns the verbatim text and the image refs
that render it (page render, figure crop, keyframe).

**Search (all kinds of text)**
```sql
chunks(id, source_id, kind TEXT /* text|diagram|transcript|caption|spec|dtc */, page NULL, segment_id NULL,
       section_id NULL, text TEXT, emb BLOB /* float32 x embed_dim */);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id',
       tokenize="unicode61 remove_diacritics 2");
CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[384]);   -- rowid = chunks.id (sqlite-vec)
codes(code TEXT, kind TEXT /* dtc|part_code|part_no|module|engine */, target TEXT, target_id INTEGER);
CREATE INDEX codes_code ON codes(code);
```
`codes` gives exact hits for things tokenizers and embeddings handle badly: `P0300`, `G341`, `N336`,
`5Q0 615 424`, `CBFA`. `chunks_fts` and `chunks_vec` are kept in step with `chunks` by triggers / the same
transaction.

**Video**
```sql
segments(id, source_id, start_ms INTEGER, end_ms INTEGER, transcript TEXT, caption TEXT NULL,
         keyframe_sha REFERENCES media);
sentences(id, segment_id, start_ms INTEGER, end_ms INTEGER, text TEXT, emb BLOB);   -- from word timestamps
scene_cuts(source_id, at_ms INTEGER, PRIMARY KEY(source_id, at_ms));
links(id, segment_id, manual_source_id, section_id NULL, page NULL, score REAL,
      cue_ms INTEGER, end_ms INTEGER,               -- the exact clip for this step
      status TEXT CHECK(status IN('auto','confirmed','rejected')));
```

**Diagnostic data (from the Revline pack)**
Typed tables for what the agent queries; every row has `make` and `source_id`:
```sql
dtc(make, code, text);                obd_dtc(code, text);
dtc_detail(id, make, code, system, model_year, engine, grp, text, monitor, criteria, threshold,
           enable, time, mil, procedure, ref TEXT);                     -- + fitments rows
diag_models(make, code, name, year_from, brand);
adaptation(make, ref, name, uses);    actuator(make, ref, name, uses);   basic_setting(make, ref, name, uses);
coding(make, param, bit);             coding_values(make, param, bit, byte, value);
formulas(make, tag, text);            strings(make, tag, text);
service_procs(id, make, slot, title, module_json, steps_json, requires_json, warning, models_json,
           verified INTEGER, ref TEXT);
```
Every other pack key (guides, maintenance, maintenance_schedules, obd_pids, mode06, service_menu,
vehicle_ecus, eculib, …) goes to `pack_rows(source_id, key, make, idx, json)` so an export can rebuild the pack
exactly. Row shapes and the trailing `make` tag are as documented in `build_revline_pack.py`.
Names in `adaptation`, `actuator`, `basic_setting`, `coding`, `coding_values` and `diag_models` are searched
through their own keyword index `diag_fts(kind, make, ref, text)` (FTS5), not embedded; the 1.2 M-row `strings`
table is looked up by tag only.

**Cars and history** (defined now, used by v0.4 Stage 6 vehicle notes and later by the Revline agent)
```sql
cars(id, name, vin, make, model, model_code, year, engine, gearbox, notes);
car_events(id, car_id, at TEXT, kind TEXT /* note|scan|dtc_snapshot|coding_backup|adaptation_backup|write|job */,
           module TEXT, payload_json TEXT, actor TEXT /* owner|app|agent */);
```
v0.4 Stage 6 `remember`/`recall` writes here instead of `vehicles/<name>.json`.

### 6.3 Search

`Library.search(query, k=8, kinds=None, tiers=None, vehicle=None) -> list[Hit]`
1. **Exact codes**: tokens matching the `codes` patterns are looked up first; matches go to the top.
2. **Keywords**: FTS5 `bm25()` over `chunks_fts`, top 30 (query sanitised to quoted terms).
3. **Meaning**: sqlite-vec KNN over `chunks_vec`, top 30 (over-fetch 100 when filters are set).
4. Fuse 2 and 3 with RRF (`RRF_K = 60`, as today); filter by `kinds`, `tiers`, `vehicle` fitment; one hit per
   page/segment (as today).
5. `Hit` gains `evidence_id`, `source_title`, `tier`, `owner`, `cue_ms`, `attribution`.

If the sqlite-vec extension can't load, fall back to numpy over `emb` read in batches (never all rows at once).
`rank-bm25` is removed. The existing chunking (1,000 chars, 150 overlap, `text`/`diagram` kinds) and embedder are
kept so bench results stay comparable.

### 6.4 Import pipelines

All imports are background jobs with progress in the Library screen, one writer at a time, each source in one
transaction (a failed import leaves nothing half-written). Re-import is by SHA-256, as today.

**Manuals** (Library → Add manuals / Re-index)
1. Fitment dialog per batch: make, model, model code(s), years, engine code(s), gearbox; remembers the last answer.
2. Pages: existing `extract_pages` (text + OCR, ruling R12) and `chunk_page`, unchanged.
3. Sections from PDF bookmarks (`get_toc`), page ranges from the next sibling; every chunk gets `section_id`.
4. Printed page label per page where it can be read reliably (page label or header/footer number); NULL otherwise.
   Citations stay `(File.pdf, p.N)` with N = PDF page; the UI may show "printed 16".
5. Renders: today's `render_page_jpeg` (200 dpi, greyscale, sharpened) for every page into `media`; other sizes
   (vision 1,600 px, thumbnails) are made from that JPEG, never from the PDF.
6. Figures and legends: today's `figure_boxes` + `parse_legend` + title logic from `page_meta`, run at import
   into `figures`/`legend_items`; crops at 2× into `media`.
7. Specs: legend items with a value line, table rows with a unit (`find_tables`), and "item … N Nm"-style text
   lines; value kept **as printed**; `checked = 1` only if the value string occurs in the page text (whitespace
   normalised), the rule `extract_vw_manuals.py` uses. Units list: Nm, lb·ft, mm, bar, kPa, °C, L, ml, V, Ω, A.
8. Codes: DTCs, part codes (`-G341-`), part numbers, engine codes into `codes`.
9. Migration from v0.3: when `index.db` exists and a manual's SHA-256 matches, copy its `pages` text/OCR and
   chunk embeddings instead of re-running OCR; then do steps 3–8.

After import the PDF is only needed for **Open original** and re-import; the Library screen marks a missing PDF
but everything else keeps working.

**Diagnostic data** (Settings → Library → **Diagnostic pack source**, a live link, not a one-off import)
- The owner links a source once; SmolAgent checks it at start-up and on **Check now**, and imports only when the
  pack's `version`/`sha256` changed. Reinstalling the app downloads nothing: the library folder lives in
  `data_dir()` outside the install folder and the uninstaller leaves it.
- Source types:
  - **Folder**: the decode repo's local clone, `…\obd-decode-project-vw\out\packs` (reads `index.json`).
    Rebuilding the pack there (`tools/build_revline_pack.py`) is picked up on the next check.
  - **Address**: any `index.json` URL, e.g. the one `tools/serve-packs.bat` prints (same source Revline uses).
  - **GitHub release**: `walladanger/obd-decode-project-vw`, tag `latest` (the release CI rebuilds on every push
    to `main`); private repo, so a read-only fine-grained token is kept in Windows Credential Manager like the
    cloud keys. Uses the GitHub API (`releases/tags/latest` → asset `revline-all.pack`).
- Input format: `revline-all.pack` + `index.json`. Verify `sha256` against `index.json` when present; record the
  pack version as the source.
- Typed tables + `pack_rows` as in 6.2; DTC codes and module addresses into `codes`; `dtc_detail` engine codes
  into `fitments` (CBFA / CCTA / CNNA keep their different meanings).
- `chunks` of kind `dtc` (code + text + detail) so fault codes are also found by meaning.
- Re-importing a newer pack replaces that source's rows.

**Videos** (Library → Add video)
1. Input: YouTube URL or a file the owner sent; **owner** (pick or create; owner tier defaults to technical reference,
   changeable per owner); **permission**: date and scope required, evidence file (email or screenshot) optional; fitment.
2. Download with `yt-dlp` (best ≤ 1080p MP4, info JSON kept in `sources.meta_json`: title, channel, upload date,
   URL, id, duration). ffmpeg is fetched on first video import into `data_dir()/tools`. A supplied file skips this.
3. Store the original in the `bulk` root by SHA-256, remuxed with `-movflags +faststart` (no re-encode) so the
   player can jump straight to any second without loading the file first.
4. Transcript: audio → 16 kHz mono → `faster-whisper` `large-v3` (CUDA float16 on a selected GPU; int8 on CPU as
   fallback), VAD on, word timestamps. Model downloaded on first use. The job waits rather than unloading a chat
   model that is answering.
5. Segments: Whisper sentences merged into ~30–60 s windows, also cut at scene changes.
6. Keyframes: ffmpeg scene detection plus one frame per segment midpoint, 960 px JPEG, into `media`.
7. Captions (setting, default on when a vision model is installed): the owner's local vision model through the
   engine describes the repair action and parts in each keyframe; stored as `caption`, labelled machine-written,
   never a source of values.
8. Embed transcript and caption chunks; codes mentioned go to `codes`.
9. Links: each segment is searched against manual chunks with the same fitment; the best section above a score
   threshold is stored as `links(status='auto')` with its own `cue_ms`/`end_ms` (rule below). The owner can
   confirm or reject links on the video's page.
10. Revoking permission: marking a consent revoked removes the source, its rows and its media files.

**Exact clip start (owner: "very important").** A clip must open at the exact moment the procedure is shown,
with no fast-forwarding or rewinding. Segments (~30–60 s) are only the search unit; the play point is worked
out per hit, at sentence level:
- At import, Whisper word timestamps are grouped into `sentences` (each with start/end and an embedding) and
  ffmpeg scene changes are stored in `scene_cuts`.
- For a hit (search result or step link), the sentences of the hit segment and its neighbours are scored
  against the query or step text; the first sentence of the best-scoring run is the **anchor**.
- `cue_ms` = anchor start − **3.0 s lead-in** (owner ruling; Settings → Library → "Clip lead-in", default 3 s);
  if a scene cut lies within the 2 s before that point, `cue_ms` snaps back to the cut so the clip opens on a
  clean shot. The lead-in is never shorter than the setting. `end_ms` = end of the last contiguous relevant
  sentence + 1.0 s, extended to the next scene cut if it is within 3 s.
- The player opens at `cue_ms`, plays to `end_ms` and stops with **Replay clip** and **Keep watching**.
- The owner can nudge the start and end (±1 s, ±5 s) and **Save as this step's clip**; that writes `cue_ms`/
  `end_ms` to the link and marks it `confirmed`. Confirmed cues always win.
- If Whisper word times prove too loose on the owner's videos, add forced alignment (wav2vec2, as WhisperX
  does) for the words; the tables stay the same.
- Test: a labelled set of at least 10 cases from the owner's videos (question or step → the second the owner
  says the procedure starts on screen). Pass = every cue starts between 3 s and 5 s before the marked second,
  never later.

### 6.5 SmolAgent integration

- `Library` is re-implemented on `carlib.db` with the **same public methods** (`index_folder`, `search`,
  `page_text`, `page_counts`, `diagram_pages`, `pdf_path`, `manuals`, `stats`, `close`) so Core and the GUI keep
  working; new methods for figures, specs, diagnostic lookups, videos, owners, cars.
- `render_page`, `render_page_jpeg`, `page_meta`, `find_figure`, `locate_part`, `describe_point` and the Core
  figure thumbnails read `pages.render_sha`, `figures`, `legend_items` and `media` instead of opening the PDF.
  `find_figure` scores against `legend_items` with SQL. (`spec_sheet_text` for owner uploads is unchanged.)
- Store tools (Stage 7 names; registered as smolagents Tools until Stage 2's registry exists, then ported):
  - `search(query, types?, vehicle?)`: replaces `search_manuals` (old name kept as an alias); `types` from
    `text|diagram|spec|step|dtc|transcript|caption`; returns evidence ids.
  - `open(evidence_id)`: verbatim text + image refs; `read_page(file, page)` stays as a thin alias.
  - `get_spec(query, vehicle?)`: spec rows verbatim with evidence id; unchecked rows marked "unchecked".
  - `get_table(evidence_id)`: a table's rows.
  - `lookup_dtc(code, vehicle?)`: per-make text + matching `dtc_detail` for the car's engine.
  - `lookup_diag(kind, query, make?)`: adaptation / actuator / coding / coding values / basic settings.
  - `search(…, types=["transcript","caption"])` covers videos in P3; hits carry title, owner, cue, link and
    attribution.
  - `list_sources()`: replaces `list_manuals` (old name kept as an alias).
  - `notes.read/write` (Stage 6) use `cars`/`car_events`.
- Citation formats: manual `(File.pdf, p.N)` as now; video `(Video: <title>, <owner>, 04:12)`; diagnostic data
  `(Diagnostic data: <make> <table>)`. Tool output always prefixes the tier: `[manual]`, `[technical reference]`, `[forum]` …
- Answer rules (prompt, enforced where the app already enforces): specs and torque values only from `manual`
  rows with a page; expert content is shown as **"Master tech tip"** next to the matching step with the clip
  cued to its start; if a linked segment's transcript states a different value with the same unit as the step's
  manual value, the step shows a "Video says X" flag instead of choosing.
- UI (current style, no redesign): Library screen gains **Add video**, **Import diagnostic pack**,
  **Owners & permissions**, **Back up library**, and per-video page (segments, links to confirm). Step cards
  gain video chips (keyframe, owner, time; click plays from that time in the existing page window, an HTML5
  `<video>` fed by a new `/api/media/<sha256>` route that supports HTTP Range so seeking works).

### 6.6 Revline export

**Export Revline pack** (Library screen and `--export-pack <dir>`): builds `revline-all.pack` (gzip JSON,
schema 1) and `index.json` (version, counts, size, sha256) from the database: typed tables + `pack_rows`.
Parity test: import pack → export → identical JSON after canonical ordering. Revline 0.1.9 keeps working
unchanged. Anything Revline does beyond reading the pack (per-car slices, an on-phone SQLite) belongs to the
Revline session. Making the decode repo write straight into this database (so the pack import step goes away)
is a later change in that repo.

### 6.7 Speed and size targets (measured, reported in the bench)

- No `pymupdf.open` on a manual during the question phase of any bench case after import (a test patches it to
  raise).
- First search after app start ≤ 300 ms on the owner's library (today it builds BM25 and the matrix first).
- Synthetic library of 1 M chunks: search ≤ 2 s and process memory growth ≤ 1 GB; if float vectors miss it,
  switch `chunks_vec` to int8 and report the recall change on the bench.
- Bench answers no worse than the v0.3 baseline (v0.4 Stage 1).

**Measured (2026-12-04, `--store-bench N`, a 2-vCPU cloud VM, float vectors, query embedding not timed):**

| Chunks | DB size | Open | First search | p50 | p95 | Memory growth | numpy fallback |
|---|---|---|---|---|---|---|---|
| 20,000 (test) | n/a | n/a | < 300 ms | n/a | n/a | n/a | n/a |
| 100,000 | 588 MB | 126 ms | 166 ms | 199 ms | 257 ms | 0.3 MB | 483 ms |
| 200,000 | 1.2 GB | 16 ms | 343 ms | 380 ms | 467 ms | ~0 | n/a |
| 1,000,000 | 5.9 GB | 4.3 s* | 2.4 s | 2.0 s | 2.4 s | 0.1 MB | 5.7 s |

\* before the vector-sync check stopped counting the vec0 table (now 16 ms at 200k). Search time is the
sqlite-vec scan, linear in chunks; memory doesn't grow. 1 M chunks is at the 2 s target on this VM; the
owner's library is ~40,000 chunks today (8 manuals ≈ 6,400). Ruling: float vectors stay; if the owner's
own `--store-bench 1000000` misses 2 s, `chunks_vec` moves to int8 (or binary with a float re-score) and
the recall change is reported. Each chunk's embedding is stored twice (`chunks.emb` for the fallback and
re-sync, `chunks_vec`): ~1.5 KB a chunk.

### 6.8 Dependencies

Add `sqlite-vec` (0.1.9 has a `win_amd64` wheel; PyInstaller must bundle its DLL), `yt-dlp`, `faster-whisper`.
Remove `rank-bm25`. Downloaded on first use: ffmpeg, Whisper `large-v3`.

## 7. Phases

| Phase | Content | Done when |
|---|---|---|
| **P1 Core + manuals** | Schema v1, media store, Library rewrite, manual import (6.4 steps 1–9) incl. procedures/steps and tables, FTS5 + vector search, codes, evidence ids, `search`/`open`/`get_spec`/`get_table`, page/figure services from the DB, migration from `index.db`, back up. | SmolAgent runs entirely off `carlib.db`; no manual PDF opened at question time; targets in 6.7 met; bench ≥ baseline. |
| **P2 Diagnostic data** | Linked pack source (folder / address / GitHub release) with change check, pack import, typed tables + `pack_rows`, `lookup_dtc`, `lookup_diag`, DTC chunks, fitments for engine codes. | "What does P0300 mean on my CBFA?" answers from the DB with refs; CCTA-only detail not shown for a CBFA car. |
| **P3 Videos** | Owners and permissions, video import (download, transcript, segments, keyframes, captions, links), `search_videos`, video chips, "Video says X" flag. | A permissioned expert video imports end to end; a brake-pad question shows the manual steps with the cued clip and full attribution; the exact-start test passes; revoking permission removes it. |
| **P4 Revline export** | Pack export with parity test, index.json. | Exported pack loads in Revline 0.1.9 and equals the imported one. |

## 8. Calls made in this design (owner may overrule)

1. SmolAgent is the program that writes the library; Revline and others read exports. The DB lives in its own
   folder, not inside any installer.
2. Pack-level diagnostic data only; raw decode tables stay in the decode repo.
3. Diagnostic data enters through `revline-all.pack` (no change needed in the decode repo now).
4. Permission record needs a date and scope; the evidence file is optional.
5. Video owners default to D8 tier `technical reference` (shown as "Master tech tip"); the owner can lower any
   owner to `forum/anecdote`.
6. Existing chunking and embedder are kept so search changes are measurable; embedder swaps later are a re-embed
   job using `meta.embed_model`.
7. Vehicle notes (v0.4 Stage 6) move into `cars`/`car_events`.

## 9. Left to the builder

FTS query sanitising; vec0 vs numpy threshold; segment window and scene thresholds; printed-label detection;
spec regexes beyond the units list; Whisper compute type per GPU; exact UI layout within the current style;
how long import jobs keep the previous source readable while re-importing.

## 10. Owner rulings

- 2026-12-01 **Approved**, with the order: v0.4 Stage 0 (stress test, baseline on v0.3) → Stage 1 (logs) →
  **P1 and P2** → v0.4 Stage 2 onward, with Stage 5–6 tools built on the database; P3 and P4 after Stage 6.
- 2026-12-01 Clips must start at the exact point needed (section 6.4, "Exact clip start"), with a 3 s lead-in
  (1 s is too short).
- 2026-12-01 The diagnostic pack is a live link to the decode repo, not a re-download per install (section 6.4).

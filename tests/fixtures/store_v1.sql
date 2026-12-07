
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS media(
    sha256 TEXT PRIMARY KEY, root TEXT NOT NULL CHECK(root IN ('local','bulk')), ext TEXT NOT NULL, mime TEXT,
    kind TEXT, bytes INTEGER, width INTEGER, height INTEGER, duration_ms INTEGER, added_at TEXT);
CREATE TABLE IF NOT EXISTS owners(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, channel TEXT, url TEXT, tier TEXT NOT NULL DEFAULT 'technical_reference',
    note TEXT);
CREATE TABLE IF NOT EXISTS consents(
    id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES owners(id), granted_at TEXT NOT NULL,
    scope TEXT NOT NULL, evidence_sha256 TEXT REFERENCES media(sha256), recorded_at TEXT, revoked_at TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS sources(
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('manual','video','diag_pack','note')),
    key TEXT NOT NULL UNIQUE,            -- manuals: the PDF's path relative to the library folder ("sub/b.pdf")
    title TEXT, owner_id INTEGER REFERENCES owners(id), tier TEXT NOT NULL DEFAULT 'manual',
    origin TEXT,                         -- file path or URL it was imported from
    sha256 TEXT, mtime REAL, pages INTEGER, consent_id INTEGER REFERENCES consents(id), published_at TEXT,
    added_at TEXT, indexed_at TEXT, status TEXT NOT NULL DEFAULT 'ok', meta_json TEXT);
CREATE INDEX IF NOT EXISTS sources_sha ON sources(sha256);
CREATE TABLE IF NOT EXISTS fitments(
    id INTEGER PRIMARY KEY, target TEXT NOT NULL, target_id INTEGER NOT NULL, make TEXT, model TEXT,
    model_code TEXT, year_from INTEGER, year_to INTEGER, engine TEXT, gearbox TEXT, market TEXT);
CREATE INDEX IF NOT EXISTS fitments_target ON fitments(target, target_id);

CREATE TABLE IF NOT EXISTS pages(
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE, page INTEGER NOT NULL,
    label TEXT, text TEXT NOT NULL, diagram_text TEXT NOT NULL, has_images INTEGER NOT NULL,
    render_sha TEXT REFERENCES media(sha256), title TEXT, meta_json TEXT, lines_json TEXT,
    PRIMARY KEY(source_id, page));
CREATE TABLE IF NOT EXISTS sections(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    parent_id INTEGER, level INTEGER NOT NULL, title TEXT NOT NULL, page_from INTEGER, page_to INTEGER);
CREATE INDEX IF NOT EXISTS sections_source ON sections(source_id, page_from);
CREATE TABLE IF NOT EXISTS figures(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, idx INTEGER NOT NULL, x REAL, y REAL, w REAL, h REAL, code TEXT,
    crop_sha TEXT REFERENCES media(sha256), title TEXT);
CREATE INDEX IF NOT EXISTS figures_page ON figures(source_id, page);
CREATE TABLE IF NOT EXISTS legend_items(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, figure_id INTEGER REFERENCES figures(id) ON DELETE CASCADE, item TEXT NOT NULL,
    part TEXT NOT NULL, part_code TEXT, lines TEXT, notes_json TEXT, torque_nm REAL);
CREATE INDEX IF NOT EXISTS legend_page ON legend_items(source_id, page);
CREATE TABLE IF NOT EXISTS specs(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, section_id INTEGER, figure_id INTEGER, item TEXT, part TEXT, part_code TEXT,
    value TEXT NOT NULL, value_num REAL, unit TEXT, notes TEXT,
    method TEXT CHECK(method IN ('legend','table','text')), checked INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS specs_source ON specs(source_id, page);
CREATE TABLE IF NOT EXISTS tables_(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, idx INTEGER NOT NULL, x REAL, y REAL, w REAL, h REAL, rows_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS procedures(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    section_id INTEGER, title TEXT NOT NULL, page_from INTEGER, page_to INTEGER);
CREATE TABLE IF NOT EXISTS steps(
    id INTEGER PRIMARY KEY, procedure_id INTEGER NOT NULL REFERENCES procedures(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, figure_id INTEGER, refs_json TEXT);

CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, page INTEGER, segment_id INTEGER, section_id INTEGER, chunk_idx INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL, emb BLOB, ref TEXT);  -- ref: the evidence id of a chunk that isn't a page (dtc:VAG:P0300)
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id, page);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize="unicode61 remove_diacritics 2");
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS codes(
    code TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, target_id INTEGER NOT NULL, source_id INTEGER);
CREATE INDEX IF NOT EXISTS codes_code ON codes(code);
CREATE INDEX IF NOT EXISTS codes_source ON codes(source_id);

CREATE TABLE IF NOT EXISTS segments(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, transcript TEXT, caption TEXT,
    keyframe_sha TEXT REFERENCES media(sha256));
CREATE TABLE IF NOT EXISTS sentences(
    id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, text TEXT NOT NULL, emb BLOB);
CREATE TABLE IF NOT EXISTS scene_cuts(
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE, at_ms INTEGER NOT NULL,
    PRIMARY KEY(source_id, at_ms));
CREATE TABLE IF NOT EXISTS links(
    id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    manual_source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE, section_id INTEGER, page INTEGER,
    score REAL, cue_ms INTEGER, end_ms INTEGER,
    status TEXT NOT NULL DEFAULT 'auto' CHECK(status IN ('auto','confirmed','rejected')));

CREATE TABLE IF NOT EXISTS dtc(source_id INTEGER, make TEXT, code TEXT NOT NULL, text TEXT);
CREATE INDEX IF NOT EXISTS dtc_code ON dtc(code, make);
CREATE TABLE IF NOT EXISTS obd_dtc(source_id INTEGER, code TEXT NOT NULL, text TEXT);
CREATE TABLE IF NOT EXISTS dtc_detail(
    id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, code TEXT NOT NULL, system TEXT, model_year TEXT,
    engine TEXT, grp TEXT, text TEXT, monitor TEXT, criteria TEXT, threshold TEXT, enable TEXT, time TEXT,
    mil TEXT, procedure TEXT, ref TEXT);
CREATE INDEX IF NOT EXISTS dtc_detail_code ON dtc_detail(code, make);
CREATE TABLE IF NOT EXISTS diag_models(source_id INTEGER, make TEXT, code TEXT, name TEXT, year_from INTEGER,
    brand TEXT);
CREATE TABLE IF NOT EXISTS adaptation(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS actuator(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS basic_setting(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS coding(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, param TEXT, bit TEXT);
CREATE TABLE IF NOT EXISTS coding_values(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, param TEXT, bit TEXT,
    byte TEXT, value TEXT);
CREATE TABLE IF NOT EXISTS formulas(source_id INTEGER, make TEXT, tag TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS strings(source_id INTEGER, make TEXT, tag TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS strings_tag ON strings(tag, make);
CREATE TABLE IF NOT EXISTS service_procs(
    id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, slot TEXT, title TEXT, module_json TEXT, steps_json TEXT,
    requires_json TEXT, warning TEXT, models_json TEXT, verified INTEGER, ref TEXT);
CREATE TABLE IF NOT EXISTS pack_rows(source_id INTEGER NOT NULL, key TEXT NOT NULL, make TEXT, idx INTEGER NOT NULL,
    json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS pack_rows_key ON pack_rows(source_id, key, idx);
CREATE VIRTUAL TABLE IF NOT EXISTS diag_fts USING fts5(
    kind UNINDEXED, make UNINDEXED, ref UNINDEXED, text, tokenize="unicode61 remove_diacritics 2");

CREATE TABLE IF NOT EXISTS cars(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, vin TEXT, make TEXT, model TEXT, model_code TEXT, year INTEGER,
    engine TEXT, gearbox TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS car_events(
    id INTEGER PRIMARY KEY, car_id INTEGER NOT NULL REFERENCES cars(id) ON DELETE CASCADE, at TEXT NOT NULL,
    kind TEXT NOT NULL, module TEXT, payload_json TEXT, actor TEXT);

CREATE TRIGGER IF NOT EXISTS sources_video_needs_consent BEFORE INSERT ON sources
WHEN NEW.kind = 'video' AND (NEW.owner_id IS NULL OR NEW.consent_id IS NULL)
BEGIN SELECT RAISE(ABORT, 'a video source needs an owner and a permission record'); END;
CREATE TRIGGER IF NOT EXISTS sources_video_keeps_consent BEFORE UPDATE OF kind, owner_id, consent_id ON sources
WHEN NEW.kind = 'video' AND (NEW.owner_id IS NULL OR NEW.consent_id IS NULL)
BEGIN SELECT RAISE(ABORT, 'a video source needs an owner and a permission record'); END;

# Catalogue v2 and the evidence check: design

> Status: **draft for the owner's approval** (2026-12-04). Builds on the knowledge store (P1/P2, built on
> `build/v0.4`). Comes before ROADMAP-v0.4 Stage 2, on the current answer path; the Stage 2 loop reuses it
> unchanged (the rules live in Core). Owner's choice of approach: **B, rules plus the vision model at import**.

## 1. Intent (owner's words, 2026-12-04)

- The trigger: asked how to change the radiator, the app showed a diagram of trunk removal: "SOO wrong it was at
  the literal other end of the vehicle."
- "A massive fundamental problem is that nothing is being catalogued … It knows where data file X1010 is but
  doesn't actually know what X1010 is … it needs to understand it's a picture of 'whatever'."
- "Keep an actual index of the catalogue in the traditional sense: pg.1 is this, pg.2 is that … what that page
  has on it: a diagram of a brake pad and a diagram of a caliper, and any instructional information."
- "A spec has to come from a real world thing people can see. That is the only truthful source." "A
  manufacturer's manual should be 100%."
- "In every answer … a clickable source link … direct to a high quality image of the PDF page. The image should be
  zoomable, the area highlighted." Web or other documents: "a direct link … in a small clickable icon next to the
  technical specification."
- Three versions of the data: "the full PDF viewable as it is at the source"; "the full manual but without the
  headers and footers, logos and other noise"; "clean machine data like .md … less is more."
- Vector pages: "preferred. Make this part of the ingestion process."
- End goal: "ask the LLM a question and the LLM answers by reading and understanding what it is actually
  reading." This design is the step that makes that possible: the app knows what every page and figure is, and
  every value it shows can be seen on the page.

**What the code does today** (checked on `build/v0.4` at 5433b54): no system or location exists anywhere; figures
are stored with page, box, crop, title and code only; every legend item and step on a page is tied to the page's
*first* figure (`first_fig` in `_write_extras`); figures have no section or procedure link; nothing says what a
figure shows; the step-card picture fallback (`aiFigure` in `ui/app.js` → `find_figure`) matches words with a
score divided by the legend name's length, so a legend item named "Lock" matches "lock carrier" perfectly; values
in answers are never looked for on the cited page (only "was the page opened" is checked).

## 2. Research behind it

- **MIDR** (arXiv 2609.01316, 2026): index-time enrichment. A multimodal model turns each rendered page into
  verified text fields at import; search runs on those fields. Training-free; competitive with page-image
  retrievers at ~9× less index memory. This is approach B.
- **CiteVQA** (2605.12882): models often answer right while citing the wrong region; best open model 22.5 %
  strict attributed accuracy. **DRAGON** (2604.25231): models draw poor evidence boxes. **Enginuity**
  (2606.03410, service/repair manuals): models name parts fairly well, describe and reason about them poorly.
  Consequence for this design: **values and highlight boxes come from the PDF text layer by code; the model only
  describes, and its descriptions are checked against the text layer.**

## 3. Goals, non-goals, anti-goals

**Goals**
1. A catalogue a person could read: table of contents; per page, what is on it; per figure, what it shows,
   from which side, which system and where on the car, which parts are called out; per part, every page and
   figure it appears on.
2. Every page and figure carries a **system** (cooling, brakes, body front, …) and a **location on the car**
   (zone + side).
3. Three versions of each manual, all anchored to the same page boxes: source (PDF + vector SVG page), clean
   manual, machine data (Markdown + structured rows).
4. The picture picker uses the catalogue and **never shows a figure from another area of the car**.
5. Every value in an answer carries its evidence; Core checks it; a small source icon opens the page zoomed to
   the highlighted line.
6. The model can browse the catalogue (table of contents, page inventory) the way a person flips through a
   manual.

**Non-goals (this design)**
- The 3D car map and drawn how-to schematics (next design; this catalogue's zones and part links are its input).
- Training or fine-tuning any model (later, once the check set exists; the evidence check becomes a reward).
- Web research tools (Stage 6); the evidence format is ready for URLs now.
- Replacing SQLite.

**Anti-goals (failure even if it "works")**
- A figure from another area of the car shown for a step.
- A value marked verified that the owner can't see highlighted on a page.
- A model-written description used as the source of any value (descriptions never carry numbers).
- Correct cross-system steps blocked (the radiator job goes through the lock carrier service position, Rep. Gr.
  50, body front).
- Chat answering stalls while a catalogue job runs.

## 4. Constraints

Single-file `app.py`, vanilla `ui/`, Windows first, Linux CI green, local-first (enrichment uses the owner's
local vision model through the existing engine; cloud never required), whole-file deliveries to the owner,
pushes to numbered V4.x branches, new dependencies within B2 (+40 MB / +0.5 s import).

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Rules only: bookmarks, Rep. Gr. numbers, legends, layout | Fast, predictable, no GPU; can't say what a figure *shows*. |
| **B (chosen)** | **A + the local vision model at import writing the page inventory and figure descriptions, checked by code against the text layer, spot-checked by the owner** | One-off GPU job (~seconds per page, resumable, in the background); gives the catalogue meaning. Research: MIDR. |
| C | Page-image embeddings (ColPali family) | Finds pages but says nothing about them; opaque. Possible later as an extra search signal. |

## 6. Design

### 6.1 Three versions of the data (all anchored to page boxes)

1. **Source.** The PDF stays (Open original, re-import). New at import: a **vector SVG of every page**
   (`page.get_svg_image(text_as_path=False)`) into `media` (`kind='page_svg'`); text and line work stay sharp at
   any zoom. Figures in these manuals are **embedded raster images**, so in the SVG they keep their native
   resolution. For blur-free figure zoom each figure crop is also **traced to SVG** (`vtracer`, MIT, wheels for
   win_amd64; measured against B2) as `kind='figure_svg'`. The viewer shows the original raster up to its native
   resolution and switches to the traced version beyond it, labelled "vector trace"; one click shows the
   original. The 200-dpi JPEG stays as fallback and for thumbnails.
2. **Clean manual.** Per page, text lines are classified: running header/footer (same text ± page number at the
   same position on ≥ 30 % of a manual's pages), page labels, copyright and edition lines, logos (small images
   repeated across pages), and body. Body lines in reading order are stored as `pages.clean_json`
   (`[[x0,y0,x1,y1,text,kind]]`, kind = heading/step/legend/note/table/warning/body) and `pages.clean_text`.
   Search chunks are rebuilt from clean text (noise no longer matches queries).
3. **Machine data.** Per section, Markdown with anchors back to the page (`<!-- p.41 L12 -->`), plus the
   structured rows (specs, legend items, procedures, steps, figures, parts). **Export catalogue** writes
   `catalogue/<manual>/<NN section>.md` and `catalogue.json`; the app reads from the database, the files are for
   the owner and other tools (Revline later).

### 6.2 Catalogue schema (store schema v2, migrated in place)

```sql
systems(rep_gr INTEGER PRIMARY KEY, name TEXT, default_zone TEXT);      -- seeded table, editable in Settings
pages  + rep_gr INTEGER, system TEXT, zone TEXT, side TEXT, kinds_json TEXT, summary TEXT,
         clean_json TEXT, clean_text TEXT, svg_sha TEXT, cat_by TEXT /* rules|model|owner */, cat_state TEXT;
figures + section_id INTEGER, procedure_id INTEGER, system TEXT, zone TEXT, side TEXT, view TEXT,
          description TEXT, svg_sha TEXT, cat_by TEXT, cat_state TEXT /* ok|flagged|confirmed */;
legend_items.figure_id   -- now assigned by geometry (6.3), not "first figure on the page"
parts(id, name TEXT, part_code TEXT, system TEXT, zone TEXT, side TEXT);
part_mentions(part_id, target TEXT /* figure|legend|step|spec|page */, target_id INTEGER, source_id, page);
catalogue_flags(id, target TEXT, target_id INTEGER, reason TEXT, state TEXT /* open|fixed|accepted */);
```
Zones: `front` (bumper, grille, lock carrier), `engine_bay`, `cabin`, `rear` (rear lid, rear bumper),
`underbody`, `roof`, `wheel` (hub, brakes, suspension at a corner); side: `left`, `right`, `centre`, NULL.

### 6.3 Import: rules pass (deterministic, always runs)

1. **Repair group** from the page header ("Rep. gr. 19", "Rep. Gr. 19", "RG 19") → `rep_gr`; **system** from the
   seeded `systems` table (VW numbering: 17 lubrication, 19 cooling, 26 exhaust, 46/47 brakes, 50 body front,
   53 body rear, 55 bonnet and lids, 94 lights, …). The seed is checked against the owner's manuals on first
   import; a repair group not in the table is flagged, never guessed.
2. **Section** from bookmarks (as today); every figure gets `section_id`, and `procedure_id` when its page belongs
   to a procedure.
3. **Location** from a keyword table over section and page titles (bonnet, lock carrier, grille → front; rear
   lid, tailgate, boot → rear; left/right → side), falling back to the system's default zone. Rep. Gr. 55 covers
   both the bonnet (front) and the rear lid (rear), so titles decide there, never the group alone.
4. **Legend → figure by geometry**: a legend block belongs to the figure whose vertical span it overlaps most
   (or the nearest figure below its heading); **step → figure** by explicit "Fig. N"/figure code references,
   else the nearest figure in the same procedure on that page.
5. **Parts**: legend names and part codes normalised into `parts`; each mention recorded.
6. **Noise lines** classified (6.1-2); SVG page and figure traces written (6.1-1).

### 6.4 Import: enrichment pass (vision model, background, resumable)

- Runs after the rules pass as a background job per manual (Library → Catalogue → **Describe pages**), page by
  page, resumable, waiting while a chat answer is running. Model: the owner's installed local vision model
  (setting; the app lists those whose capabilities include vision). Temperature 0, JSON schema via the engine's
  `format`.
- Input per page: the page rendered from SVG at 1,600 px, the clean text, and the rules results (system, zone,
  legend items, step lines).
- Output (schema): `summary` (one or two sentences: what this page is for), `kinds` (figure, steps, specs table,
  warning, wiring, overview), per figure `{description, view, parts_shown[], zone, side}`. Prompt rule: describe
  what is shown and from where; **no numbers, no values**.

### 6.5 Import: verification pass (code)

- Every name in `parts_shown` must match a legend item or a text-layer phrase on that page (normalised, fuzzy ≥
  threshold); unmatched names are dropped and counted.
- Digits with units in any model text are removed (descriptions never carry values).
- System: the repair group wins. Zone/side: the rules value wins when it exists; a model value that disagrees
  opens a `catalogue_flags` row ("model says rear, section says front"); the model fills zone only where rules
  had none.
- Each row records `cat_by` and `cat_state`. Pages with flags are shown first in the review screen.

### 6.6 Review screen (Library → Catalogue)

Table of contents per manual (sections → pages) with each page's summary, kinds and tags; figure thumbnails with
description, view and zone; flags first; edit and **Confirm** per page/figure (owner edits set `cat_by='owner'`
and are never overwritten by a re-run). **Spot-check**: 20 random pages per manual plus all flagged ones are
queued for the owner; the catalogue's measured error rate from the spot-check is shown per manual.

### 6.7 Retrieval uses the catalogue

- Search indexes clean-text chunks plus new chunk kinds `page_summary` and `figure_desc` (labelled
  machine-written); hits carry system, zone and evidence id.
- New filters: `systems`, `zones`. The question's area is inferred by matching its words against `parts`
  (radiator → cooling, front); search ranks that area first and labels other-area hits.
- New tool **`catalogue(manual?, section?, page?)`**: the table of contents, a section's page list with
  summaries, or one page's inventory. The model can flip through the manual like a person.

### 6.8 Picture picker (replaces the word-overlap fallback)

For a step, in order: figures linked to the step → figures of the step's procedure → same section → same system
**and** zone. Pages reached through a cross-reference from the procedure (`steps.refs_json`, e.g. radiator job ⇒
lock carrier service position) count as the same procedure. **Never another zone; no match means no picture**,
with the note "no manual figure for this step". Name scoring becomes symmetric overlap with common words (bolt,
nut, lock, seal, cover, clip, bracket, screw, washer) worth nothing on their own.

### 6.9 Evidence check (approved 2026-12-04: retry, then mark; 2 retries; current answer path)

- **Answer format**: steps and the answer carry `values[]`: `{text, value, unit, evidence: {kind: page|spec|url,
  file, page, quote | spec_id | url}}`. Torque, sizes, capacities, pressures, part numbers, intervals.
- **Core checks each value**: the page exists and was opened (or the spec row was looked up); the quote occurs in
  the page's text (normalised); the value occurs in the quote; the page's system/zone matches the answer's
  procedure area or is reached by a cross-reference (the answer's area: inferred from the question's part names
  per 6.7, else the first procedure the answer cites). Results: `verified` · `wrong_area` · `not_on_page` ·
  `unsourced`.
- **Retry**: failures go back to the model as one reminder listing each failure (e.g. "35 Nm cited from
  Body_rear.pdf p.88, Rear lid, Rep. Gr. 55; the job is cooling, front: search again"); up to 2 retries
  (setting 0–5); still-failing values get a red flag; nothing unverified is shown as verified.
- **Source icon** next to every value and step: opens the viewer on the page SVG, zoomed to the line's box from
  `clean_json`, with the line highlighted; legend values also ring the item on the figure. URLs (Stage 6) open the
  source; the icon shows the D8 tier.
- **Trust**: manual = truth; a value from any lower tier that conflicts with a manual value on the same item is
  shown with the manual value and a conflict flag, never instead of it.

### 6.10 Tests

Synthetic PDFs built in the tests (no owner data): a cooling page (Rep. Gr. 19, radiator legend), a body-rear
page (Rep. Gr. 55, rear lid, legend item "Lock"), a body-front page (Rep. Gr. 50, lock carrier) referenced from
the radiator procedure. The picker never returns the rear-lid figure for any radiator step; the lock-carrier page
is allowed through the cross-reference; a value missing from its page fails; a value from the wrong area fails
and triggers a retry; a two-figure page assigns legends correctly; headers/footers are stripped; SVG pages and
traces are written; the verification pass drops invented parts and numbers (fake vision model); owner edits
survive a re-run; migration from schema v1 keeps everything. Owner-side: the radiator question on his real
manuals becomes a check-set case.

### 6.11 Delivery

Three pushes, each a numbered branch (`V4.n-<name>-<short id>`), each usable on its own:
1. **Catalogue rules**: schema v2, SVG pages and figure traces, clean text, repair group/system/zone, legend
   geometry, parts, new picker, `catalogue` tool. (Fixes the radiator/trunk class of error.)
2. **Catalogue enrichment**: vision pass, verification, review screen, spot-check, catalogue export.
3. **Evidence check**: values with evidence, Core checks, retries, source icons with highlighted lines.

## 7. Calls made in this design (owner may overrule)

1. Figures are traced to SVG for deep zoom; the original raster is shown up to its native resolution and is one
   click away; the trace is labelled.
2. Header/footer threshold: the same line at the same position on ≥ 30 % of a manual's pages.
3. Rules beat the model for system and zone; disagreements are flagged, not auto-resolved.
4. Spot-check size: 20 random pages per manual plus every flagged page.
5. The model's descriptions are searchable and shown labelled "machine-written"; they are never evidence for a
   value.
6. Enrichment pauses while an answer is running and resumes after.
7. `vtracer` is the tracer if it meets B2; otherwise `potrace` via `pypotrace`, else tracing is skipped and the
   raster is shown.
8. The answer's area comes from the question's part names, else from the first procedure the answer cites.

## 8. Left to the builder

Fuzzy-match thresholds; the zone keyword table beyond the examples; legend/figure overlap tie-breaks; SVG size
limits (a page SVG over a size limit stores the JPEG only); tracing parameters; how clean-text chunks replace old
chunks without changing embeddings of unchanged text; review-screen layout within the current style.

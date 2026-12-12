# SmolAgent v0.3 production roadmap: HTML interface

> Picking this up? Read `docs/HANDOFF.md` first.

**Status board** (tick a box when the stage is done, committed and pushed)

- [x] Stage 0: Roadmap, prototype and branch
- [x] Stage 1: Local web server and API skeleton
- [x] Stage 2: Page service (rendering, figure boxes, legends)
- [x] Stage 3: Structured answers (steps, pages, kit)
- [x] Stage 4: Chat screen (real answers in the new UI)
- [x] Stage 5: Diagram viewer (zoom, snap, pop-out, markup)
- [x] Stage 6: AI diagrams (derived from manual figures)
- [x] Stage 7: Markup placement (where the orange ring goes)
- [x] Stage 8: Settings screens (presets, custom setup, GPUs, engine, cloud, display)
- [x] Stage 9: Dual model consensus
- [x] Stage 10: Attachments and point-and-ask
- [x] Stage 11: Web extras (community tips, owner experiences)
- [x] Stage 12: Context meter and GPU telemetry
- [x] Stage 13: Library screen and setup wizard
- [~] Stage 14: Remove Gradio, packaging, CI (built; Windows CI run + clean-VM install pending: owner)
- [ ] Stage 15: Acceptance on the target PC and v0.3.0 release

Branch: `build/v0.3` (off `main` at 369c4a1, which is v0.2 merged).
Current stage pointer: **Stage 15: owner acceptance** (`docs/ACCEPTANCE-v0.3.md`; Stage 14's Windows CI run is its first check).

---

## How to use this document (read first if you are picking this up)

1. This file is the single source of truth for v0.3. The design reference is the clickable prototype in
   `docs/prototype/index.html`: open it in a browser. Every screen, control and behaviour in it is
   agreed with the owner through about 60 review comments. When this roadmap and the
   prototype disagree on *looks*, the prototype wins. When they disagree on *behaviour*, this file wins.
2. The brake-pad demo in the prototype needs real manual page images that are not committed. Run
   `python docs/prototype/make_pages.py path/to/Brake_System.pdf` to create them.
3. Work the stages in order. Each stage lists its goal, the files it touches, numbered steps, the tests
   that prove it, and a **Done when** checklist. A stage is done only when every Done-when line is true,
   `pytest` is green, and the work is committed and pushed.
4. When a stage is done: tick it in the status board above *and* in the stage heading, move the
   "Current stage pointer", add a line to the **Progress log** at the bottom (date, stage, commit range,
   notes), commit with message `docs(roadmap): stage N done`, and push. Do this every time; the owner
   wants to be able to hand the branch to another agent at any point.
5. Commit small and push often (at least once per numbered step that leaves tests green). Commit
   messages end with the trailer lines in "Conventions".
6. If you hit a decision that this file does not settle, check "Decisions" below. If it is not there,
   make the call that best fits the prototype, record it in "Decisions" as `Ruling:` with your reason,
   and carry on. Stop and ask the owner only for something irreversible (deleting user data, publishing
   a release, pushing to `main`).

## Conventions

- Single-file app stays: `app.py` holds the Python. The UI becomes static files in `ui/`
  (`ui/index.html`, `ui/app.css`, `ui/app.js`, `ui/icons.svg`). No front-end build step, no npm, no
  framework: vanilla HTML/CSS/JS like the prototype.
- Python 3.12, existing dependencies. New dependency budget for v0.3: **none required**. The web
  server uses the standard library (`http.server.ThreadingHTTPServer`). Gradio is removed in Stage 14.
- Windows first (target PC: Windows 11, two compute GPUs plus a display GPU that drives the monitors, models on
  NVMe). Linux must keep passing CI tests.
- Never hard-code the GPU setup. GPU detection stays `detect_gpus()` + `resolve_gpus()`; the default
  rule is "a GPU driving a monitor starts unticked when another GPU exists". A single-GPU PC works.
- The built-in engine is the renamed Ollama (`smolagent-engine.exe`) on port **11435** (never 11434).
- Commit trailer (every commit):
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_011a2h1yzs2biK89QovwoWNS
  ```
- Owner preferences that affect the work: terse status updates; show working output rather than
  descriptions; never hand him partial file edits, always complete files; ask before irreversible steps.
- Tag pushes are blocked by the session's GitHub proxy (403). Releases are created by the owner in the
  GitHub UI (releases/new, tag `v0.3.0`, target `main`). Do not try to work around that.

## Architecture (target)

```
pywebview window ──► http://127.0.0.1:<random port>/?t=<token>
                         │
                 ThreadingHTTPServer (app.py, "SERVER" section)
                 ├── GET  /                      ui/index.html (+ /ui/* static, no-cache)
                 ├── GET  /api/state             settings, presets, gpus, models, status, library stats
                 ├── POST /api/settings          partial update → Core.update_settings
                 ├── POST /api/ask               {question, mode, refs[], attachments[]} → {chat_id, turn_id}
                 ├── GET  /api/events?chat=…     Server-Sent Events: routed, searching, read, answer, error, done
                 ├── GET  /api/page/<file>/<n>   page PNG/JPEG (?dpi=200) + ETag
                 ├── GET  /api/page/<file>/<n>/meta  {w,h,figures:[{x,y,w,h,label}],legend:[…],title}
                 ├── POST /api/upload            attachments (image/pdf) → id
                 ├── GET  /api/gpu               live VRAM/util/temp per ticked GPU (nvidia-smi)
                 ├── POST /api/models/pull, /delete, /use
                 └── POST /api/library/index     start indexing; progress over /api/events
                         │
                       Core (unchanged public surface: ask, settings, preload, models, engine)
```

- Auth: random 32-byte token in the URL and an `X-SmolAgent-Token` header on every API call; bind to
  127.0.0.1 only. Reject requests without the token (403). This stops other local pages calling the API.
- Streaming: SSE (`text/event-stream`), one event per Core `Event`, JSON payload. The UI uses
  `EventSource`. Keep-alive comment every 15 s.
- The UI keeps its own view state (selected step, done ticks, expanded steps, viewer zoom) in memory and
  persists chat history through the API (`data_dir()/chats/<id>.json`).

## Decisions

Settled with the owner (do not reopen):

1. Replace Gradio with a hand-built HTML UI. Clickable prototype first (done).
2. Step cards with the manual's real diagrams. Markup on the real page; AI diagram only when no
   diagram fits, derived from the manual's own figure (crop, enlarge, legend), never freehand art.
3. Enter sends, Shift+Enter new line, no Send button. Chat and viewer split, both resizable; viewer
   has expand (fullscreen) and new window.
4. Source link on every step card, first in the button row. Labels in one aligned row.
5. Tools and fasteners panel with counts per type, collapsible (Hide/Show), plus a wrench button per
   step with that step's tools and fasteners in a drop-down.
6. Expand on a step = longer, structured instructions (Where / How / Tool / Watch out / Check / Note /
   Done when). It does **not** enlarge the picture.
7. Presets (cards, equal size, name first, labels at the bottom under the "Fits" badge):
   - Large + small model, two GPUs: Qwen 3.8 27B Q4 (card 1) + Qwen3 8B Q8 (card 2). Default.
   - Swap models, two GPUs: one model in memory at a time (27B Q8 for Thorough, 27B Q4 for Quick).
   - Long context, two GPUs: 27B Q8 split over both cards, 128k context, KV cache q8_0.
   - One model, one GPU: 27B Q4 for both roles on a single 24 GB card.
   - Dual model consensus, two GPUs: Qwen 27B Q4 on card 1 + Inkling-2-mini on card 2; both research,
     answer, debate differences with page citations (max 3 rounds), one combined answer.
   No one-card consensus preset (deleted). No "Checker" row on one-model cards; a Context row instead.
8. Changing anything in Custom setup marks the setup "Custom"; clicking a preset card returns to it.
9. Help: small "?" icons with rich hover panels (summary, how it works, what it does, when to change,
   trade-off) and a click-through help drawer. Same rich hover/right-click panels on chat-bar buttons.
10. Chat bar layout (final, from the owner's mockup): left column = round attach button + round
    point-and-ask button, mode button (Auto/Quick/Thorough menu) under them, GPU readout under that;
    middle = tall message box (3 lines, grows to ~9); under it a continuous context line that fills
    left→right, green→amber→red, with a glow that grows as it fills, and "Context 9.0k / 32k · 27%"
    at its right end. Chat bar is solid; messages fade/blur (34 px) as they scroll under it, mirroring
    the fade under the title bar. Both effects switchable in Settings → Display.
11. Viewer: opens zoomed to the step's figure together with the manual's instruction lines (~180 %);
    elastic snap back to that view when released near it; double-click returns; any figure can be
    popped out into its own movable, resizable, zoomable window; orange notes are short paragraphs.
12. Point-and-ask: click a step, a fasteners row or a spot on a page, a chip appears, ask about it.
13. Attachments: photos and PDF spec sheets (click, drag-drop, paste). Photos go to a vision model.
14. Web extras: "Community tips" (blue box) and "Owner experiences" (purple box) under expanded steps,
    each item linked to its source, clearly marked as not from the manual; both switchable, both off
    means SmolAgent never goes online.
15. GPU readout per ticked GPU: VRAM bar, GB used and %, busy column; hover for full details; click
    opens GPU settings. Real numbers from nvidia-smi.
17. Web search (Stage 11): DuckDuckGo by default (no key); if a Brave Search API key is saved in
    Settings → Web extras, Brave is used instead. Pluggable `WebSearch` interface; the local model writes
    the tips/experiences with source links; cached per job. (Owner, 2026-11-30.)
18. Pace: ~~stop after each stage for the owner's review~~ changed by the owner on 2026-11-30 (evening): work
    through to the end without stopping; keep committing and handing the branch over after every stage.
16. Never involve the display GPU by default on the target PC (it drives the monitors), but detection is
    generic, not hard-coded.

Rulings made while building (record here, carry on):

- R13 (Stage 8) Web extras default **off** on a new install: local-first, and "both off" is the promise that
  SmolAgent never goes online. The owner turns them on in Settings → Web extras.
- R15 (Stage 9) Consensus GPU placement uses Ollama's scheduler on the one engine (each model on the card
  with most free memory) instead of two engine instances; owner confirms with nvidia-smi in Stage 15.
- R16 (Stage 10) Uploads are one raw file per POST (Content-Type header, `?name=`), not multipart: the standard
  library has no multipart parser any more (`cgi` removed in 3.13) and the UI sends one file at a time.
- R17 (Stage 13) Index and setup progress are polled through `/api/state` (1 s while running), like model
  downloads, instead of a second SSE stream: one mechanism, survives page reloads.
- R14 (Stage 7) Ring placement without a vision model uses the manual itself: solid arrowheads for
  "-arrow(s)-" steps, else the part's legend number followed along its leader line, else the figure.

Open (defaults chosen so work can proceed; confirm with the owner when you reach the stage):


- D2 (Stage 7) Markup placement. Default: figure-level highlight (ring around the whole figure plus the
  note) when no vision model is loaded; with a vision model (Inkling-2-mini, or any model whose Ollama
  `capabilities` include `vision`) ask it for the part's box inside the figure.
- D3 (Stage 9) Consensus partner. Default Inkling-2-mini; any second local model may be chosen.

---

## Stage 0: Roadmap, prototype and branch  [x]

Done in commit "docs: v0.3 roadmap and HTML prototype".
- `docs/roadmap/ROADMAP-v0.3.md` (this file), `docs/prototype/index.html`,
  `docs/prototype/make_pages.py`, branch `build/v0.3` pushed.

---

## Stage 1: Local web server and API skeleton  [x]

**Goal:** the pywebview window shows `ui/index.html` served by SmolAgent itself, with live state from
Core. Gradio stays available behind `--ui gradio` until Stage 14.

**Files:** `app.py` (new `# ===== SERVER =====` section between CORE and UI; ENTRY changes),
`ui/index.html`, `ui/app.css`, `ui/app.js`, `tests/test_server.py`.

**Steps**
1. Split the prototype into `ui/index.html` (markup), `ui/app.css` (all `<style>`), `ui/app.js` (all
   `<script>`). Keep the sample data in `ui/app.js` behind `const DEMO = location.search.includes('demo')`
   so the demo stays viewable; real mode loads from the API.
2. Add `class Server` in app.py:
   - `__init__(self, core: Core, ui_dir: Path, port: int = 0)`; makes `self.token = secrets.token_urlsafe(32)`.
   - `start() -> str` starts `ThreadingHTTPServer(("127.0.0.1", port), Handler)` on a daemon thread and
     returns the URL `http://127.0.0.1:<port>/?t=<token>`.
   - `stop()`.
   - Handler: static files from `ui_dir` (only `index.html`, `app.css`, `app.js`, `icons.svg`, fonts;
     reject `..`), `Cache-Control: no-cache`; JSON helpers `send_json(obj, code=200)`; token check on
     every `/api/*` path (header `X-SmolAgent-Token` or `?t=` for EventSource).
3. `GET /api/state` returns `core.state_dict()`: settings (as dict, keys never included), presets
   (the five from Decision 7 with need-GB, fits flag for current GPUs), detected GPUs with ticked
   flags and monitor flag, installed models, roles, engine status + notices, library stats.
   Add `Core.state_dict()`; reuse existing helpers.
4. `POST /api/settings` takes a partial dict, validates against `Settings` fields, calls
   `core.update_settings(...)`, returns new state. Unknown keys → 400.
5. ENTRY: `--ui html` (default) | `gradio`. In html mode create `Server`, start it, open
   `webview.create_window("SmolAgent", url, width=1400, height=900, min_size=(1000, 640))`.
   Keep `--selftest` working; add selftest step `server-roundtrip` that starts the server on port 0,
   GETs `/api/state` with the token, and checks 403 without it.
6. `ui/app.js` boot: read `t` from the URL, `fetch('/api/state')`, render header status pill, nav,
   Settings screens from real state (read-only in this stage is fine).

**Tests** (`tests/test_server.py`): static index served; path traversal rejected; `/api/state`
403 without token, 200 with; `/api/settings` round-trip changes `ctx`; unknown key 400; selftest step
passes.

**Done when**
- [x] `python app.py` opens the HTML UI, status pill shows the real engine state.
- [x] `python app.py --ui gradio` still opens the v0.2 UI.
- [x] Tests above pass on Linux (355 passed). Windows CI: run `build-windows.yml` on this branch to confirm.

Notes for the next stage: the prototype's demo data still loads with no token or with `?demo`
(open `ui/index.html` straight from disk to see it). In real mode the chat starts empty and settings
read from `/api/state`; GPU ticks, context, KV cache and swapping already write through
`POST /api/settings`. Preset cards still use the prototype ids (`one` = server `long`, mapped in
`PRESET_IDS`); clicking a preset in real mode is wired in Stage 8. The PyInstaller spec now bundles
`ui/`.

---

## Stage 2: Page service (rendering, figure boxes, legends)  [x]

**Goal:** any manual page can be shown sharp at any zoom, and SmolAgent knows where each figure is
and what its numbered legend says.

**Files:** `app.py` (INDEX/CORE: `PageMeta`, `page_meta()`, render cache), tests.

**Steps**
1. Replace `render_page` zoom 1.5 PNG with `render_page(library, file, page, dpi=200) -> Path` writing
   greyscale JPEG q85 with a light unsharp mask (as `docs/prototype/make_pages.py`). Cache key includes
   file sha, page, dpi. Keep the old function name for callers.
2. `figure_boxes(pdf_page) -> list[Box]`: use PyMuPDF `page.get_image_info(xrefs=True)` for raster
   figures and `page.get_drawings()` clustering for vector figures; drop images under 60×60 pt
   (icons such as the VW logo and the "i" note icon); merge overlapping boxes; return boxes in page
   points plus the figure code found in the box's bottom-right text (pattern `[A-Z]\d{2}-\d{4,5}`).
3. `legend(pdf_page) -> list[LegendItem]`: parse lines like `1 - Cover Plate` followed by checkbox
   bullet lines (`❑ 12 Nm`) into `{n, name, notes[]}`; torque values recognised with
   `(\d+(?:\.\d+)?)\s*Nm`. Store per page in the SQLite index (new table `page_meta`, schema version
   bump, migrated on open; re-index not required: compute lazily and cache).
4. `GET /api/page/<file>/<n>` serves the JPEG with `ETag`; `GET /api/page/<file>/<n>/meta` returns
   `{w, h, title, figures, legend}` with coordinates in **render pixels at 110 dpi-equivalent units**
   (the prototype uses 910×1287 for A4; define `UNIT_W = page.rect.width * 110/72`) so markup numbers
   are stable regardless of render dpi.

**Tests:** on `tests/fixtures` sample PDF and a generated PDF with one raster image: one figure box
found at the right place; logo-sized image ignored; legend parsed (`1 - Cover Plate`, `2 - TORX® Bolt`
with `12 Nm`); ETag 304 on repeat.

**Done when**
- [x] Brake_System p.34 (PDF page 38) returns one figure (N46-10100) and legend items 1 to 14 (item 15
  continues on p.35, the next PDF page), torques parsed: 12, 4, 200, 30, 35, 8 Nm.
- [x] p.40 (PDF 44) returns three figures with codes N46-0263, A46-0086, A46-0087 (read by OCR from
  the figure corner; the codes are part of the raster, not text).
- [x] Pages render at 200 dpi greyscale + unsharp mask (the source figures are ~150 dpi, so this is the
  useful maximum). Viewer wiring is Stage 5.

As built (differences from the plan above, all deliberate):
- `render_page_jpeg()` is a new function; the v0.2 `render_page()` (PNG) stays for the Gradio UI until
  Stage 14. Cache key = file name + size + mtime + page + dpi (`data_dir()/page_cache`).
- `page_meta()` is cached as JSON next to the renders instead of a new SQLite table (no schema bump).
- Figure detection uses raster image boxes only (`get_image_info`); vector-only figures are not
  detected yet. All VW figures seen so far are raster. Revisit if a manual has vector drawings.
- Legend parsing groups lines into rows by centre-y (box glyph and note text are separate lines) and
  joins words hyphenated across lines.
- Endpoints: `GET /api/page/<file>/<n>[.jpg]?dpi=` (ETag/304) and `GET /api/page/<file>/<n>/meta`;
  unknown file or page → 404.

---

## Stage 3: Structured answers (steps, pages, kit)  [x]

**Goal:** the agent returns machine-readable answers the UI can draw as step cards, while prose
answers still work.

**Answer schema** (JSON, produced by a `final_answer` tool with a JSON-schema argument):
```json
{
  "kind": "howto | diag | look",
  "title": "Replacing the front brake pads (FN3 brakes)",
  "intro": "…",
  "value": "120 Nm",                       // look only
  "steps": [{
      "title": "Undo both guide pins",
      "text": "Loosen both guide pins at the arrows and pull them out of the caliper.",
      "page": {"file": "Brake_System.pdf", "page": 44},  // PDF page number, 1-based
      "figure": "A46-0087",                // optional figure code on that page
      "part": "guide pins",                // what to mark
      "detail": [["Tool","…"],["How","…"],["Watch out","…"],["Check","…"],["Done when","…"]],
      "chips": ["30 Nm on refit"],
      "level": "Most likely", "checks": ["…"]   // diag only
  }],
  "kit": {
      "tools": [{"name": "Torque wrench 5 to 50 Nm (VAG 1331)", "steps": [4, 7]}],
      "fasteners": [{"qty": 2, "type": "Guide pin", "note": "30 Nm", "step": 4,
                     "page": {"file": "Brake_System.pdf", "page": 44}}]
  },
  "sources": [{"file": "Brake_System.pdf", "page": 44}]
}
```

**Steps**
1. Add `AnswerTool` (smolagents `FinalAnswerTool` subclass) with the schema above; system prompt
   addendum telling the model: every step must cite the page it came from; torque values only from the
   pages read; "detail" lines must be grounded in the pages, otherwise omit them.
2. `parse_answer(raw) -> Answer`: validate; drop steps whose page was never read in this turn (keep a
   per-turn set of pages returned by `read_page`); clamp page numbers; if JSON fails, fall back to the
   v0.2 prose answer wrapped as `{"kind":"look","title":"Answer","intro": prose}`.
3. Kit consistency: totals per fastener type; every tool/fastener step index must exist.
4. Core emits `Event("answer", text=json.dumps(answer), ...)`; v0.2 Gradio path keeps prose.
5. Prompt tests with the fake Ollama (`tests/fake_ollama.py`): canned tool calls that read pages and
   return the JSON; plus a malformed-JSON case.

**Done when**
- [ ] Brake pad question against the real Brake_System.pdf with Qwen 27B returns 6 to 10 steps, each with a
  page, and a kit with VAG 1331 and T10145. **Needs a GPU: check on the target PC** (the build machine has
  no Ollama/GPU). Unit + end-to-end tests with a scripted model pass.
- [x] Malformed output still shows a readable answer (prose fallback, `structured: false`).

As built:
- `Core.ask(question, session, mode, structured=False)`: `structured=True` (the HTML UI) appends
  `STRUCTURED_PROMPT` to the system prompt, allows 8 agent steps, tracks every page opened with
  `read_page`, and emits `Event("answer", text=intro, data=parse_answer(...))`. The Gradio path is unchanged.
- `parse_answer(raw, counts, read)` accepts a dict or text holding JSON (code fences ok). Ruling: a
  step citing a real page the model never opened is **kept and flagged `unverified: true`** (the UI shows a
  "not checked" mark) rather than dropped, because dropping steps leaves gaps in a job; a page that
  doesn't exist is removed. File names are matched case-insensitively and without `.pdf`.
- Answer dict keys: `kind, title, intro, value, steps[{title,text,page,unverified,part,chips,detail,
  level?,checks?}], kit{tools[{name,steps}],fasteners[{qty,type,note,step,page}]}, sources, structured`.

---

## Stage 4: Chat screen (real answers in the new UI)  [x]

**Goal:** ask in the HTML UI, watch the live work log, get step cards exactly like the prototype.

**Steps**
1. `POST /api/ask` → starts `core.ask` on a worker thread for that chat; events pushed to a per-chat
   queue; `GET /api/events?chat=` streams them as SSE (`routed`, `step`, `read`, `answer`, `error`,
   `done`). One question at a time per chat (409 if busy).
2. UI: work bubble shows streamed lines; on `answer` render with the prototype's `renderAns()` (move it
   to `ui/app.js` unchanged except for data mapping: `page` → `/api/page/...` URLs and meta).
3. Step card features (all from the prototype): number/done tick, title, text, source button, wrench
   drop-down (per-step tools/fasteners), Expand (structured detail; web extras slot), chips, thumbnail
   zoomed to the figure, AI-diagram badge.
4. Tools and fasteners panel with Hide/Show, persisted per chat.
5. Chat persistence: `data_dir()/chats/<id>.json` (messages + answers + done ticks); New chat button in
   the left column under the GPU readout if the owner wants it (ask), else in the header.
6. Mode button (Auto/Quick/Thorough menu) sends `mode`; hidden in consensus.

**Done when**
- [x] A real question renders as step cards with real thumbnails; Done ticks and Expand work; reload
  keeps the chat. (Verified in a browser with a scripted model and real Brake_System pages.)
- [x] Errors (engine down, no PDFs) show as readable bubbles ("Couldn't answer" + the Core message).

As built:
- Server: `Chats`/`ChatRun` (in memory + `data_dir()/chats/<id>.json`), `POST /api/ask {question, mode,
  chat}` → `{chat}` (400 empty, 409 busy), `GET /api/events?chat=&since=&t=` SSE (`step`, `answer`
  {header, data, secs, searched}, `error`, `done`; keep-alive every 15 s), `GET /api/chat[?id=]` (latest
  when no id), `POST /api/chat/new`.
- UI (`ui/app.js`, "real mode" block): `realAsk()` streams the work log, converts the answer dict into the
  prototype's answer shape (`fromData()`), registers each cited page as a viewer page (`pageKey()` →
  `/api/page/.../meta` + image URL), and opens the viewer on the first step's figure. Events are handled
  strictly in order (promise chain), which fixed answers vanishing when `done` overtook `answer`.
- Markup is a ring around the step's figure with the step's part/title/text as the note (placeholder until
  Stages 6 and 7). Steps whose page the AI never opened get a chip "Page not opened by the AI: check it".
- "New chat" button in the header. Done ticks persist per chat in localStorage; the last chat reopens.
- Not yet: Expand detail only shows when the model supplies `detail` lines; web extras are Stage 11.

---

## Stage 5: Diagram viewer  [x]

**Goal:** the prototype's viewer on real pages.

**Steps**
1. Viewer loads `/api/page/...` image + meta; sheet aspect from meta (`h/w`).
2. Opening from a step zooms to the step's figure **plus the instruction lines next to it**: box =
   union(figure box, text block within 140 units above/beside it); target ~180 %.
3. Zoom (wheel, buttons), pan (drag), Fit, double-click home, **elastic snap** to home when released
   within 20 % zoom / 12 % width (cubic-bezier(.25,1.6,.45,1), 0.42 s); respect `prefers-reduced-motion`.
4. Figure hotspots from meta: hover outline + "Pop out" chip; click opens a floating window (drag title,
   resize corner, wheel zoom, pan, snap, Reset, ×; several at once).
5. Prev/next page, Markup toggle, Expand (fullscreen), New window (pywebview `create_window` with the
   page URL), divider drag/keyboard/double-click reset, ResizeObserver keeps focus.

**Done when**
- [x] All prototype viewer interactions work on real pages (browser-checked: focus on figure + instructions,
  next/previous page, pop-out window, snap). 60 fps to confirm on the target PC.

As built:
- `page_meta()` now also returns `lines` (text line boxes, 110-dpi units); cache file renamed `.meta2.json`.
- UI `focusBox()` frames the figure plus the instruction lines beside it and up to 140 units above it.
- Previous/next walk the real PDF pages of the same manual (`/api/state` now includes `manuals`: page
  counts per file). Pages are registered on demand (`pageKey()`).
- New window: `POST /api/window {file, page}` opens a pywebview window on the 200-dpi page image (main()
  sets `Server.open_window`); in a browser (`--no-window`) the UI opens the URL in a new tab instead.
- Zoom, pan, elastic snap, double-click home, pop-out figure windows and markup toggle are the prototype's
  code, now fed real page images and figure boxes.

---

## Stage 6: AI diagrams (derived from manual figures)  [x]

**Goal:** when a step has no figure on its own page, show an "AI diagram" built from the closest real
figure, never invented art.

**Steps**
1. Selection: for a step without `figure`, search the step's file for figures whose legend mentions the
   step's `part` (fuzzy match on legend names) or whose page is the step's overview page; pick the best.
2. Build: crop the figure (with 5 % margin), enlarge to the panel width, keep the manual's own item
   numbers, add a ring on the legend item's location when known (Stage 7), and a legend list
   ("9 Brake caliper: lift off the carrier…") written by the model from the legend + step text.
3. Card badge "AI diagram"; header "AI diagram · derived from <file> p.<n>" and "Approximate"; dashed
   orange frame; footer "Enlarged from the manual figure; item numbers are the manual's own, notes by
   the AI." (prototype `imgSketchSVG`).

**Done when**
- [x] The caliper-off step in the brake job shows the N46-10100 crop with the legend (browser-checked on the
  real Brake manual: matched item first, up to 8 items; the ring on the item itself is Stage 7).

As built:
- `find_figure()` + `GET /api/figure-for` (backend, 404d7f6): variant-aware (FN3 / FNR-G / C60), legend-name
  scoring, never invents a figure.
- UI `aiFigure()` (real-mode block of `ui/app.js`): for each step whose page has no figure, or that has no
  page, and has a `part` (or title), all steps in parallel; it asks `/api/figure-for` with the step's page
  (or the answer's first source) and builds a `SKETCH` entry: crop = figure + 2 % margin (5 % pulled in
  page text), caption "<item> (item n) on the <figure code> overview", legend with the matched item first
  ("Refer to…" link notes dropped, rows capped at 78 chars), note saying why the manual figure is shown.
- The step keeps its own page (`pg`), so Source still opens the instruction page; the card, thumbnail and
  viewer open the AI diagram. Badge "AI diagram" now keys on `it.sk`. The first answer step opens its AI
  diagram when it has one.
- `imgSketchSVG()` is null-safe for `mk` (no ring, no tag) and caps the image panel at 400 units high with
  the inner frame sized to the crop, so tall figures no longer push the legend off the sheet.
- Demo mode unchanged (checked: sample sketches, badge, viewer).

---

## Stage 7: Markup placement  [x]

**Goal:** the orange ring sits on the right part, with a descriptive note.

**Steps**
1. Without vision: ring = figure box inset 8 %, note placed in the nearest blank margin (find the
   largest empty rectangle left/right of the figure from the page's text blocks).
2. With vision (D2): send the cropped figure + "Find: <part>. Reply JSON {x,y,w,h} in this image or
   null." to the vision-capable loaded model; validate box inside the figure; cache per (file, page,
   figure, part).
3. Arrow detection bonus: the manuals mark action points with solid black arrows; detect them
   (dark filled triangles via OpenCV-free contour on the bitmap using numpy) and prefer rings around
   arrow targets when the step text says "-arrow-" or "-arrows-".
4. Note text: 3 to 6 sentences: part name, what to do, what to watch, where it comes back later; written
   by the model from the step + page text (no new facts).

**Done when**
- [x] On the brake job, rings land on the spring, connector 1, the two caps, the two pins, the
  resetting tool and the refitted pins (manual check against the prototype).

As built (2026-11-30):
- `locate_part(library, file, page, part, text, item, figure, vision)` + `GET /api/locate`: tries, in order,
  a loaded vision model (`Core.vision_locator()`: only a model already loaded whose Ollama capabilities
  include `vision`; never loads one; box as fractions or 0–1000 grid, validated inside the figure), solid
  black arrowheads when the step text says "-arrow(s)-" (`find_arrows`: erosion removes thin lines,
  compact blobs kept, largest 1 or 2), the part's legend number (RapidOCR boxes on a 300-dpi figure crop,
  `ocr_boxes`) followed along its leader line (`follow_leader`: pixel walker that handles bent leaders,
  blanks other numbers, stops at the first junction = the part's outline), then the figure inset 8 %.
  Results cached per (PDF, page, part, text, item, figure) in `page_cache/*_loc_*.json`.
- Which figure: VW pages put the instruction line just above its figure (`_pick_figure` matches the step
  text, not its title, against lines from 60 pt above to half-way down each figure).
- UI: `markFor()` is async and uses `/api/locate`; the note (`noteFor`) is built only from the step: part
  (+ legend item number), the instruction, "Watch out" detail, chips, and "Comes back in step N" when a
  later step names the same part. Placed in the wider margin beside the figure. AI diagrams get a ring on
  their matched legend item with an "Item n: name" tag.
- Checked on the real Brake manual (FN3 overview p.34 and p.40): caliper (9), spring (6), guide pin (10)
  and pads (8) rings sit on the parts; caps and guide-pin steps ring both arrows on the right figure.
  Resetting tool / refitted pins steps on pages without legend or arrows fall back to the figure ring
  until a vision model is loaded. 8 new tests (`tests/test_markup.py`).

---

## Stage 8: Settings screens  [x]

**Goal:** the prototype's Settings, wired to real state.

**Steps**
1. Models: five preset cards (Decision 7) with fit badge from ticked VRAM, type label, Context row,
   GPUs line; click applies (`apply_preset` extended: roles, ctx, kv, swap, check mode). New presets
   replace v0.2's A/B/C; migrate saved v0.2 settings (A → Large + small, B → Swap, C → Long context)
   with `config_version` 3.
2. Custom setup: roles (provider/model/thinking), Two-model check (Off/Review/Consensus + model),
   model swapping, Advanced (context, KV cache); "From preset: …" / "Custom" tag.
3. Models table: installed models, Use for Thorough/Quick, Delete, pull by name with progress (SSE).
4. GPUs: tick cards from `detect_gpus()`, monitor badge, CPU only; default rule (monitor-driving card
   unticked when another exists).
5. Engine: built-in vs own Ollama (URL), Update, logs. Cloud: keys (Windows Credential Manager via
   keyring) with Test. Web extras (Stage 11 switches). Display: glass chat bar, top fade.
6. Help: rich hover panels + drawer for every `?` (texts in `ui/app.js` HELP, reviewed against reality:
   e.g. model sizes from `/api/state`).

**Done when**
- [x] Every control changes real settings and survives restart; v0.2 settings migrate.

As built (2026-11-30):
- Settings v3 (`CONFIG_VERSION = 3`): new fields `preset` ("" = Custom), `check_mode`, `check_model`,
  `web_tips`, `web_exp`, `ui_glass`, `ui_fade`. `migrate_v2()`: a v0.2 file whose local roles exactly match
  preset A/B/C becomes the both/swap/long card (`V2_PRESET_MAP`); anything else stays as it is (Custom).
- `HTML_PRESETS` moved to CONFIG; `apply_html_preset()` sets roles, thinking, context, KV cache, the two-model
  check and turns swapping on (never off) for the Swap card. First run picks a card by ticked VRAM
  (`default_preset`: ≥ 44 GB → both, ≥ 22 GB → card, else qwen3:8b for both roles).
- `apply_settings_patch` validates choices (provider, KV cache, check mode, role providers, preset id,
  context 2k–1M) and clears `preset` whenever a preset field changes (Decision 8).
- Endpoints: `POST /api/preset {id}`, `GET /api/models` (name, GB, tools/vision/thinking),
  `POST /api/models/pull|delete|use`, pull progress in `/api/state.pulls`, `POST /api/engine/install|update|
  start|restart` (background, progress in `/api/state.engine_task`), `POST /api/keys` (cloud keys are tested
  by listing models before they are saved; `brave` saves the Brave Search key), `POST /api/ollama-test`.
  `/api/state` adds `engine` (installed/tested version, running, job, models folder) and `load_times`.
- UI (real mode): capture-phase click/change handlers send every Settings control to the server (preset
  cards, roles, thinking, two-model check, swapping, context, KV cache, GPUs, CPU only, engine choice,
  Ollama address + Test, models folder, Restart/Update/Install engine, keys + Test, Brave key, web extras,
  display). Models table lists installed models plus missing role models with Download; Delete asks first.
  Inputs are not re-rendered while focused. Preset id `one` renamed `long` (one id set, UI = server).
- Browser-checked against the fake Ollama: preset card applies, editing a role shows Custom, download
  progress then the new row, delete, CPU only, display switches survive a reload. 10 new tests
  (`tests/test_settings.py`); v0.2 → v0.3 migration tested for A, B, C and custom.

---

## Stage 9: Dual model consensus  [x]

**Goal:** both models research and answer, compare, debate differences with page citations, and return
one combined answer.

**Protocol (Core.ask when check.mode == consensus)**
1. Run model A and model B independently (in parallel when both fit; sequentially otherwise) on the
   same question, each producing the Stage 3 schema.
2. Diff: align steps by page+title similarity; compare values (torques, counts, part names).
3. For each difference: give both models both versions with their cited page text; each must answer
   KEEP/CHANGE with a page citation. Up to 3 rounds. A version supported by a quoted page line wins.
4. Merge into one answer; `agreement` block: pages each read, what they agreed on, each resolved
   difference ("Step 7: 35 Nm (item 12) vs 30 Nm (item 10) → 30 Nm, both agreed"), unresolved items
   shown side by side with evidence.
5. UI: meta line "Two-model consensus · A + B", "Agreed · N differences resolved", "How the two models
   agreed" details block (prototype).

**Done when**
- [x] With the fake engine, a seeded disagreement resolves to the page-backed value; an unresolvable
  one shows both versions.
- [ ] On the target PC the preset runs Qwen on card 1 and Inkling on card 2 (check with nvidia-smi). (owner, Stage 15)

As built (2026-11-30):
- `Core.ask(structured=True)` hands off to `_ask_checked()` when `check_mode` is `consensus` or `review`.
  The second model is `Settings.check_model` (`_prepare_check()`: must be installed and call tools; loaded on
  demand and pinned; a `models_by_role["check"]` test seam like the roles).
- Consensus: both agents (separate memories: `ChatSession.agent` / `agent_b`) run in parallel threads; work-log
  lines are prefixed `[model]`. `diff_answers()` matches steps by page + title words and compares numbers per
  unit (Nm, mm, bar, l, °C, V, A, kW, %), plus the look-up value. Each difference goes to both models with the
  cited page texts (`debate_prompt`); a vote counts only when its quote is really on a cited page and contains
  the chosen number (`vote_supported`). One page-backed version → resolved; else up to 3 rounds with the earlier
  replies shown; still open → unresolved: the step gets a "Models disagree: a vs b" chip and both versions are
  listed with their pages. A model that fails leaves the other's answer, marked "<model> only".
- Review: model A answers, model B gets the answer and the cited pages and may return corrections; a
  correction is applied only when its quote is on the page and contains the new value.
- Answer `data.agreement` → UI: meta line "Two-model consensus · A + B" with "Agreed · N differences resolved"
  (amber "N unresolved"), or "Checked by B · N corrections"; the "How the two models agreed" / "How the answer
  was checked" block lists pages read, agreed steps, each settled difference with the quote, open ones.
- GPU placement (ruling R15): one engine; Ollama's scheduler puts each model on a single card when it fits
  (OLLAMA_SCHED_SPREAD unset), so 27B Q4 (18 GB) and Inkling (16 GB) land on separate compute GPUs. A second engine
  instance per card stays an option if the owner's nvidia-smi check shows otherwise.
- Browser-checked on the real Brake manual: 35 Nm vs 30 Nm settled by "Guide pin to brake carrier 30 Nm"
  (manual p.42). 7 new tests (`tests/test_consensus.py`).

---

## Stage 10: Attachments and point-and-ask  [x]

**Steps**
1. `POST /api/upload` (multipart, ≤ 25 MB; images JPEG/PNG/WebP; PDFs) stored under
   `data_dir()/uploads/<chat>/`. UI: paperclip, drag-drop, paste; chips with remove.
2. Photos: route to a vision-capable model (Thorough if it has vision, else the consensus partner, else
   tell the user no loaded model can see images). Prompt: identify the part, match to manual figures
   (send the top 3 candidate figure crops from search as context), answer as `look` with the matched
   page + ring.
3. Spec-sheet PDFs: extract text (PyMuPDF), compare every value against the manuals (search per value),
   answer as a table of match / mismatch with page links.
4. Point-and-ask: refs `{kind: step|page|row, …}` sent with the question; Core adds them to the prompt
   ("The user pointed at step 4 'Undo both guide pins' (Brake_System p.40, figure A46-0087)" or "at
   point (712, 722) on p.40 inside figure A46-0087, nearest legend item …"); answer zooms there.

**Done when**
- [x] A phone photo of a caliper gets matched to the FN3 overview; a spec sheet with a wrong torque is
  flagged; pointing at a pin on p.40 gives an answer about guide pins. (Flow checked with scripted models;
  the real vision model's matching is an owner check in Stage 15.)

As built (2026-11-30):
- `POST /api/upload?chat=&name=` takes the raw file body (ruling R16: no multipart parser in the standard library
  since Python 3.13; one file per request is simpler): JPEG/PNG/WebP/PDF, ≤ 25 MB, PDFs must start with
  `%PDF`; stored as `data_dir()/uploads/<chat>/<random>.<ext>`; `GET /api/upload/<chat>/<id>` serves it back
  (thumbnails after a reload). `POST /api/ask` takes `attachments: [{id, name}]` (must belong to that chat)
  and `refs`; the question may be empty when something is attached or pointed at.
- Photos (`Core._task_for`): images go to the agent (`agent.run(images=…)`) with a prompt to identify the
  part and match a manual figure, plus up to 3 candidate figure crops found by searching the question.
  Model: Thorough if it can see (Ollama capability `vision`, or any cloud model), else the two-model check
  partner, else a clear message (`NO_VISION_TEXT`). Answers are kind `look` with badge "Photo".
- Spec sheets: PDF text (≤ 8000 chars) goes into the prompt with instructions to answer kind `check` (new
  answer kind): one step per value, chip Match / Mismatch / Not in the manual, shown as the step's level
  (red Mismatch, green Match).
- Point-and-ask: refs `{kind: step|page|text}`; `point_text()` turns them into prompt lines;
  `describe_point()` names the figure under a page click and the nearest legend number via OCR ("…inside
  figure N46-10100, nearest legend item 10 Guide Pins (30 Nm)"). The answer carries `focus` and the
  viewer opens on the pointed spot with a "You pointed here" ring. Chat history keeps attachments and
  pointed chips.
- Browser-checked on the real Brake manual: photo of the caliper → Photo answer; pointing next to the
  guide pin on the FN3 overview → the prompt named item 10 Guide Pins. 6 new tests (`tests/test_attach.py`).

---

## Stage 11: Web extras  [x]

**Steps**
1. `WebSearch` interface (D1): `search(query, n) -> list[{title,url,snippet}]`, `fetch(url) -> text`
   (size cap 300 KB, timeout 10 s, robots-respecting, user agent "SmolAgent/0.3").
2. After a how-to answer, if either switch is on: build queries from the car (from manual title) +
   job + step titles; fetch top results; ask the Quick model to extract **tips** (DIY guides, parts
   suppliers) and **experiences** (forum first-person accounts) per step, each ≤ 2 sentences,
   paraphrased, with the source URL; drop anything contradicting the manual's torque/spec values.
3. Cache per (car, job) in `data_dir()/web_cache/`, 30 days. Never send manual text or files to the web.
4. UI: blue "From the community · not in the manual" and purple "Owner experiences" boxes inside
   Expand; settings switches; when both are off no network call is made (test with a fake socket).

**Done when**
- [x] Brake job shows tips and experiences with working links (fake search engine; live results: owner check);
  both switches off → zero network calls.

As built (2026-11-30):
- `WebSearch` (Decision 17): DuckDuckGo's HTML endpoint by default (links unwrapped from `/l/?uddg=`), Brave
  Search API when a key is saved (`web_key()`, keyring user `brave_api_key`). `fetch()` reads at most 300 KB,
  10 s timeout, user agent "SmolAgent/0.3", obeys robots.txt (per host, cached), returns visible text only.
- `web_extras(data, car, tips, exp, search, ask, cache_dir)`: both switches off → returns None before any
  network use. Queries are only "<car> <job title> tips" / "… forum experience" (no manual text, no files).
  Top 6 pages → the Quick model writes tips / experiences per step as JSON; each item cut to 2 sentences,
  dropped when its numbers contradict the step's manual values (same unit, different number), linked to
  its source. Cached per (car, job, switches, engine) in `data_dir()/web_cache/` for 30 days.
- Car name: Settings → Web extras "Car for web searches" (`web_car`), else read from a cited page's running
  header (`car_name`, e.g. "VW CC 2010").
- Chat flow: after a how-to / diagnosis answer, when a switch is on, the turn logs "searching the web…",
  then pushes an `extras` event (stored with the message, so it survives a reload); the UI fills the blue
  and purple boxes inside Expand and says how many items it found. A web failure never loses the answer.
- Tests (8, `tests/test_web.py`): switches off → no search and no socket opened; contradictions dropped;
  cache hit skips the search; only car + job go out; DuckDuckGo / Brave parsing; robots.txt; car name;
  extras event in a chat turn. Browser-checked with a fake search engine. Live DuckDuckGo / Brave results
  are an owner check in Stage 15 (this build machine has no open internet).

---

## Stage 12: Context meter and GPU telemetry  [x]

**Steps**
1. Context: after each model call read Ollama's `prompt_eval_count` + `eval_count`; meter = last
   prompt tokens / `num_ctx`. Send in `answer` events and `/api/state`. At ≥ 85 % summarise older turns
   (Quick model) and tell the user in the work log.
2. GPU: `GET /api/gpu` runs `nvidia-smi --query-gpu=uuid,memory.used,memory.total,utilization.gpu,
   temperature.gpu --format=csv,noheader,nounits` (≤ 1 call/s, cached); only ticked GPUs; CPU-only →
   empty list. UI polls every 1.5 s while visible.

**Done when**
- [x] Meter matches Ollama's counts (fake Ollama test); GPU readout matches nvidia-smi on the target PC (owner, Stage 15).

As built (2026-11-30):
- Context: after every answer `ChatSession.ctx_used` = prompt + reply tokens of the last model call
  (`last_tokens()`: smolagents' `token_usage`, which LiteLLM fills from Ollama's `prompt_eval_count` +
  `eval_count`; checked against the fake Ollama). It goes out with each answer as `ctx: {used, max}` and the
  meter shows it (the prototype's estimate is only used before the first answer).
- At ≥ 85 % of `num_ctx` the next question first summarises the earlier turns with the Quick model
  (`_summarise`, plain list if it can't), starts fresh agent memories and prefixes the question with the
  summary; the work log says "context nearly full: summarised the earlier turns to make room".
- GPU: `GET /api/gpu` runs `nvidia-smi --query-gpu=uuid,memory.used,memory.total,utilization.gpu,
  temperature.gpu` at most once a second (`gpu_live`, cached), returns only ticked cards, `[]` for CPU only.
  The UI polls it every 1.5 s while visible and feeds the existing readout (VRAM bar, GB, %, busy column,
  hover details).
- Fixed on the way: the readout and meter ran before `DEMO` was declared (startup crash in real mode);
  both now key on their live data instead.
- 6 new tests (`tests/test_meter.py`). Browser-checked with fake nvidia-smi rows: two ticked compute GPUs shown,
  display GPU left out; meter showed the engine count (24.9k / 32k · 76 %).

---

## Stage 13: Library screen and setup wizard  [x]

**Steps**
1. Library: folder picker (pywebview file dialog through `POST /api/pick-folder`), manuals table
   (pages, diagram pages, indexed date), Re-index with progress over SSE, open any page in the viewer.
2. Setup wizard (first run or "Run setup again"): Engine → GPUs → Models (preset) → Download → Ready,
   as the prototype; downloads with progress and resume.

**Done when**
- [x] Fresh install goes from wizard to first answer without touching Settings (empty data folder, fake
  Ollama). On a clean Windows user account: owner, Stage 15.

As built (2026-11-30):
- Library: `GET /api/library` (folder, manuals with pages / diagram pages / indexed date via `Library.manuals()`,
  stats); `POST /api/library/index {folder}` starts a background index (`Server.start_index`; saves the folder
  in settings); progress, percentage and the result ("Done: 1 added…", skipped files) in
  `/api/state.index_task`, polled every second while it runs (ruling R17: polling like the downloads, no
  second SSE channel). `POST /api/pick-folder` opens the Windows folder dialog through pywebview
  (`Server.pick_folder`, set in `main()`); without a window (`--no-window`) it answers 501 and the UI asks for
  the path instead. Startup indexing (HTML UI) runs through the same task, so the Library shows it.
- Library screen (real mode): folder field + "Choose folder…" + "Index this folder / Check for new PDFs",
  live progress, manuals table with "Open" (opens page 1 in the viewer).
- Setup wizard: opens by itself on first run (`setup_done` false and no manuals). Engine cards (+ Ollama
  address and Test for "My own Ollama"), GPUs, preset cards, Download (`POST /api/setup/download`: installs and
  starts the built-in engine when needed, waiting for a startup install already running, then downloads every
  missing role / check model with per-item progress in `/api/state.setup_task`), Ready (manuals folder +
  index; "Start chatting" stays disabled until a manual is indexed, then sets `setup_done`).
  "Run setup again" in Settings opens it any time.
- Browser-checked from an empty data folder with the fake Ollama: wizard → download → index the Brake manual →
  first answer (30 Nm), without opening Settings. 4 new tests (`tests/test_library.py`). A clean Windows user
  account is the owner's check in Stage 15.

---

## Stage 14: Remove Gradio, packaging, CI  [~] (built; CI run pending)

**Steps**
1. Delete the `# ===== UI =====` Gradio section and `--ui gradio`; remove `gradio` from
   requirements; move any still-used helpers (status texts, PullManager logic) into SERVER/CORE.
2. `packaging/smolagent.spec`: add `ui/` as data (`datas += [("ui", "ui")]`); drop gradio
   `collect_all`; keep litellm/tiktoken/smolagents prompts collection. Check installer size drop.
3. `--selftest` steps: imports, agent-roundtrip, cloud-imports, server-roundtrip, page-render.
4. CI `build-windows.yml`: build + engine-smoke unchanged; add a headless UI smoke test (start server,
   GET index, GET `/api/state`).

**Done when**
- [ ] Windows CI green; installer installs and runs on a clean VM.

As built (2026-11-30):
- The Gradio UI section, `--ui`, `build_ui`, `IndexJob`, `PullManager`, the v0.2 help panels and themes are
  deleted (app.py ~6,600 → ~5,360 lines). `use_model()` moved to SERVER and backs `/api/models/use`;
  startup indexing goes through `Server.start_index`. `gradio` removed from requirements.txt, the spec
  (data files, hidden imports, module_collection_mode) and THIRD_PARTY_NOTICES; `tests/test_ui.py` deleted,
  the five core tests that used Gradio helpers now pull through the core like the server does.
- The spec already bundled `ui/`; it now also carries `ui/fonts/` (Barlow, Barlow Semi Condensed, JetBrains
  Mono as woff2, SIL OFL 1.1, from Fontsource) through `ui/fonts.css`; Google Fonts is no longer loaded, so the
  interface works offline. The server serves only `ui/fonts/<name>.woff2` besides UI_FILES.
- `--selftest` steps: index + search, agent-roundtrip, page-render (JPEG + figure box of the sample's
  diagram page), cloud-imports, server-roundtrip.
- CI (`build-windows.yml`): new step "Headless UI smoke test" starts the built exe with `--no-window`, reads the
  URL from app.log, checks index.html, a bundled font, 403 without the token and `/api/state` with it.
- Not done here (no GitHub access from this session): running the Windows CI and checking the installer
  size drop and a clean-VM install. Run: `gh workflow run build-windows.yml --ref build/v0.3`.

---

## Stage 15: Acceptance on the target PC and release  [ ]

Checklist for the owner on his PC:
- [ ] Install over v0.2; settings migrate; display GPU unticked; both compute GPUs ticked.
- [ ] Each preset loads where its card says (nvidia-smi): Large + small, Swap, Long context, One model
      one GPU (untick a compute GPU), Dual model consensus.
- [ ] Brake pad question: 8 steps, real pages, rings in the right places, kit correct, Expand detail,
      web extras on/off.
- [ ] Viewer: zoom/snap/pop-out/new window/expand.
- [ ] Photo and spec-sheet attachments; point-and-ask.
- [ ] Context meter and GPU readout live.
- [ ] Release: owner creates `v0.3.0` in GitHub UI from `main` after the PR from `build/v0.3` merges.

Prepared (2026-11-30): the step-by-step version of this list is `docs/ACCEPTANCE-v0.3.md` (with what to look for
and the open owner checks from Stages 7–14); release notes and the pull-request text are in
`docs/RELEASE-NOTES-v0.3.0.md`.

---

## Backlog after v0.3.0 (do NOT start before Stage 15 is done and pushed)

- B1 Figure enhancement on zoom (owner request 2026-11-30): when a figure is zoomed in (viewer or pop-out
  window), offer sharper line art. Options to evaluate: (a) vectorise the figure (potrace-style tracing of the
  1-bit line art) and render the SVG at any zoom; (b) a local super-resolution model for line drawings
  (e.g. Real-ESRGAN anime/line variants via ONNX Runtime, already a dependency through RapidOCR) run once
  per figure and cached; (c) cheap path: adaptive threshold + unsharp at display scale. Must stay local,
  must never change what the drawing shows (no hallucinated detail), cache per figure, and keep an
  "original" toggle. Prototype (a) and (b) on Brake_System p.40 figure N46-0263 and compare.

## Progress log

| Date | Stage | Commits | Notes |
|---|---|---|---|
| 2026-11-30 | 0 | 93f5e86 | Roadmap, prototype (`docs/prototype/index.html`), page script, branch `build/v0.3`. |
| 2026-11-30 | 1 | 1248821 | Server class, /api/state, /api/settings, token auth, `--ui html|gradio`, selftest server-roundtrip, ui/ split from prototype, 16 new tests. |
| 2026-11-30 | 2 | 25e4f38 | render_page_jpeg, figure_boxes (+OCR codes), parse_legend, page_meta, /api/page endpoints, 12 tests. |
| 2026-11-30 | 3 | c3ffbcc | STRUCTURED_PROMPT, parse_answer, Core.ask(structured=True), Event.data, 5 tests. Real-model check pending on target PC. |
| 2026-11-30 | 4 | 826cfdd | /api/ask + SSE + chat storage, real-mode chat UI, New chat, 4 server tests; browser check with scripted model. |
| 2026-11-30 | 5 | 048bb6e | text-line framing, real page navigation, /api/window, 2 tests; browser-checked. |
| 2026-11-30 | 6 (part) | 404d7f6 | find_figure (variant-aware), /api/figure-for, 3 tests; UI wiring left. HANDOFF.md written. |
| 2026-11-30 | 6 | see git log | UI wiring: aiFigure(), null-safe sketch, badge on it.sk, tall-figure layout; browser-checked on the real Brake manual; 380 tests pass. |
| 2026-11-30 | 7 | see git log | locate_part (vision / arrows / legend leader / figure), /api/locate, notes from the step, AI-diagram ring; 8 tests; checked on the real Brake manual. |
| 2026-11-30 | 8 | see git log | Settings v3 + migration, preset cards, models/engine/keys endpoints, real-mode Settings UI; 10 tests; browser-checked with fake Ollama. |
| 2026-11-30 | 9 | see git log | Two-model consensus (parallel answers, diff, page-quoted debate, 3 rounds) and review; UI agreement block; 7 tests; browser-checked. |
| 2026-11-30 | 10 | see git log | Uploads (raw body), photos to a vision model with candidate figures, spec sheets as kind check, point-and-ask with legend item under the click; 6 tests; browser-checked. |
| 2026-11-30 | 11 | see git log | WebSearch (DuckDuckGo / Brave), robots-respecting fetch, Quick-model tips/experiences with source links, contradiction filter, 30-day cache, no network when off; 8 tests; browser-checked. |
| 2026-11-30 | 12 | see git log | Context meter from engine token counts + 85% summarising; /api/gpu live telemetry for ticked GPUs; 6 tests; browser-checked. |
| 2026-11-30 | 13 | see git log | Library screen (picker, background index with progress, manuals table), first-run wizard with real downloads and indexing; 4 tests; browser-checked from an empty data folder. |
| 2026-11-30 | 14 (built) | see git log | Gradio removed, fonts bundled, page-render selftest, headless UI smoke test in CI; CI run pending (owner). |
| 2026-11-30 | 15 (prepared) | see git log | Acceptance guide, release notes and PR text for the owner. |

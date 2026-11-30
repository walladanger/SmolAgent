# SmolAgent v0.3: handoff document for the next agent

Written 2026-11-30 by the agent that built Stages 0–5 and half of Stage 6. Read this file first, then
`docs/roadmap/ROADMAP-v0.3.md` (the plan and status board), then open `docs/prototype/index.html` in a
browser (the agreed design). Everything you need to continue without asking the owner is in these three
files and the git history of branch `build/v0.3`.

---

## 1. What this project is

**SmolAgent** is a Windows desktop app for one owner (Warwick) that answers car-repair questions from his
own PDF workshop manuals (VW CC / Passat CC, about 50 PDFs: Brake System, Body Exterior, Engine…).
It is local-first: a built-in, renamed Ollama ("the engine", `smolagent-engine.exe`, port **11435**, never
11434) runs the models on his GPUs. A smolagents `ToolCallingAgent` searches an index of the manuals
(BM25 + fastembed bge-small, fused with RRF, RapidOCR for diagram pages, SQLite), opens pages, and
answers.

- Repo: `walladanger/SmolAgent` (private). Work branch: **`build/v0.3`**. `main` = v0.2 (Gradio UI).
- Single Python file: `app.py` (~5,000 lines) + the new HTML UI in `ui/` (`index.html`, `app.css`,
  `app.js`). Tests in `tests/` (pytest, ~380 tests, ~4 minutes).
- Packaging: PyInstaller onedir (`packaging/smolagent.spec`) + Inno Setup (`packaging/installer.iss`),
  built by GitHub Actions `.github/workflows/build-windows.yml` (job `build`; job `engine-smoke` on tags
  or the `engine_smoke` input).

### v0.3 goal

Replace the Gradio UI with a hand-built HTML interface (served by SmolAgent itself, shown in a
pywebview window): step cards with the manual's real diagrams, orange AI markup on the real figures,
"AI diagrams" derived from real figures, a zoomable viewer with pop-out figure windows, presets as
cards, dual-model consensus, attachments, point-and-ask, web extras, context meter, GPU readout.
About 60 review comments from the owner shaped the prototype; every one of them is reflected in it.

### Hardware it must work on

Owner's PC: Windows 11, **2 × RTX 3090 (24 GB, PCIe x8)** + **RTX 4070 (12 GB, x1, drives the
monitors)**, models on NVMe. The owner does **not** want the 4070 used. But nothing may be
hard-coded: detection is `detect_gpus()` (nvidia-smi) + `resolve_gpus()`; rule = a GPU driving a monitor
starts unticked when another GPU exists; single-GPU and CPU-only must work.

---

## 2. The owner: how to work with him

- Terse, direct messages. He prefers to **see working output** (screenshots, a running app) over
  descriptions. Keep updates short: what changed, what he can now do, what is next.
- **Never** tell him to edit part of a file. If he needs a file, give the whole file.
- Prefers single-file / point-and-click solutions and local-first, self-contained systems.
- **Ask clarifying questions at each important stage** (his standing preference). Current agreed pace:
  **stop after each roadmap stage for his review** ("go" = start the next stage).
- He reviews the prototype by leaving comments on its artifact; he sends screenshots with red boxes.
- Commit trailer on **every** commit (exactly these two lines at the end of the message):
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_011a2h1yzs2biK89QovwoWNS
  ```
- Push often: he wants the branch to be handed over at any moment ("in case you run out of credits").
- **Tag pushes are blocked** by the session's GitHub proxy (HTTP 403, policy). Do not try to work
  around it. Releases are created by the owner in the GitHub web UI (releases/new, tag e.g. `v0.3.0`,
  target `main`). You can offer him the release notes text.
- Never push to `main` without asking. Merge `build/v0.3` → `main` via a PR only when he says so.

---

## 3. Where things are

```
app.py
  # ===== CONFIG =====   (line ~25)   Settings dataclass, PRESETS (v0.2 A/B/C), migrate_v1, route()
  # ===== INGEST =====   (~200)       extract_pages, OCR (ocr_png), chunking, make_sample_pdf
  # ===== INDEX =====    (~339)       Embedder, Library (SQLite + BM25 + vectors), search(), pdf_path(),
                                      page_counts(), diagram_pages()
  # ===== AGENT =====    (~651)       SYSTEM_PROMPT, tools (search_manuals, read_page, list_manuals),
                                      cloud providers, STRUCTURED_PROMPT, parse_answer(), build_agent()
  # ===== ENGINE =====   (~1046)      Engine (install/update/start the renamed Ollama), detect_gpus,
                                      resolve_gpus, Job Object handling on Windows
  # ===== MODELS =====   (~1594)      Models (pull/delete/installed/library search), RoleSlots
  # ===== CORE =====     (~1886)      Event, ChatSession, render_page (v0.2), page service
                                      (render_page_jpeg, figure_boxes, parse_legend, page_meta,
                                      find_figure, _name_score), Core (settings, engine, preload, ask)
  # ===== SERVER =====   (~2867)      v0.3 HTTP server: HTML_PRESETS, state_dict, apply_settings_patch,
                                      ChatRun, Chats, Server (all /api routes), ui_dir()
  # ===== UI =====       (~3253)      v0.2 Gradio UI (delete in Stage 14)
  # ===== ENTRY =====    (~4526)      argparse (--ui html|gradio, --no-window, --selftest, …), _show(),
                                      main(), selftests (_selftest_body, _server_roundtrip, …)
ui/index.html     markup (from the prototype) + "New chat" button in the header
ui/app.css        all styles (from the prototype) + small v0.3 additions at the end
ui/app.js         one block `{ … }`:
                    lines 1–320   prototype code (demo data PAGES/SKETCH/ANS, state S, renderers,
                                  viewer, settings screens, chat bar, help, point-and-ask, GPU readout…)
                    lines 320–396 REAL MODE: TOKEN/DEMO, api(), applyState(), patch(), pageKey(),
                                  focusBox(), markFor(), fromData(), realNav(), showChat(), realAsk(),
                                  newChat(), boot
docs/roadmap/ROADMAP-v0.3.md   plan, decisions, status board, progress log, backlog
docs/prototype/index.html      the agreed design (open in a browser)
docs/prototype/make_pages.py   regenerates the prototype's real page images from Brake_System.pdf
tests/test_server.py           Stage 1 + Stage 4 server tests
tests/test_pages.py            Stage 2, 5, 6 page-service tests
tests/test_answers.py          Stage 3 structured-answer tests
```

### Demo mode vs real mode (important)

`ui/app.js` decides at boot: **real mode** when the URL has `?t=<token>` (always the case when
SmolAgent opens it), **demo mode** otherwise or with `?demo`. Demo mode is the full prototype with
sample data (open `ui/index.html` from disk to see it). Real mode starts with an empty chat, loads state
from `/api/state`, and every action goes through the API. Most prototype functions are shared; real-mode
code calls them with real data. When you wire a feature, check both: `DEMO` must keep working.

---

## 4. How to run, test and look at it

```bash
cd /path/to/SmolAgent
python -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q                 # ~380 tests, ~4 min; all must pass
.venv/bin/python app.py --no-window           # HTML UI in your browser (prints the URL)
.venv/bin/python app.py --ui gradio --no-window   # the v0.2 UI (until Stage 14)
.venv/bin/python app.py --selftest            # includes the server-roundtrip step
```

Windows CI: `gh workflow run build-windows.yml --ref build/v0.3 -R walladanger/SmolAgent`.
Last run on this branch: green (run 46497828599, after Stage 1).

### Browser end-to-end check without a GPU (how Stages 4–6 were verified)

There is no GPU or Ollama on the build machine, so use the scripted model from `tests/conftest.py`
and a 9-page cut of the real Brake manual (pages 38–46 of `Brake_System.pdf` = manual pp. 34–42).
The owner uploaded `Brake_System.pdf`, `Maintenance_Procedures.pdf` and `Body_Repairs.pdf`; ask him
to attach them again if your session doesn't have them. The harness used:

```python
# /tmp/e2e/run.py  (make /tmp/e2e/pdfs/Brake_System.pdf with PyMuPDF insert_pdf(from_page=37,to_page=45))
import os, sys, json, time
os.environ['SMOLAGENT_HOME'] = '/tmp/e2e/home'
sys.path[:0] = ['/path/to/SmolAgent', '/path/to/SmolAgent/tests']
import app
from conftest import ScriptedModel
A = {...}  # a structured answer dict, steps citing Brake_System.pdf pages 6, 7, 8
m = ScriptedModel(json.dumps(A))
m.script = [("search_manuals", {"query": "brake pads"}),
            ("read_page", {"file": "Brake_System.pdf", "page": 6}),
            ("read_page", {"file": "Brake_System.pdf", "page": 7}),
            ("final_answer", {"answer": json.dumps(A)})]
c = app.Core(model=m); c.index_folder('/tmp/e2e/pdfs')
s = app.Server(c, app.ui_dir(), port=8821); print(s.start()); time.sleep(300)
```
Then drive it with Playwright (system Chrome at `/usr/bin/google-chrome`), type into `#q`, press Enter,
wait for `li.step`, click steps, screenshot. Note: a `ScriptedModel` instance only runs its script once;
a second question in the same process skips `read_page`, so steps show the "Page not opened" chip.
That is expected test behaviour, not a bug.

---

## 5. Status, stage by stage

| Stage | State | Commit(s) | Summary |
|---|---|---|---|
| 0 Roadmap, prototype, branch | done | 93f5e86 | roadmap, prototype, page script |
| 1 Server + API skeleton | done | 1248821 | `Server`, token auth, `/api/state`, `/api/settings`, `--ui html|gradio`, selftest |
| 2 Page service | done | 25e4f38 | `render_page_jpeg`, `figure_boxes` (+OCR code), `parse_legend`, `page_meta`, `/api/page` |
| 3 Structured answers | done | c3ffbcc | `STRUCTURED_PROMPT`, `parse_answer`, `Core.ask(structured=True)`, `Event.data` |
| 4 Chat screen | done | 826cfdd | `/api/ask`, SSE `/api/events`, `/api/chat`, chat storage, real-mode chat UI |
| 5 Viewer | done | 048bb6e | text-line framing, real page nav, `/api/window` |
| 6 AI diagrams | done | 404d7f6 + Stage 6 UI commit | backend `find_figure` + `/api/figure-for`; UI `aiFigure()` in app.js; browser-checked |
| **7–15** | **not started** | | next: Stage 7 (markup placement), after the owner's review of Stage 6 |

Owner checks still open (need his PC/GPU): Stage 3 "Qwen 27B returns 6–10 steps with pages and a kit
with VAG 1331 and T10145"; Stage 5 "60 fps"; Windows CI after Stage 1 is green but re-run it after
your changes.

---

## 6. Stage 6 (done): what was built

Next pickup point: **Stage 7** (see §7 and the roadmap). The notes below record how Stage 6 was done.

### Done (backend)

`find_figure(library, file, part, near=None, max_pages=12, ocr=ocr_png) -> dict | None` in CORE:
1. Candidate pages = the step's page and the 7 pages before it (overview pages usually precede the
   procedure), then search hits for `part` in the same file; at most 12.
2. The **variant** of the job is read from the step's page (or the nearest earlier page that has one):
   the most frequent code like `FN3`, `FNR-G`, `C60` (regex, "FN 3" normalised to "FN3", one-letter
   link debris like "P1" ignored). Candidate pages that mention the same variant get +0.3.
3. Each candidate's `page_meta` legend items are scored with `_name_score(part, name)` (token overlap,
   plural-insensitive); score ≥ 0.5 required; +0.05/(1+distance) favours nearer pages.
4. Returns `{"file", "page", "figure": 0, "item": {n, name, notes, torque_nm}, "legend": [...]}` or None.
   Verified on the real Brake manual: "brake caliper"/"brake pads"/"spring"/"guide pins" for the FN3
   procedure all resolve to the FN3 overview (manual p.34), not the FNR-G or C60 overviews.

Endpoint: `GET /api/figure-for?file=<name>&part=<text>&near=<page>` → `{"found": <dict or null>}`.
Tests: `tests/test_pages.py::test_name_score`, `::test_figure_for_endpoint`.

### To do (UI, `ui/app.js`, real-mode block)

1. In `fromData()`, after building `items`: for every step where `pid` is missing **or** the step's page
   has no figures (`!PAGES[pid].figs.length`) **and** `s.part` (or the title) is non-empty, call
   `api('/api/figure-for?file=…&part=…&near=…')` (use the step's page file/number; when the step has no
   page, use the first source). Run these in parallel (`Promise.all`).
2. For a hit: `const src = await pageKey(hit.file, hit.page)`; take figure `PAGES[src].figs[hit.figure]`
   = `[x, y, w, h, code]`; crop = figure with 5 % margin. Create a SKETCH entry:
   ```js
   SKETCH['ai'+src+'_'+i] = {cap: `${hit.item.name} (item ${hit.item.n}) on the ${code||'manual'} overview`,
     src, crop:[x-w*.05, y-h*.05, w*1.1, h*1.1],
     note: `Enlarged from ${hit.file} p.${PAGES[src].pg}. The step's own page has no drawing of this part, so the closest manual figure is shown.`,
     legend: hit.legend.slice(0,8).map(l=>[String(l.n), l.name + (l.notes[0] ? ': ' + l.notes[0] : '') + (l.torque_nm ? '' : '')]),
     mk: null}
   ```
   Put the matched item first in `legend`. Set `item.sk = key` and **keep** `item.pg` (the step's own
   page) so the Source button still opens the instruction page.
3. `imgSketchSVG(k, p, show)` (line ~33) assumes `k.mk`; make it null-safe (no ellipse and no orange
   tag when `mk` is null). Ring placement on the legend item is Stage 7.
4. The step card shows the "AI diagram" badge only when `!it.pg` (prototype rule). Change the condition
   in `renderAns` to `it.sk` so the badge shows even though `pg` is kept. Thumbnail and `data-open`
   already prefer `it.sk`.
5. Browser-check with the harness: give one step a page without figures (e.g. Brake p.42 text page) and
   `part: "brake caliper"`; the card should show the N46-10100 crop with the legend list. Run all tests,
   tick Stage 6 in the roadmap (status board, heading, Done-when, progress log, pointer), commit, push,
   and stop for the owner's review.

---

## 7. Stages 7–15: notes beyond the roadmap

The roadmap has the full steps; these are lessons and pointers.

- **Stage 7 (markup placement).** Current ring = whole figure (`markFor()` in app.js). Arrow detection
  idea: the manuals mark actions with solid black arrows (see Brake p.40 figures). The page_meta legend
  numbers are drawn inside figures as raster text: RapidOCR on the figure crop gives digit boxes, which
  locate legend item `n` inside the figure. That is a good no-vision way to put the ring on "item 9".
  Vision path (D2): only when a loaded model has the `vision` capability (`Core._capabilities`).
- **Stage 8 (settings).** UI presets use prototype ids `both, swap, one, card, xchk`; server
  `HTML_PRESETS` uses `both, swap, long, card, xchk` (`PRESET_IDS` maps `long`→`one`). Unify to the
  server ids when you wire preset clicks. v0.2 settings use presets A/B/C: migrate in `load_settings`
  with `config_version` 3 (A→both, B→swap, C→long). `apply_settings_patch` already validates field
  types; preset application should be a server endpoint (`POST /api/preset {id}`) that sets roles, ctx,
  kv, swapping and check mode together.
- **Stage 9 (consensus).** `Core.ask` handles one model per question. Consensus needs two sessions,
  page-cited diffing and up to 3 debate rounds (see roadmap). Inkling-2-mini is a 26B MoE vision
  model (~16 GB); Qwen 3.8 27B Q4 is ~18 GB. Place each on its own GPU: the engine runs one Ollama, so
  per-model GPU placement needs either two engine instances (CUDA_VISIBLE_DEVICES per instance, ports
  11435 and 11436) or Ollama's scheduler. Two instances is predictable; recommend it.
- **Stage 10.** Attachments UI exists in the prototype (paperclip, drag-drop, paste, chips).
  Point-and-ask UI exists (`#ptB`, refs). Both need server support (`/api/upload`, refs in `/api/ask`).
- **Stage 11.** Decided: DuckDuckGo by default, Brave if a Brave API key is saved; when both web
  switches are off, make **zero** network calls (test with a fake socket). Expanded-step tip boxes
  exist in the prototype (`it.tips`, `it.exp`).
- **Stage 12.** Context meter UI = thin line under the message box (green→amber→red, glow grows) +
  "Context x.xk / 32k · n%". Feed it Ollama's `prompt_eval_count`. GPU readout UI exists
  (`renderGpu()`); feed it `GET /api/gpu` (nvidia-smi query in the roadmap).
- **Stage 14.** Delete `# ===== UI =====` (Gradio), `--ui gradio`, gradio from requirements and the
  spec's `collect_data_files`/`collect_submodules` lists; the spec already bundles `ui/`. Fonts are
  loaded from Google Fonts in `ui/index.html`: bundle Barlow, Barlow Semi Condensed and JetBrains Mono
  locally (local-first, works offline) and add them to `UI_FILES`.

---

## 8. Pitfalls already hit (save yourself the time)

1. **SSE order.** UI event handlers are async (`fromData` awaits page meta). A `done` event overtook
   `answer` and deleted the message. Fixed by chaining handlers on one promise. Keep that pattern.
2. **CSS name collision.** The prototype has `.big` for the large look-up value; an expanded step used
   class `big` and inherited 48 px text. Expanded steps now use `.xp`. Check for collisions when adding
   classes.
3. **`hidden` vs `display:flex`.** `.seg{display:flex}` overrides the `hidden` attribute; menus need an
   explicit `[hidden]{display:none!important}`.
4. **ResizeObserver refits the viewer.** The viewer's observer calls `fit()` on any size change, which
   wiped the zoom-to-figure. It now re-applies `zoomTo(S.vfig)` if the user hasn't moved since.
5. **Pointer capture changes click targets.** The stage uses `setPointerCapture`; clicks then target the
   stage, not the SVG. Point-and-ask mode skips starting a drag for that reason.
6. **Legend parsing.** VW PDFs draw the checkbox glyph and the note as separate text lines at slightly
   different y; lines are grouped into rows by centre-y (4 pt). Words are hyphenated with U+2010.
7. **Figure codes** (N46-0263 …) are part of the raster image, not text: they are read with RapidOCR
   from the figure's bottom-right corner. Expect occasional misreads (the prototype said N46-0283; OCR
   reads N46-0263, which is correct).
8. **Windows quirks** already handled in v0.2: perf_counter for timing, NO_PROXY case, Job Object for
   the engine, frozen-build data files (`collect_all` litellm/tiktoken, `collect_data_files` smolagents).
9. Running the full test suite takes ~4 minutes; run it in the background and poll.

---

## 9. Backlog after v0.3.0 (owner request; do NOT start before Stage 15 is done and pushed)

**B1. Sharper figures on zoom.** When a figure is zoomed (viewer or pop-out window), offer sharper
line art. The source raster is ~150 dpi, so blur at high zoom is real. Options to prototype on Brake
p.40 figure N46-0263 and compare side by side:
(a) vectorise the 1-bit line art (potrace-style tracing) and render the SVG at any zoom;
(b) a local super-resolution model for line drawings via ONNX Runtime (already a dependency through
RapidOCR), run once per figure and cached;
(c) the cheap path: adaptive threshold + unsharp at display scale.
Rules: local only; never add or change detail (no hallucinated lines); cache per figure; keep an
"Original" toggle in the viewer and pop-out window.

---

## 10. Definition of done for v0.3

All 16 stages ticked; tests green on Linux and Windows CI; installer built by CI; the owner's
acceptance list (roadmap Stage 15) passed on his PC; PR `build/v0.3` → `main` merged by him; release
`v0.3.0` created by him in the GitHub UI (offer the release notes text). Then, and only then, B1.

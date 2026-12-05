> **Agents: start with `docs/PRODUCTION.md`** (production guide, checker and tracker; mandatory rules in `CLAUDE.md`).

# SmolAgent v0.3: handoff document for the next agent

> **Next:** the v0.4 plan is in `docs/roadmap/ROADMAP-v0.4.md`: own agent loop behind an AgentLoop
> contract (Strands as bake-off challenger), logs panel, real-model bench, live answers, vision, more tools,
> a knowledge store, Ollama + llama.cpp engines with GPU placement for N models, model panels, and an
> evidence-gated council. Hard requirements R1 (2 local + 2 cloud at once) and R2 (scales with GPUs).
>
> **v0.4 status (2026-12-04):** Stages 0, 1 and 7 (knowledge store P1 + P2) are built on `build/v0.4`; next is
> Stage 2. The library now lives in `carlib.db` (`# ===== STORE =====` in `app.py`, spec
> `docs/superpowers/specs/2026-12-01-knowledge-store-design.md`): everything is extracted at import and no PDF is
> opened at question time. A test patches `pymupdf.open` to raise; keep it passing. `index.db` is v0.3's and only
> read once, for migration.

Written 2026-11-30 by the agent that built Stages 0–5 and half of Stage 6; updated the same evening after
Stages 6–14 (see §5). Read this file first, then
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

- Repo: `walladanger/SmolAgent` (private). Work branch: **`build/v0.3`**. `main` = v0.2 (Gradio UI, replaced on `build/v0.3`).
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
app.py   (~8,010 lines)
  # ===== CONFIG =====   (line ~28)   Settings (v3), HTML_PRESETS + apply_html_preset, migrate_v1/v2, route()
  # ===== LOGGING =====  (~295)       v0.4 Stage 1: Telemetry (TELEMETRY: App + Models JSONL per session, levels,
                                      retention, move), redaction, read_log_rows, export_log (8 formats),
                                      Python logging + crash hooks
  # ===== INGEST =====   (~982)       extract_pages, OCR (ocr_png), chunking, make_sample_pdf
  # ===== INDEX =====    (~1121)      Embedder, Library (SQLite + BM25 + vectors), search(), manuals(), stats()
  # ===== AGENT =====    (~1468)      SYSTEM_PROMPT, tools, cloud providers, web_key, STRUCTURED_PROMPT,
                                      parse_answer() (kinds howto/diag/look/check), LoggedLiteLLMModel,
                                      build_agent()
  # ===== ENGINE =====   (~1974)      Engine, detect_gpus, gpu_live (/api/gpu), resolve_gpus, Job Objects
  # ===== MODELS =====   (~2552)      Models (pull/delete/installed/load), RoleSlots
  # ===== CORE =====     (~2877)      page service (render_page_jpeg, figure_boxes, parse_legend, page_meta,
                                      find_figure), Stage 7 locate_part (find_arrows, follow_leader,
                                      vision_box), Stage 10 uploads / describe_point / point_text, Stage 11
                                      WebSearch + web_extras, Stage 9 diff_answers / debate helpers,
                                      ChatSession, Core (settings, engine, preload, ask, _ask_checked,
                                      _debate, _review, _task_for, web_extras, _summarise, vision_locator)
  # ===== PERF =====     (~5181)      v0.4 Stage 0: PerfMeter, StressTest, raw engine + cloud streaming calls,
                                      reports, PerfControl (/api/perf/*)
  # ===== SERVER =====   (~6440)      state_dict, models_dict, use_model, apply_settings_patch, ChatRun, Chats,
                                      Server (all /api routes incl. /api/logs/* + background tasks: pulls,
                                      engine, index, setup download), ui_dir()
  # ===== ENTRY =====    (~7394)      argparse, selftests, _background_startup, _show(), main(),
                                      start_telemetry(), --stress CLI
ui/index.html     markup (from the prototype); fonts.css + fonts/ = bundled fonts (offline)
ui/app.css        all styles (from the prototype) + small v0.3 additions at the end
ui/app.js         one block `{ … }`: prototype code first (demo data, state S, renderers, viewer, settings,
                  chat bar, point-and-ask, GPU readout…), then REAL MODE: TOKEN/DEMO, api(), applyState(),
                  Settings wiring (realClick/realChange), Library + wizard (libClick), markup (markFor,
                  noteFor, locate), AI diagrams (aiFigure), agreement (agreeFields), fromData(), realAsk()
                  with uploads and refs, boot
docs/roadmap/ROADMAP-v0.3.md   plan, decisions + rulings, status board, "As built" per stage, progress log
docs/ACCEPTANCE-v0.3.md        the owner's Stage 15 checklist, step by step
docs/RELEASE-NOTES-v0.3.0.md   release notes and the PR text
docs/prototype/index.html      the agreed design (open in a browser)
tests/                         ~430 tests: test_server, test_pages, test_answers, test_markup, test_settings,
                               test_consensus, test_attach, test_web, test_meter, test_library, …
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

Updated 2026-11-30 (evening). The owner asked to work through to the end without stopping after each stage.

| Stage | State | Summary |
|---|---|---|
| 0–5 | done | roadmap, server, page service, structured answers, chat screen, viewer |
| 6 AI diagrams | done | `find_figure` + `/api/figure-for`; UI `aiFigure()` |
| 7 Markup placement | done | `locate_part` + `/api/locate`: vision model / solid arrows / legend leader line / figure |
| 8 Settings | done | settings v3 + migration, preset cards, models / engine / keys endpoints, real Settings UI |
| 9 Consensus | done | two models answer in parallel, diff, page-quoted debate (3 rounds); review mode |
| 10 Attachments | done | uploads, photos → vision model, spec sheets (kind `check`), point-and-ask |
| 11 Web extras | done | DuckDuckGo / Brave, robots-respecting fetch, Quick-model tips + experiences, cache |
| 12 Meter + GPU | done | engine token counts, summarise at 85 %, `/api/gpu` |
| 13 Library + wizard | done | folder picker, background index, first-run wizard with real downloads |
| 14 Gradio removal | built | Gradio gone, fonts bundled, CI smoke step added; **Windows CI run pending** |
| 15 Acceptance | owner | `docs/ACCEPTANCE-v0.3.md` is the checklist; release notes in `docs/RELEASE-NOTES-v0.3.0.md` |

Every stage's "As built" notes in the roadmap say exactly what was built and what was checked how.

Owner checks still open (need his PC, GPUs or GitHub): Windows CI run; installer on a clean user; real model
answers (Qwen 27B steps, Inkling photo matching); consensus placement on two cards (nvidia-smi); 60 fps viewer;
live DuckDuckGo / Brave results; GPU readout against nvidia-smi.

## 6. Where to pick up

1. If the owner reports a problem from the acceptance list, fix it on `build/v0.3`, run the tests, commit, hand
   over.
2. When the owner says so: PR `build/v0.3` → `main` (text in `docs/RELEASE-NOTES-v0.3.0.md`, "Pull request"),
   merged by him; he creates release `v0.3.0` in the GitHub UI.
3. Only after that: backlog B1 (sharper figures on zoom, §9).

Session note: this session had no GitHub access. Work was moved through git bundles into the owner's local
clone (`D:\GitHub\SmolAgent`, fetched into the `build/v0.3` branch without touching his checked-out branch);
the owner pushes. His other agent's finished version is on branch `Deepseek_4_version` (kept, untouched).

## 7. Notes for later work

- Ring placement (Stage 7) is good on overview pages (legend numbers + leader lines) and arrow pages; on
  pages with neither it falls back to the whole figure unless a vision model is loaded.
- Consensus GPU placement relies on Ollama's scheduler (R15). If nvidia-smi shows both models on one card,
  run two engine instances (CUDA_VISIBLE_DEVICES per instance, ports 11435 / 11436).
- UI real-mode wiring uses capture-phase listeners (`realClick`, `realChange`, `libClick`) that stop the
  prototype's demo handlers; demo mode (open `ui/index.html` from disk) must keep working.
- Everything from a model, a PDF or the web is untrusted: render it through `esc()`, and links through
  `safeUrl()` (http/https only). The window holds the API token, so injected markup could drive the API.
- Never reference `DEMO` / `TOKEN` in code that runs while app.js loads (they are declared late): key on
  live data instead (Stage 12 crash).

## 7b. Catalogue v2 (what every page and figure is, and where on the car)

Spec: `docs/superpowers/specs/2026-12-04-catalogue-v2-evidence-design.md`; part 1 plan:
`docs/superpowers/plans/2026-12-04-catalogue-v2-part1-rules.md`.

- **Rules pass** `Library._catalogue_source(conn, sid)` reads only the store (so `recatalogue()` re-runs it without
  the PDF): `repair_group()` from the page text (cross-references after ⇒ don't count) → `systems` table
  (`SYSTEM_SEED`, VW numbering; unknown groups are flagged in `catalogue_flags`, never guessed) → `zone_for()` over
  section titles + page title (`ZONE_WORDS`; Rep. Gr. 55 holds bonnet *and* rear lid, so titles decide) →
  `noise_keys()`/`clean_lines()` (running header/footer: same text, same height, ≥ 30 % of pages, top/bottom 8 %
  band) → figures get section, procedure, system, zone → `parts`/`part_mentions` (area = where most mentions are).
- **Legends and steps → figure** by position: `LegendItem.y`, `figure_for_y()`, `step_lines_y()` (old stores keep
  "first figure on the page" for legends until re-imported).
- **Picker** `pick_figure()` (behind `/api/figure-for`, `step=` text optional): step → page → procedure →
  cross-reference ("see page N") → section → nearby (bookmark-less manuals) → same system and zone. Never another
  zone except through a cross-reference; no match → the UI says "No manual figure for this step".
- **Vectors**: `page_extras` writes `page_svg` (glyph outlines, `text_as_path=True`: text-as-text rendered with the
  wrong font in Chrome) and `figure_svg` traces (`trace_figure`: 2× enlarge, threshold 200: vtracer's default lost
  ~75 % of 1-px lines). Served at `/api/page/<file>/<n>.svg` and `/api/page/<file>/<n>/trace/<i>.svg`; meta lists
  `svg` and `traces`. Viewer: SVG page as the image; past 3× zoom the traces cover the scans and a badge switches
  to the original.
- **Search**: `Hit.system`/`Hit.zone`; `search(..., systems=, zones=)`; without a zone filter the areas the question
  names (`area_parts()`) rank first. **Tool** `catalogue` (table of contents / section pages / page inventory).
- Checking the real viewer without the owner's PC: Playwright with `/usr/bin/google-chrome` against
  `Server(core, ui_copy)` where the UI copy adds `window.__dbg={pageKey,openV,zoomAt,S,PAGES}` before app.js's
  closing brace (app.js is one block scope).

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

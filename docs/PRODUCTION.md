# SmolAgent v0.4: production guide, checker and tracker

> **This is the one document every agent works from.** It lists every production task with how to build it,
> how to test it and how to verify it, and it is the tracker: a task is done only when it is ticked here, the
> work is pushed, and CI is green. The plan and the reasons behind it are in `docs/roadmap/ROADMAP-v0.4.md`;
> this file is the order of work and the checklist. If the two disagree, the owner's latest ruling in the
> roadmap wins and this file is corrected in the same commit.

Owner: Warwick (`walladanger`). Repo: `walladanger/SmolAgent` (private, moved from `smolagent`).

---

## 0. Rules for every agent (mandatory, no exceptions)

These rules were set by the owner on 2026-12-04. Every agent, human or AI, follows them on every task.

### 0.1 Before you write any code

1. Read, in this order: **this file**, `docs/roadmap/ROADMAP-v0.4.md` (status board at the top, the stage you
   are on, the progress log at the bottom), then `docs/HANDOFF.md` for background.
2. Find the **first unticked task** in §3 (Tracker) whose dependencies are ticked. That is your task. Do not
   start a later task while an earlier one in the same stage is open, unless the tracker marks it
   `waiting (owner)` or `blocked`.
3. Mark it in progress: change its status to `[~] in progress (agent/session, date)` in §3, commit that one-line
   change with message `track: start <task id>` and push it to the integration branch (§0.3). This tells the
   next agent the task is taken.
4. Check out the integration branch and pull: `git fetch origin && git checkout -B work origin/build/v0.4-stage2-agentloop`.
5. Run the full test suite once before changing anything and note the count:
   `python -m pytest -q` (Windows CI and Linux both). If anything fails before you start, fix that first as its
   own task (`fix: ...`), tick-free, and push it.
6. Owner preference: **ask clarifying questions at each important stage of development** (one short question
   with options when the choice is the owner's; take the recommended option and say so when he isn't there).

### 0.2 While you work

1. Follow the task card in §4 step by step. If a step turns out wrong, change the card in the same commit as
   the code and say why in the progress log.
2. Single-file Python (`app.py`) and vanilla HTML/CSS/JS in `ui/`. No new framework. A new dependency needs:
   `requirements.txt`, `packaging/smolagent.spec` hidden import if imported lazily, a line in
   `THIRD_PARTY_NOTICES.txt` with its licence, and the owner told.
3. Tests first or alongside: every task card lists the tests that must exist. Use the fakes in `tests/`
   (`conftest.ScriptedModel`, `test_live.LiveBackend`, `test_stage4.FormatBackend`, `fake_ollama.py`).
4. Never open a manual PDF at question time (a test patches `pymupdf.open` to raise; keep it passing).
5. Never leave the app's API off `127.0.0.1` (the only exception is the phone-photo link, Stage 5).
6. Keep the owner's UI decisions (roadmap "Owner review" sections). Don't re-add the donut glow until he asks.

### 0.3 Finishing a task: test, verify, push, tick (all five, every time)

1. **Test.** `python -m pytest -q` (all tests, not just yours) and `python app.py --selftest` both pass.
2. **Verify.** Do every item under *Verify* in the task card. UI work needs screenshots from the real UI
   (Playwright against `app.Server`, see "UI screenshots" in §1) and they are sent to the
   owner. Exports (PDF, Word, Excel) are opened and looked at, not just generated.
3. **Commit** with message `V4.<N> <Stage>: <what>` and the attribution lines from the session. `N` is the next
   number after the last `V4.*` branch (`git branch -r | grep V4. | sort -V | tail -1`).
4. **Push twice:** to the integration branch and to a numbered branch:
   `git push origin work:build/v0.4-stage2-agentloop work:V4.<N>-<Short-Name>-<first 5 of sha>`.
   Every completed stage of work is pushed; nothing finished stays only on a local disk.
5. **Tick and log.** In the same or a follow-up commit (pushed the same way):
   - tick the task in §3: `[x] done (V4.<N>, <sha5>, <date>)`,
   - add a row to the roadmap progress log (`| date | stage | sha | what changed and what the owner must check |`),
   - update the roadmap status board line for the stage,
   - then wait for **Windows CI** (`gh run list -R walladanger/SmolAgent -L 1`, `gh run watch <id>`): every step
     green except the known `upload-artifact` storage-quota failure. A red step other than that un-ticks the
     task until fixed.

### 0.4 Handing over

The next agent must be able to continue from git alone. Before your session ends:
- every finished task ticked and pushed; an unfinished task left `[~]` with a line under it in §3 saying exactly
  where you stopped, what is committed, and what is not;
- no uncommitted work worth keeping (commit it to a `wip/<task id>` branch and push if it isn't ready);
- the owner told what he needs to check (the "Owner checks" list in §2).

### 0.5 Things only the owner decides

Merging `build/*` into `main`; creating a release tag; anything that deletes his data; changes to the hard
requirements R1–R6; spending money (cloud keys are his). Ask, don't assume.

---

## 1. How to build, run, test and verify (reference)

| What | Command / place |
| --- | --- |
| Python env | Python 3.12; `pip install -r requirements.txt -r requirements-dev.txt` |
| Run the app (dev) | `python app.py` (pywebview window) or open the URL `app.Server(...).start()` returns |
| All tests | `python -m pytest -q` (~570 tests, ~7 min) |
| One file | `python -m pytest -q tests/test_vision.py` |
| Self-test | `python app.py --selftest` (prints `selftest OK`) |
| Windows build | GitHub Actions `build-windows` on every push: tests, PyInstaller, exe selftest, GUI import selftest, prewarm, headless UI smoke, Inno Setup installer |
| CI status | `gh run list -R walladanger/SmolAgent -L 3`; `gh run view <id>` |
| UI screenshots | a script that builds a temp home (`SMOLAGENT_HOME`), indexes a sample PDF, starts `app.Server(core, app.ui_dir())` with a fake backend and drives it with Playwright (`chromium.launch(executable_path=..., args=["--no-proxy-server"])`); examples: the Stage 4 and 5 scripts described in the roadmap log |
| Logs | Settings → Logs (App and Models streams); every model request is reconstructable from the Models log |

Known harmless CI failure: `actions/upload-artifact` "Artifact storage quota has been hit". Everything else must
be green.

---

## 2. Owner checks (things only Warwick can run; collect results here)

| ID | Check | How | Status |
| --- | --- | --- | --- |
| OC-0 | Stage 0 baseline | Settings → Performance → stress test on his PC; save the report | [ ] waiting (owner) |
| OC-1 | Logs panel from the installed exe | export App + Models logs to xlsx/docx/pdf, open them | [ ] waiting (owner) |
| OC-2 | Bake-off scorecard | needs the check set (T2.1) and his PC; see T2.2 | [ ] waiting (owner) |
| OC-3 | Live answers with a real model | stream, thinking strip, tool roll, Stop < 1 s, Keep going | [ ] waiting (owner) |
| OC-4 | Stage 4 with a real model | Markdown answer, step cards Auto/Always/Ask, diagrams, job sheet PDF/Word/MD | [ ] waiting (owner) |
| OC-5 | Stage 5 with a vision model | figure-only torque read; photo matched and ringed; phone QR on his Wi-Fi (allow private network) | [ ] waiting (owner) |
| OC-7 | Knowledge store on his manuals and diagnostic pack | import, search, citations | [ ] waiting (owner) |
| OC-T | Turbo screenshot for the off-manual case | replaces the made-up IS38 case (T6.9) | [ ] waiting (owner) |

---

## 3. Tracker (tick here; one line per task)

Status: `[ ]` open · `[~]` in progress (who, date, where stopped) · `[x]` done (V4.N, sha, date) ·
`[w]` built, waiting for an owner check · `[b]` blocked (why).

### Done before this guide (for reference)
- [x] Stage 0 performance meter and stress test (5bc0289) → [w] OC-0
- [x] Stage 1 Logs panel (96a3788) → [w] OC-1
- [x] Stage 7 knowledge store P1 + P2 (3acfc4c … 5433b54) → [w] OC-7
- [x] Stage 2 steps 1–5, 7–9: Backend contract, tool registry, own loop, Strands loop, smolagents/LiteLLM removed (8aa39e0, 63bc969, 2e5ae41, 42db2fb)
- [x] Stage 3 live answers + owner UI review + monitor (76076bb … 834a8a8; V4.9–V4.15) → [w] OC-3
- [x] Stage 4 Markdown answers, step cards on demand, job help, diagrams, job sheets (V4.16, e7e4c) → [w] OC-4
- [x] Stage 5 vision tools, marks, image budget, phone QR (V4.17, b9698) → [w] OC-5
- [x] Catalogue v2 part 1: repair group / system / zone per page and figure, clean text, vector SVG pages and figure traces, catalogue-based picture picker (never another area of the car), search by area + `systems`/`zones` filters, `catalogue` tool (V4.20, 2026-12-05; owner-directed from the radiator/trunk report; spec `docs/superpowers/specs/2026-12-04-catalogue-v2-evidence-design.md`). Overlaps T10b.0 below (system tags + system filter): owner to confirm whether T10b.0 is covered → [w] owner run on his manuals

### Stage 2 (bake-off, needs the owner's PC) — NEXT PROJECT (owner, 2026-12-06): ahead of T6.2 and Stage 9. T2.2 can be built without the PC; T2.1 needs the manuals from the owner's PC; T2.3 runs on it.
- [ ] T2.1 Check set v1 (manual set) drafted from the owner's manuals, answer keys confirmed by him
- [~] in progress (Claude, 2026-12-06) T2.2 Bake-off runner: CLI `--bakeoff` and Settings → Performance "Run bake-off", loop tickboxes (own, strands, strands-app)
- [ ] T2.3 Run the bake-off on the owner's PC; record the ruling in the roadmap; delete the losing loop per D1′ (owner confirms)

### Stage 6 (more tools)
- [x] T6.1 `calculate` and `engineering` tools, calculations under the answer (V4.18, 0fa5329, 2026-12-04; pushed with this guide)
- [~] T6.2 Data: CSV attachments, `log_stats`, `log_chart`, charts in answers (Claude, 2026-12-04: module drafted, not yet in app.py)

### Stage 9 (moved up by the owner 2026-12-06: next after T6.2, ahead of the rest of Stage 6)
- [ ] T9.1 `LlamaCppEngine` + `LlamaCppBackend`
- [ ] T9.2 Engine pool (one Ollama per GPU group; llama.cpp per-model devices)
- [ ] T9.3 GPU inventory + fit estimate
- [ ] T9.4 `plan_placement()` pure function + tests (1, 2, 4, 6 GPUs)
- [ ] T9.5 Admission control + concurrency
- [ ] T9.6 GGUF library (Hugging Face search/download, image-encoder pairing)
- [ ] T9.7 Speculative decoding bake-off: optional draft model per panel on llama.cpp, draft off/on on the 3090s, GPU only, sharing a card with a main model (roadmap Stage 12 step 6); result = per-panel Draft model setting, Off by default

### Stage 6, continued (after Stage 9)
- [ ] T6.3 Sandboxed Python `analyze` + Settings → Tools → Analysis (Formulas only / Formulas + Python)
- [ ] T6.4 Web tools: `web_search`, `fetch_page`, `fetch_pdf` with guards, quotes kept for checking
- [ ] T6.5 Images on fetched pages to vision models (same path as manual figures; `mark_part` on them)
- [ ] T6.6 Car notes: `remember` / `recall` with the "Save to car notes?" chip; Settings → Car notes editor
- [ ] T6.7 Manual tools: manual filter on search, `read_pages`, `find_in_manual`, `table`, `follow_refs`
- [ ] T6.8 Settings → Tools: on/off per tool; web tools absent from the schema while Web is off
- [ ] T6.9 Off-manual check set v1 (B1) with the made-up IS38-style turbo case; D10 tags on step cards

### Stage 7b
- [ ] T7b.1 Video: transcript segments + keyframes in the store, `open_segment`, citations "video X @ mm:ss–mm:ss"
- [ ] T7b.2 Revline pack export with a parity test

### Stage 8
- [ ] T8.1 Model profiles (capabilities, context, family, measured VRAM, tool-call and council reliability, recommended budget)
- [ ] T8.2 Specialist system prompt + engineering method + per-family variants
- [ ] T8.3 Thinking per model and per question ("think harder")

### Stage 10
- [ ] T10.1 Model panels (one by default, "+" adds), Load model picker grouped Local·Ollama / Local·llama.cpp / Cloud
- [ ] T10.2 Purposes (Researcher / Checker / Council member), Consensus Off·Auto·Always
- [ ] T10.3 Budget sliders per panel, saved panel sets, v0.3 settings migration
- [ ] T10.4 Regex router removed (moved here from Stage 4 item 7)

### Stage 10b (decision router; owner 2026-12-05, after vLLM Semantic Router v0.5; D11)
- [x] T10b.0 Car-system tags on manual pages + system filter on search (owner: "just build", ahead of T6.2) (V4.20-System-filter, 796c2, 2026-12-05). **Overlap:** a parallel session built catalogue v2 part 1 (`V4.20-Catalogue-rules-0bc36`, not yet on this branch) with its own systems/zones filters. Owner picked (2026-12-06) catalogue v2 as the base: catalogue v2 as the base with this task's extras ported on top (question-system inheritance for follow-ups, relax-when-nothing-matches, "N pages left out" line, `system` argument on the search tool, "hits · cooling" in the timeline), or keep this one. Nothing merged until he answers.
- [x] T10b.0a Merge catalogue v2 part 1 into this branch, drop T10b.0's own tagging (`page_tags`), port its search extras onto the catalogue's system/zone (system argument, question systems for follow-ups, relax, "left out" line, "hits · cooling") (V4.24, 427ad, 2026-12-06) → [w] owner run on his manuals: radiator how-to + follow-up, no rear-lid page
- [x] T10b.0b Keyword tags as a second layer (owner 2026-12-06, option 1): page-text keywords fill a page's system/zone only where the catalogue left them blank (marked `filled_by`), plus up to 2 extra systems per page that search can match; repair group, titles and owner edits always win (V4.25, 48905, 2026-12-06) → [w] owner run on his manuals
- [ ] T10b.1 Router model: decision schema (system, area, type, difficulty, needs, think, council), CPU + RAM by default, GPU optional
- [ ] T10b.2 Rules over model panels + auto-load through the placement manager (needs T9.4, T10.1)
- [ ] T10b.3 Small-first escalation (completion check failed after fix-ups, tool-error rate, "can't answer")
- [ ] T10b.4 Route chip with override, Settings → Router, decisions in the Models log
- [ ] T10b.5 Routing set (~100 labelled questions from the owner's manuals) + routing time in the stress test

### Stage 11
- [ ] T11.1 Claims extraction + Core verification (quotes, re-run calculations)
- [ ] T11.2 Alignment, blind re-check, evidence-only debate, tally by code, three-round cap
- [ ] T11.3 Progress panel + result views (agreed / side by side) + exports
- [ ] T11.4 Checker purpose; remove v0.3 `_two_answers`, `diff_answers`, `_debate`, `vote_supported`, `_review`

### Stage 12
- [ ] T12.1 Speed pass against the Stage 0 baseline

### Stage 13
- [ ] T13.1 `docs/ACCEPTANCE-v0.4.md` written; owner acceptance; release (owner creates `v0.4.0`; PR to `main` only when he says)

### Deferred by the owner (do not start unasked)
- [ ] D-1 Donut glow (removed 2026-12-04, "we'll come back to another time")
- [ ] D-2 Per-donut monitor settings: colours, styles, function ("we'll work on specifications later")

---

## 4. Task cards

Each card: **Goal · Files · Steps · Tests · Verify · Done when.** Line numbers drift; search by name.

### T2.1 Check set v1 (manual set)
- **Goal.** Cases with known answers that test function: a look-up, a how-to, a follow-up chain, a structured
  answer, a figure-only value, a question the manuals don't cover (roadmap Stage 2 step 10).
- **Files.** `checkset/manual-v1.json` (new), `app.py` (`CheckSet`, `score_case()`), `tests/test_checkset.py`.
- **Steps.**
  1. Wait for the owner's PC (device bridge) and read the cleaned manuals in
     `C:\Users\Warwick\Desktop\VW CC Edited Manuals\cleaned` (titles and a sample of pages only).
  2. Draft 20–30 cases: `{id, kind, question, follow_ups[], expect: {pages:[{file,page}], values:[{text, value,
     unit, tolerance}], must_include[], must_not[], refusal: bool}}`.
  3. Score by code: cited pages ⊇ expected pages (any one when listed as alternatives); values within tolerance
     after unit normalisation (`convert_units`); refusal cases must say the manuals don't cover it.
  4. Send the drafted keys to the owner; he confirms or edits; store his version.
- **Tests.** `score_case` on hand-made answers: pass, missing page, wrong value, wrong unit converted, refusal.
- **Verify.** The owner's confirmation recorded in the roadmap log.
- **Done when.** `checkset/manual-v1.json` committed with the owner's keys; scorer tests pass.

### T2.2 Bake-off runner
- **Goal.** One command and one button that run the check set + stress test through each ticked loop and write a
  scorecard.
- **Files.** `app.py` (`run_bakeoff()`, `--bakeoff` + `--loops own,strands,strands-app` in `parse_args`,
  `/api/perf/bakeoff`), `ui/app.js` (Settings → Performance: "Run bake-off" with three tickboxes, all on by
  default, at least one required), `tests/test_bakeoff.py`.
- **Steps.** For each loop: Ollama thinking on/off seen on the wire (Models log); `num_ctx` on every request;
  tool-image round trip with his vision model; schema-valid step cards %; time to first token; Stop latency;
  check-set score; R1 concurrency (2 local + 2 cloud). Add installer MB and import seconds from CI, adapter lines
  of code. Output `perf/<run>/bakeoff.html` + `.json` side by side, opened like the stress-test report.
- **Tests.** Fake backends for two loops; the scorecard has every column; deselected loops are skipped; Stop
  during a run stops cleanly.
- **Verify.** Screenshot of the Settings button and of a fake scorecard; CLI prints the same numbers.
- **Done when.** Runs end to end on fakes; owner can run it from the installed app.

### T2.3 Bake-off ruling
- **Steps.** Owner runs T2.2. Record numbers and the ruling under Stage 2 in the roadmap. Ask the owner before
  deleting the losing loop (D1′); delete it, its tests and its dependency only after he confirms.
- **Done when.** Ruling recorded, loser removed (or kept by owner ruling), CI green.

### T6.1 calculate + engineering (done, V4.18)
- Built: `UNITS`/`convert_units`, `safe_eval` (AST whitelist), `FORMULAS` (pressure_ratio, engine_airflow,
  power_from_airflow, injector_duty, intercooler_outlet, compressor_outlet, torque_to_power, power_to_torque,
  road_speed, compression_ratio) with units, defaults, validity ranges and warnings; `calc_tools(book)`;
  every call in `book.calcs` → `data["calcs"]` → "N calculations · re-runnable" under the answer.
- Tests: `tests/test_calc.py` (conversions, worked examples, range warnings, re-run equality).
- Verify still to do: screenshot of the calculations box in a real answer (do it with T6.2's screenshots).

### T6.2 Data: CSV logs, statistics, charts
- **Goal.** The owner attaches datalogs (CSV from VCDS/OBDeleven/ECU tools) and asks questions about them.
- **Files.** `app.py` (`read_table`, `table_preview`, `_mask`, `data_tools`, `UPLOAD_TYPES` + `.csv`,
  `_task_for` CSV branch, `VisionBook.charts`/`tables`, `_marks_data` adds `charts`, `tables`), `ui/app.js`
  (`#attF accept` adds `.csv`; `addFiles` accepts CSV; chip shows "CSV"; `chartHtml` draws an SVG line chart per
  `data.charts`; `tableHtml`), `ui/app.css`, `tests/test_data.py`.
- **Steps.**
  1. `save_upload`: accept `text/csv`, `application/vnd.ms-excel`, `text/plain` when the name ends `.csv`
     (pass the name through from `/api/upload`); store as `.csv`; `_UPLOAD_ID` allows `csv`.
  2. `read_table`: sniff delimiter (`, ; \t`), skip leading comment/unit lines, decimal commas for `;` files,
     numeric columns as floats (blanks allowed), duplicate headers suffixed, 500k-row cap.
  3. `_task_for`: each CSV becomes `data1`, `data2`… with `table_preview` (row count, columns with kinds, first
     rows) appended to the task; the files dict goes to `build_agent(..., data_files=...)`.
  4. Tools: `log_stats(data, columns, where)` and `log_chart(data, x, y[], where, title, sort)`; conditions like
     `RPM > 3000 and Throttle >= 90`; charts down-sampled to 600 points; ≤ 6 charts per answer.
  5. Answer data: `charts: [{title, xlabel, x, series:[{name, y}], source}]`, `tables`.
  6. UI: chart = inline SVG (axes, ticks, up to 6 series, legend, hover value), no library.
- **Tests.** CSV parsing (comma, semicolon + decimal comma, tab, units row, blanks, duplicates); `_mask`
  conditions and errors; stats against numpy; chart down-sampling; a scripted model that calls `log_chart`
  produces `data["charts"]`; non-CSV text rejected.
- **Verify.** Screenshot: a boost-vs-RPM chart and a stats answer from a sample log; attach chip shows CSV.
- **Done when.** Tests pass, screenshots sent, pushed, ticked.

### T6.3 Sandboxed Python `analyze` + Analysis setting
- **Goal.** Owner ruling 2026-12-04: both "formulas only" and "formulas + sandboxed Python", chosen in one
  Settings → Tools page.
- **Files.** `app.py` (`ANALYSIS_MODES`, `Settings.analysis_mode` default `"python"`, `SANDBOX_RUNNER`,
  `run_sandbox`, `_sandbox_child`, `sandbox_command`, `_rss_mb`, `main()` handles `--sandbox` before
  `parse_args`), `packaging/smolagent.spec` (nothing new: numpy is bundled), `ui/app.js` (Settings → Tools),
  `tests/test_sandbox.py`.
- **Steps.**
  1. Child process: frozen exe `--sandbox <modules json> <scratch>`, or `python -I -S app.py --sandbox ...` in
     dev; `CREATE_NO_WINDOW` on Windows; minimal env, proxies pointed at a dead port; job/result as JSON files in
     a per-run scratch folder under `data_dir()/scratch`, deleted afterwards.
  2. In the child, pre-import the allowed modules, then `sys.addaudithook`: block imports outside
     `SANDBOX_MODULES`, `open` outside scratch, sockets, subprocess, `os.system/exec/spawn/fork`, ctypes,
     winreg, file deletes and renames.
  3. Parent: kill after 30 s, above 1 GB (Linux `/proc`, Windows `GetProcessMemoryInfo`) or on Stop.
  4. Helpers in the child: `data['data1']['RPM']` (numpy arrays for number columns), `chart(title, x, *ys,
     names=)`, `table(rows, header=)`, `print()`.
  5. `analyze` tool offered only when `analysis_mode == "python"`.
- **Tests (must all exist).** Network blocked (socket connect), file read outside scratch blocked, file write
  outside scratch blocked, `import os`/`subprocess`/`ctypes` blocked, infinite loop killed by time, a 2 GB
  allocation killed by memory, Stop kills it, charts/tables/stdout returned, re-run gives the same output.
- **Verify.** Run the same tests on Windows CI (they run in the Tests step); owner check on his PC in OC-6
  (add to §2 when done).
- **Done when.** Tests green on Linux and Windows CI; Settings → Tools shows the Analysis choice.

### T6.4 Web tools
- **Files.** `app.py` (`web_tools(book, settings)`, reuse the Web extras search: DuckDuckGo, Brave with key),
  `tests/test_webtools.py`.
- **Steps.** `web_search(query, k)` → title, URL, snippet, tier guess (D8). `fetch_page(url)` and
  `fetch_pdf(url)`: robots.txt check, HTTPS preferred, every redirect re-checked against private/loopback/
  link-local addresses (resolve DNS, refuse RFC1918, 127/8, ::1, 169.254/16, fc00::/7), 5 MB / 15 s limits,
  text extracted (HTML → readable text; PDF via PyMuPDF from bytes), stored in `book.fetched[url] = {text,
  date, tier}` so Core can check quotes (`quote_ok(url, quote)`). `needs_web=True` so they vanish when Web is
  off.
- **Tests.** Fake HTTP server: redirect to 127.0.0.1 refused, robots disallow honoured, size cap, timeout, PDF
  text extraction, quote check true/false, tools absent from the schema when Web is off.
- **Verify.** A scripted answer citing a fetched page shows the link and tier; screenshot.

### T6.5 Images from fetched pages
- **Steps.** `fetch_page(..., images=True)` returns up to 4 large images as `VisionBook` entries (`kind="web"`,
  `url`), so `zoom` and `mark_part` work on them; marks on web images drawn like photo marks with the source URL.
- **Tests.** Image extraction from a fake page; mark on a web image lands in `data["web_marks"]`.

### T6.6 Car notes
- **Goal.** Owner ruling: ask each time ("Save to car notes?" chip); nothing stored until ticked.
- **Files.** `app.py` (`car_notes.json` under `data_dir()`, `remember(key, value, source)` proposes →
  `data["note_proposals"]`; `recall()` returns confirmed notes; notes injected as a short system reminder),
  `/api/notes` GET/POST/DELETE, `ui/app.js` (chips under the answer; Settings → Car notes table to edit/delete).
- **Tests.** Proposal not stored until confirmed; confirm stores; recall returns it; delete removes it; reminder
  appears in the next request's messages.
- **Verify.** Screenshot of the chip and the settings table.

### T6.7 Manual tools
- **Steps.** `search(..., manual=)` filter; `read_pages(file, from, to)` (≤ 6 pages, spilled); `find_in_manual(
  phrase, manual?)` exact phrase via FTS5; `table(evidence_id)` → rows; `follow_refs(file, page)` resolves "see
  page N" / "→ Chapter" references from the store's procedures to page ids.
- **Tests.** Each against the sample store; `follow_refs` finds a reference in a fixture page.

### T6.8 Settings → Tools
- **Steps.** `Settings.tools_off: list[str]`; `build_agent` filters them; page lists every tool with a one-line
  description and a toggle; Analysis choice (T6.3) at the top; web tools greyed when Web is off.
- **Tests.** A disabled tool is absent from the specs sent to the model.
- **Verify.** Screenshot.

### T6.9 Off-manual check set v1 + D10 tags
- **Steps.** `checkset/offmanual-v1.json` with the made-up case: "Fit an IS38-style turbo to the 2014 CC 2.0T
  (CCZB)": expected D10 shape (manual skeleton from the turbo removal/installation procedure, fitment check,
  researched differences, engineering check with `engineering` calls, merged torque table). Step cards get the
  D10 tag (Manual · Manual, changed · New · Dropped) in `ANSWER_SCHEMA` and the UI. Replace with the owner's
  screenshot case when OC-T arrives.
- **Tests.** Schema accepts the tags; UI renders them; the case scores by code.

### T7b.1 Video in the store / T7b.2 Revline pack export
- Follow `docs/superpowers/specs/2026-12-01-knowledge-store-design.md` phases P3 and P4: transcript segments
  with start/end, keyframes every N s or on scene change, `open_segment`, citation format, 3 s lead-in; pack
  export with a parity test (export → import → identical query results).

### T8.1–T8.3 Model profiles, specialist prompt, thinking
- See roadmap Stage 8. Profiles stored per model (JSON in `data_dir()`), filled from the engine's `/api/show`,
  cloud specs, the stress test and check set. The prompt is short and stable (KV-cache friendly), with per-family
  variants. Tests: profile parsing from recorded `/api/show` fixtures; recommended budget computed from fake
  check-set curves.

### T9.1–T9.7 Engines, GPU placement and the draft-model bake-off
- See roadmap Stage 9 (files, steps and tests listed there). `plan_placement` is a pure function with tests for
  1, 2, 4 and 6 simulated GPUs, splits, queue reasons, and no over-commit across two engines. Owner check: two
  local models (one per 3090) + two cloud at once on Ollama, llama.cpp and mixed.
- T9.7: roadmap Stage 12 step 6. Needs T9.1 (llama-server draft options) and T9.4 (the draft counts in the
  placement plan). Verify: stress-test report with draft off/on for each pairing; check-set answers unchanged.

### T10.1–T10.4 Model panels
- See roadmap Stage 10. Includes removing the regex router (`route()`); the model panels decide which model
  answers. Verify with screenshots of a 1-model set-up, researcher + 3 checkers, and a 4-member council.

### T11.1–T11.4 The council
- See roadmap Stage 11 protocol (steps 1–10) and its test list; every test there must exist in
  `tests/test_council.py` before the stage is ticked.

### T12.1 Speed pass / T13.1 Acceptance
- See roadmap Stages 12 and 13. The owner creates the `v0.4.0` release; `build/v0.4*` → `main` only when he says.

---

## 5. Branches

- Integration branch: **`build/v0.4-stage2-agentloop`** (all v0.4 work).
- One numbered branch per pushed piece of work: `V4.<N>-<Short-Name>-<sha5>` (history for the owner).
- `main` holds v0.2 plus this guide and the agent rules; v0.4 code reaches `main` only by the owner's PR.

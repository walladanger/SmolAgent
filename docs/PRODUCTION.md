# SmolAgent v0.4: production guide, checker and tracker

> **This is the one document every agent works from.** It lists every production task with how to build it,
> how to test it and how to verify it, and it is the tracker: a task is done only when it is ticked here, the
> work is pushed, and CI is green. The plan and the reasons behind it are in `docs/roadmap/ROADMAP-v0.4.md`;
> this file is the order of work and the checklist. If the two disagree, the owner's latest ruling in the
> roadmap wins and this file is corrected in the same commit.

Owner: `walladanger`. Repo: `walladanger/SmolAgent` (public, moved from `smolagent`).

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

## 2. Owner checks (things only the owner can run; collect results here)

| ID | Check | How | Status |
| --- | --- | --- | --- |
| OC-0 | Stage 0 baseline | Settings → Performance → stress test on his PC; save the report | [ ] waiting (owner) |
| OC-1 | Logs panel from the installed exe | export App + Models logs to xlsx/docx/pdf, open them | [ ] waiting (owner) |
| OC-2 | Bake-off scorecard | Settings → Performance → Agent loop bake-off: tick your models (and a vision model), Run bake-off, open the scorecard; the check-set row fills in after T2.1 | [ ] waiting (owner) |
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
- [w] T2.2 Bake-off runner (V4.28, 4fbab, merged as PR #6 / 6a405, 2026-12-06; built, waiting for OC-2 from the installed app; owner chose this version over the parallel take-over): CLI `--bakeoff` and Settings → Performance "Run bake-off", loop tickboxes (own, strands, strands-app)
- [ ] T2.3 Run the bake-off on the owner's PC; record the ruling in the roadmap; delete the losing loop per D1′ (owner confirms)

### Stage 6 (more tools)
- [x] T6.1 `calculate` and `engineering` tools, calculations under the answer (V4.18, 0fa5329, 2026-12-04; pushed with this guide)
- [x] done (V4.29, 62438, 2026-12-06) T6.2 Data: CSV attachments, `log_stats`, `log_chart`, charts in answers → [w] owner: attach a real VCDS/OBDeleven log and ask about it
  - The draft's sandboxed `analyze` was left out on purpose: it is T6.3; its code is still on `wip/T6.2-data`.

### Stage 9 (moved up by the owner 2026-12-06: next after T6.2, ahead of the rest of Stage 6)
- [ ] T9.1 `LlamaCppEngine` + `LlamaCppBackend`
- [ ] T9.2 Engine pool (one Ollama per GPU group; llama.cpp per-model devices)
- [ ] T9.3 GPU inventory + fit estimate
- [ ] T9.4 `plan_placement()` pure function + tests (1, 2, 4, 6 GPUs)
- [ ] T9.5 Admission control + concurrency
- [ ] T9.6 GGUF library (Hugging Face search/download, image-encoder pairing)
- [ ] T9.7 Speculative decoding bake-off: optional draft model per panel on llama.cpp, draft off/on on the compute GPUs, GPU only, sharing a card with a main model (roadmap Stage 12 step 6); result = per-panel Draft model setting, Off by default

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

### Docling PDF parser (owner request 2026-12-12, outside the stage order)
- [x] TD.1 Docling as the PDF parser with Granite-Docling-v2-2B as the default VLM: setup download, Auto/VLM/Standard/Legacy setting, typed chunks with `chunks.meta_json`, parse cache, fallbacks, Re-index all (done: PR #12 merged as c77c846, 2026-12-12) → [w] owner: first launch from `Start SmolAgent.bat` on the GPU PC (2B download), Re-index all, ask for a torque table

### First-run setup rework (owner request 2026-12-28, outside the stage order)
- [~] SU.1 Setup order Providers → Models → Engine → GPUs → Download → Ready; the user's own GGUF model folder (linked, not copied); icon, size and quality per model, local first then cloud (Claude, 2026-12-28, branch `claude/project-thread-loxmh9`, in review) → [w] owner: pick `D:\Models`, add Qwen4 and ask a question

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
     `C:\Users\<you>\Desktop\Manuals\cleaned` (titles and a sample of pages only).
  2. Draft 20–30 cases: `{id, kind, question, follow_ups[], expect: {pages:[{file,page}], values:[{text, value,
     unit, tolerance}], must_include[], must_not[], refusal: bool}}`.
  3. Score by code: cited pages ⊇ expected pages (any one when listed as alternatives); values within tolerance
     after unit normalisation (`convert_units`); refusal cases must say the manuals don't cover it.
  4. Send the drafted keys to the owner; he confirms or edits; store his version.
  5. Expose `score_case(case: dict, answer: dict) -> {"pass": bool, "why": str}` in `app.py`; `answer` is
     `{"text", "read": [[file, page], ...], "ok"}` (the bake-off runner, T2.2, already calls it under that name and
     reads `checkset_path()` = `checkset/manual-v1.json`, a `{"cases": [...]}` object or a bare list). Add
     `checkset/` to `datas` in `packaging/smolagent.spec` so the installed app finds it.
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
- **Built (2026-12-06).** See roadmap Stage 2 "Bake-off runner" for how each column is measured. Fakes:
  `tests/fake_bakeoff.py` (streamed Ollama + OpenAI SSE); tests: `tests/test_bakeoff.py` (13). Screenshots of the
  Settings box, the live scorecard and the report page were sent to the owner.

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
- **Built (2026-12-06, ported from `wip/T6.2-data` onto V4.28).** `read_table` (delimiter sniffed by the data rows'
  width so VCDS title lines are skipped; BOM; binary refused), `table_preview`, `_col` (exact, case-insensitive,
  unique partial), `_mask` (`and` / `&&` / commas; `=` too), `data_tools(book, files)` → `log_stats`, `log_chart`
  (tool errors go back to the model as text). CSV logs keep their number for the whole chat
  (`ChatSession.data_files`, rebuilt when a saved chat is reopened), up to 4 per message; the v0.3 two-model check
  is skipped when a chat has logs (it has no data tools). Answer badge "Datalog". UI: CSV chip, `chartHtml`
  (inline SVG, nice ticks, up to 6 series, legend, hover guide with values), `tableHtml` (ready for T6.3).
  The sandbox (`analyze`, `run_sandbox`, Settings → Tools → Analysis) from the same draft stays on `wip/T6.2-data`
  for T6.3. Tests: `tests/test_data.py` (17).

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
- **Goal.** Pictures on vendor pages (compressor maps, dyno charts, wiring diagrams) reach vision models the same
  way manual figures do, so they can be read, zoomed and marked.
- **Depends on.** T6.4.
- **Files.** `app.py` (`fetch_page(..., images=True)`, `VisionImage.kind="web"` with `url`, `_marks_data` adds
  `web_marks`), `ui/app.js` (`photoHtml` generalised to draw web-image marks with the source URL under each),
  `tests/test_webtools.py`.
- **Steps.**
  1. While extracting a fetched HTML page, collect `<img>`/`<picture>` sources; keep at most 4, largest first by
     declared size, skip icons (< 200 px), SVG trackers and data URIs over 2 MB.
  2. Download each through the same guarded fetcher as T6.4 (private-address check on every redirect, 5 MB,
     15 s); decode with PIL; drop anything that is not an image.
  3. Register each in the answer's `VisionBook` as `kind="web"`, `url`, `box=[0,0,1,1]`; return them as
     `ToolResult.images` (vision models only) with ids `imageN` and the page title + URL in the text.
  4. `zoom` crops a web image like a photo; `mark_part` on it appends to `book.marks` with `url`, so
     `_marks_data` returns `web_marks: [{url, box, label, step}]`.
  5. UI: web marks render like photo marks but the image is loaded through a new `/api/webimg?u=` proxy that
     serves only URLs fetched in this answer (cached bytes in the book, never refetched by the browser).
- **Tests.** Fake HTTP server page with 3 images (one icon): 2 returned; redirect of an image to 127.0.0.1 is
  refused; `zoom` on a web image crops the right pixels; `mark_part` → `data["web_marks"]`; `/api/webimg` refuses
  a URL not in the book.
- **Verify.** Screenshot of an answer with a mark on a fetched compressor-map image.
- **Done when.** Tests pass on Linux and Windows CI, screenshot sent, pushed, ticked.

### T6.6 Car notes
- **Goal.** Owner ruling: ask each time ("Save to car notes?" chip); nothing stored until ticked. The notes then
  ground every later answer (engine code, mods, tune, measurements).
- **Files.** `app.py` (`car_notes.json` under `data_dir()`, `CarNotes` load/save/confirm/delete with a lock,
  `remember(key, value, source)` proposes → `data["note_proposals"]`; `recall()` returns confirmed notes; notes
  injected as a short block after the system prompt, stable order so the KV cache holds), `/api/notes`
  GET/POST/DELETE, `ui/app.js` (chips under the answer; Settings → Car notes table to edit/delete),
  `tests/test_notes.py`.
- **Steps.**
  1. Schema: `{"car": "2014 VW CC 2.0T", "notes": [{"key", "value", "source", "added", "confirmed": true}]}`;
     one car for now, the file shaped for several later.
  2. `remember` never writes: it returns "proposed, waiting for the owner" and adds the proposal to the book.
  3. Chip "Save to car notes? Engine code: CCZB ✓ ✗" under the answer; ✓ POSTs `/api/notes`, ✗ dismisses.
  4. `recall(key?)` reads confirmed notes; the injected block is ≤ 600 characters (oldest dropped with a note).
  5. Settings → Car notes: table (key, value, source, date), edit in place, delete, "Add note".
  6. Private chats (Stage 3) may still propose; confirming from a private chat asks once more.
- **Tests.** Proposal not stored until confirmed; confirm stores; duplicate key replaces the value; recall
  returns it; delete removes it; the block appears in the next request's messages; file survives a restart;
  corrupt file → backed up and started fresh.
- **Verify.** Screenshots of the chip and the settings table; ask "what's my engine code?" in a new chat and see
  it answered from notes.
- **Done when.** Tests pass, screenshots sent, pushed, ticked.

### T6.7 Manual tools
- **Goal.** The model can read a whole procedure, find exact phrases and follow "see page N" references, so the
  D10 skeleton is complete.
- **Files.** `app.py` (`store_tools`), `tests/test_store_tools.py`.
- **Steps.**
  1. `search(..., manual=)`: restrict hits to one manual file (exact or unique substring), error lists manuals.
  2. `read_pages(file, from, to)`: up to 6 consecutive pages, text spilled like `read_page`, citations per page.
  3. `find_in_manual(phrase, manual?)`: exact phrase via FTS5 phrase query, ≤ 20 hits with page and a 200-char
     window; case-insensitive; quotes inside the phrase escaped.
  4. `table(evidence_id)`: rows of a table the store already extracted (header + rows), else "no table here".
  5. `follow_refs(file, page)`: parse "see page N", "→ page N", "Chapter X", "Rep. gr. NN" from the page text and
     resolve to page ids in the same or another manual via the catalogue; return the list with titles.
  6. Step labels in `_step_text` for each.
- **Tests.** Each against the sample store; `follow_refs` resolves a reference in a fixture page to the right
  page; `find_in_manual` with punctuation; `read_pages` limit; unknown manual errors.
- **Verify.** A scripted answer that uses `follow_refs` shows the referenced page cited.
- **Done when.** Tests pass, pushed, ticked.

### T6.8 Settings → Tools
- **Goal.** One page that turns any tool on or off and holds the Analysis choice (owner ruling: one shared GUI).
- **Files.** `app.py` (`Settings.tools_off: list[str]`, validated against the registry; `build_agent` filters),
  `ui/app.js` (Settings section `tools`), `tests/test_settings.py`.
- **Steps.**
  1. Page lists every tool grouped (Manuals · Vision · Calculation · Data · Web · Car notes) with its one-line
     description and a toggle; Analysis choice (T6.3) at the top.
  2. Web tools greyed with "Web is off" while the Web switch is off; vision tools greyed with "needs a vision
     model" when the current model has none.
  3. `final_answer`/required tools cannot be switched off.
- **Tests.** A disabled tool is absent from the specs sent to the model (both loops); unknown names rejected;
  web tools absent while Web is off even if enabled here.
- **Verify.** Screenshot of the page.
- **Done when.** Tests pass, screenshot sent, pushed, ticked.

### T6.9 Off-manual check set v1 + D10 tags
- **Goal.** The first off-manual case is answered as a D10 job and scored by code.
- **Files.** `checkset/offmanual-v1.json`, `app.py` (`ANSWER_SCHEMA` step `d10` tag, scorer), `ui/app.js`
  (tag chip on step cards), `tests/test_checkset.py`.
- **Steps.**
  1. Case: "Fit an IS38-style turbo to the 2014 CC 2.0T (CCZB)", made-up product listing (flange, oil/coolant
     lines, max airflow). Expected shape: manual skeleton from the turbo removal/installation procedure; fitment
     check; researched differences; `engineering` calls (airflow, pressure ratio, injector duty); merged torque
     table where every value names its source.
  2. Step cards get the D10 tag: Manual · Manual, changed · New · Dropped; in `ANSWER_SCHEMA`, the format pass
     prompt and the UI (chip colour per tag).
  3. Scorer by code: required steps present (by keyword), every torque value has a source, at least one
     re-runnable calculation, tags present.
  4. Replace the made-up case with the owner's screenshot case when OC-T arrives.
- **Tests.** Schema accepts the tags; UI renders them; the case scores by code on a scripted answer (pass and
  fail versions).
- **Verify.** Screenshot of a scripted D10 answer.
- **Done when.** Tests pass, screenshot sent, pushed, ticked.

### T7b.1 Video in the knowledge store
- **Goal.** Workshop videos become searchable evidence with exact clip citations (spec phase P3).
- **Read first.** `docs/superpowers/specs/2026-12-01-knowledge-store-design.md` (P3).
- **Files.** `app.py` (store schema: `media`, `segments`, `keyframes` tables; importer; `open_segment` tool;
  citation parser), `ui/app.js` (clip player opening at start − 3 s), `tests/test_store_video.py`.
- **Steps.**
  1. Import a video file with a transcript (`.srt`/`.vtt` beside it, or a local Whisper pass if installed and
     switched on); segments of 20–40 s with start/end and text into the text index.
  2. Keyframes every N s (default 10) or on scene change (frame difference threshold), stored as JPEG and
     indexed in the image-capable index.
  3. `open_segment(id)` returns segment id, start–end, transcript quote and 1–3 keyframes (vision models).
  4. Citations "video X @ 03:12–03:40" with a verbatim transcript quote; the quote check covers them.
  5. UI: clicking a video citation opens the player at start − 3 s (3 s lead-in).
- **Tests.** Segmenting from a fixture `.vtt`; keyframe count for a 60 s synthetic clip; `open_segment` output;
  citation parse and quote check; lead-in time.
- **Verify.** Screenshot of an answer citing a clip and the player at the right time.
- **Done when.** Tests pass on both CIs, pushed, ticked; owner check added to §2.

### T7b.2 Revline pack export
- **Goal.** Export the store as a pack Revline can import (spec phase P4).
- **Files.** `app.py` (`export_pack`, `import_pack`), `tests/test_pack.py` (extend).
- **Steps.** Versioned pack (manifest, SQLite tables, figures, keyframes); export from Settings → Library;
  import into an empty store.
- **Tests.** Parity: export → import → the same 20 queries return identical hits and citations.
- **Done when.** Parity test passes, pushed, ticked.

### T8.1 Model profiles
- **Goal.** Each model has a profile the app uses for defaults: capabilities, context, family, measured VRAM,
  speed, tool-call and council reliability, recommended tool budget.
- **Files.** `app.py` (`ModelProfile` dataclass, `profiles.json` under `data_dir()`, `profile_for(model)`;
  filled from `/api/show`, cloud specs, the stress test and the check set), `ui/app.js` (profile details on the
  model picker), `tests/test_profiles.py`, recorded `/api/show` fixtures under `tests/fixtures/`.
- **Steps.**
  1. On first load read `/api/show` (capabilities, context, family, template, think style); store.
  2. After a load, record measured VRAM per card (from the monitor) into the profile.
  3. Stress test and check set write speed and accuracy curves per model and budget.
  4. Recommended tool budget = the smallest max-tool-calls value where check-set accuracy stops improving
     (within 1 point); fills the D3 slider default for that model.
- **Tests.** Profile parsing from recorded fixtures (qwen, llama, gemma, mistral); budget computed from fake
  curves; missing data falls back to the global defaults.
- **Verify.** Screenshot of the profile details.
- **Done when.** Tests pass, pushed, ticked.

### T8.2 Specialist system prompt + engineering method
- **Goal.** One short, stable VW/Audi-specialist prompt (KV-cache friendly), with the engineering method for
  off-manual questions and per-family variants only where a family needs them.
- **Files.** `app.py` (`SYSTEM_PROMPT`, `ENGINEERING_METHOD`, `PROMPT_VARIANTS`), `tests/test_agent.py`.
- **Steps.** Rewrite per roadmap Stage 8 item 2; keep the prefix byte-identical between requests; variants keyed
  by profile family.
- **Tests.** Prefix identical across two requests; variant picked by family; method text present for off-manual.
- **Verify.** Check-set run shows no regression (owner, OC-8).
- **Done when.** Tests pass, pushed, ticked.

### T8.3 Thinking per model and per question
- **Files.** `app.py` (profile think default + switch style; `think` per request), `ui/app.js` ("Think harder"
  on diagnosis answers and in the composer), tests in `tests/test_live.py`.
- **Steps.** Default from the profile; owner toggle per model; "Think harder" re-asks with thinking on.
- **Tests.** Think flag reaches the backend in each style (Ollama `think`, llama.cpp `chat_template_kwargs`,
  cloud reasoning); re-ask keeps history.
- **Done when.** Tests pass, pushed, ticked.

### T9.1 `LlamaCppEngine` + `LlamaCppBackend`
- **Goal.** llama-server as a second local engine (E1), headless like Ollama.
- **Files.** `app.py` (ENGINE: `LlamaCppEngine(Engine)`; BACKENDS: `LlamaCppBackend`), `tests/test_llamacpp.py`
  with a fake llama-server.
- **Steps.**
  1. Download a pinned llama.cpp release on first use (CUDA build on Windows), checksum-verified, renamed binary,
     own port, Job Object so it dies with the app.
  2. Start per model with context, KV type, devices/split and optional draft-model options.
  3. Backend: OpenAI-compatible chat with tools, `chat_template_kwargs` for thinking, JSON schema output, images
     via the model's image-encoder (mmproj) file, timings into the meter.
- **Tests.** Fake server: start args built correctly; tool calls and streaming parsed; JSON schema; images sent;
  process killed on stop.
- **Verify.** Owner check OC-9: one GGUF answers on his PC.
- **Done when.** Tests pass on both CIs, pushed, ticked.

### T9.2 Engine pool
- **Files.** `app.py` (`EnginePool`), `tests/test_placement.py`.
- **Steps.** Any number of engine processes; Ollama one instance per GPU group (`CUDA_VISIBLE_DEVICES`, own
  port, shared model folder); llama.cpp per-model devices; pool lists, starts and stops them.
- **Tests.** Fake engines: two Ollama instances get distinct ports and device masks; stop all on exit.
- **Done when.** Tests pass, pushed, ticked; both pinning methods checked by the owner (OC-9).

### T9.3 GPU inventory + fit estimate
- **Files.** `app.py` (`detect_gpus` extended with PCIe link; `estimate_fit(model, ctx, kv_type)`).
- **Steps.** Inventory = detected cards + the owner's ticked cards + CPU; fit = weights + KV cache for context and
  KV type + image encoder + overhead; replaced by measured VRAM from the profile after first load.
- **Tests.** `nvidia-smi` output fixtures (1, 2, 3 cards, mixed sizes); fit estimate against known models within
  10 %.
- **Done when.** Tests pass, pushed, ticked.

### T9.4 `plan_placement()`
- **Files.** `app.py` (PLACEMENT: `Placement`, `plan_placement(models, inventory)` pure), `tests/test_placement.py`.
- **Steps.** One model per GPU when it fits; split only when it fits no single card; CPU only when chosen;
  reasons for anything that can't start (queued, needs swap, won't fit).
- **Tests.** Simulated inventories of 1, 2, 4 and 6 GPUs (24 GB and mixed): 6 local placed one per card on 6
  GPUs; a too-big model split; reasons; never over-commits across two engines.
- **Done when.** Tests pass, pushed, ticked.

### T9.5 Admission control + concurrency
- **Steps.** Before every load check free VRAM on every card across engines; unload LRU only when swapping is
  allowed, else queue with the reason shown; models on different cards run in parallel, on one card queue; cloud
  always parallel within provider rate limits.
- **Tests.** Fake engines: no over-commit; queue reason surfaced; two cards answer concurrently (timing test).
- **Verify.** Owner OC-9: 2 local (one per compute GPU) + 2 cloud at once (R1).
- **Done when.** Tests pass, pushed, ticked.

### T9.6 GGUF library
- **Steps.** Hugging Face search and download of GGUF files (quant choice, size, resume), image-encoder pairing,
  test whether llama.cpp loads Ollama's downloaded blobs.
- **Tests.** Mocked HF API: search results, download resume, mmproj pairing by name.
- **Done when.** Tests pass, pushed, ticked.

### T9.7 Speculative decoding bake-off
- **Depends on.** T9.1, T9.4.
- **Steps.** Roadmap Stage 12 step 6: draft off/on for the 27B on one compute GPU and split over both compute GPUs; draft on the same
  card vs the other compute GPU (GPU only); a few draft lengths; measure tokens/s, first token, acceptance rate, extra
  VRAM and check-set answers (must be identical).
- **Result.** Per-panel Draft model setting, Off by default; best pairing stored in the profile.
- **Verify.** Stress-test report with draft off/on for each pairing (owner's PC).
- **Done when.** Report in the roadmap, setting shipped, pushed, ticked.

### T10.1 Model panels
- **Files.** `app.py` (`Panel` settings, migration), `ui/index.html`, `ui/app.js`, `ui/app.css`,
  `tests/test_panels.py`.
- **Steps.** One open panel by default; Load model picker grouped Local · Ollama / Local · llama.cpp / Cloud; a
  collapsed "+" adds a panel; each shows engine, placement, a VRAM bar and the reason when it can't start; ×
  removes.
- **Tests.** Settings round-trip of N panels; picker grouping from fake engines; placement reason shown.
- **Verify.** Screenshots: 1 panel, 4 panels.
- **Done when.** Tests pass, screenshots sent, pushed, ticked.

### T10.2 Purposes + Consensus
- **Steps.** Purpose per panel (Researcher / Checker / Council member); one Researcher unless consensus is on;
  Consensus Off · Auto · Always.
- **Tests.** Purpose rules (two researchers refused unless consensus); routing of a question by purpose.
- **Done when.** Tests pass, pushed, ticked.

### T10.3 Budgets, panel sets, migration
- **Steps.** D3 sliders per panel with the model's recommended value marked; saved panel sets replace presets;
  v0.3 settings migrate (old presets → panel sets).
- **Tests.** Migration from a v0.3 settings fixture; budgets reach `loop_budget` per panel.
- **Done when.** Tests pass, pushed, ticked.

### T10.4 Regex router removed
- **Steps.** Delete `route()` and its callers; the panels (and later the decision router) decide.
- **Tests.** Grep test: no `route(` left; every former route test rewritten against panels.
- **Done when.** Tests pass, pushed, ticked.

### T10b.1 Router model + decision schema
- **Files.** `app.py` (`ROUTE_SCHEMA`, `Router.decide(question, history)`), `tests/test_router.py`.
- **Steps.** Structured output with probabilities for system, area, type, difficulty, needs, think, council,
  vehicle; small model on CPU by default (Settings → Router → Device), loaded at session start, freed on close.
- **Tests.** Fake backend returning a decision; malformed output → default route; probabilities normalised.
- **Done when.** Tests pass, pushed, ticked.

### T10b.2 Rules over panels + auto-load
- **Depends on.** T9.4, T10.1.
- **Steps.** Rules choose among the owner's panels (easy look-up → fastest capable; hard/diagnosis/off-manual →
  largest with thinking; vision need → a vision panel; council when Consensus is Auto and `council` is yes);
  low confidence → default panel; the placement manager loads the choice.
- **Tests.** Rule table cases; low confidence → default; swap off → picks among loaded models and says so.
- **Done when.** Tests pass, pushed, ticked.

### T10b.3 Small-first escalation
- **Steps.** Escalate to the next bigger panel when the completion check fails after fix-ups, the tool-error rate
  passes a threshold, or the model says it can't answer; shown in the timeline.
- **Tests.** Each trigger with fake backends; no escalation loop past the largest panel.
- **Done when.** Tests pass, pushed, ticked.

### T10b.4 Route chip + Settings → Router + log
- **Steps.** Chip on every answer (system, type, model, think, why); click re-runs with another model or route;
  Settings → Router (on/off, device, model, threshold, escalation); every decision to the Models log
  (`purpose: route`).
- **Tests.** Log entry shape; override recorded; settings validation.
- **Verify.** Screenshot of the chip and the settings page.
- **Done when.** Tests pass, pushed, ticked.

### T10b.5 Routing set
- **Steps.** ~100 questions from the owner's manuals labelled with system, area, type, needs, difficulty;
  confirmed by him; scored by code; the stress test measures routing time on CPU and GPU.
- **Done when.** System ≥ 95 %, type ≥ 90 %, ≤ 2 s on CPU once loaded (owner's PC), recorded in the roadmap.

### T11.1 Claims + Core verification
- **Files.** `app.py` (`CLAIM_SCHEMA`, `extract_claims`, `verify_claim`), `tests/test_council.py`.
- **Steps.** Roadmap Stage 11 protocol steps 1–2: claims with value/unit/range and evidence; a quote counts only
  if that member opened/fetched the source and it matches; a calculation only if Core re-runs it to the same
  result with traced inputs; departures from manual data flagged.
- **Tests.** Fake quote rejected; ballot without a source-open call doesn't count; calculation that doesn't re-run
  rejected; input with no source or assumption rejected; departure without reason flagged.
- **Done when.** Tests pass, pushed, ticked.

### T11.2 Alignment, blind re-check, debate, tally
- **Steps.** Protocol steps 3–6: numeric alignment in code; blind re-check with anonymised verified quotes only;
  evidence-only debate on split claims; flips without new evidence rejected; yields recorded; tally by code
  (evidence × tier × reliability); at most three rounds.
- **Tests.** Every test listed under roadmap Stage 11 "Tests" exists in `tests/test_council.py`, including the
  8-member council on a simulated 6-GPU inventory.
- **Done when.** Tests pass, pushed, ticked.

### T11.3 Progress panel + result views + exports
- **Steps.** Protocol steps 7–8 and 10: one row per member, round x/3, settled/disputed counters, budget bars,
  live debate room, estimate before start, Stop keeps settled claims; agreed view and side-by-side view; Models
  log and exports.
- **Verify.** Screenshots of a scripted 4-member council: agreed and split.
- **Done when.** Tests pass, screenshots sent, pushed, ticked.

### T11.4 Checker purpose; v0.3 code removed
- **Steps.** Checker runs steps 2–3 on the researcher's answer and applies only quoted corrections; delete
  `_two_answers`, `diff_answers`, `_debate`, `vote_supported`, `_review` and their tests.
- **Tests.** Checker applies a quoted correction and ignores an unquoted one; grep test that the old functions are
  gone.
- **Done when.** Tests pass, pushed, ticked; owner check OC-11 added to §2.

### T12.1 Speed pass
- **Steps.** Roadmap Stage 12 items 1–5: stable prompt prefixes, no reloads within a session, compact tool
  results, per-model context/KV choices, lazy imports, installer size and launch time reported per CI build.
- **Tests.** Prefix stability test; no-reload test across 5 requests on a fake engine; CI prints size and launch
  time.
- **Verify.** Stress test against the Stage 0 baseline on the owner's PC: first token ≤ 3 s once loaded, look-ups
  ≤ 10 s.
- **Done when.** Numbers recorded in the roadmap, pushed, ticked.

### T13.1 Acceptance and release
- **Steps.** Write `docs/ACCEPTANCE-v0.4.md` covering every item in roadmap Stage 13; the owner runs it, the
  stress test and the check set; fix what fails (each fix its own tracker line).
- **Release.** Only the owner creates `v0.4.0`; the PR `build/v0.4*` → `main` is opened only when he says.
- **Done when.** The owner signs off in §2.

---

## 5. Branches

- Integration branch: **`build/v0.4-stage2-agentloop`** (all v0.4 work).
- One numbered branch per pushed piece of work: `V4.<N>-<Short-Name>-<sha5>` (history for the owner).
- `main` holds v0.2 plus this guide and the agent rules; v0.4 code reaches `main` only by the owner's PR.

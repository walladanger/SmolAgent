# SmolAgent v0.4 roadmap: an unlocked agent harness

> Picking this up? Read this file first, then `docs/HANDOFF.md` (how the code is laid out and how to work
> with the owner). v0.3 (`docs/roadmap/ROADMAP-v0.3.md`) built the interface; v0.4 rebuilds what sits
> between the interface and the models so the models can use everything they can actually do.

**Status board** (tick when the stage is done, committed and pushed)

- [ ] Stage 0: Logs panel: two telemetry streams, levels, location, exports
- [ ] Stage 1: Real-model test bench and baseline (truth first)
- [ ] Stage 2: The AgentLoop contract and the new harness (D1)
- [ ] Stage 3: Live answers: tokens, thinking, tool activity, Stop
- [ ] Stage 4: Free chat and follow-ups; step cards on demand
- [ ] Stage 5: Vision: models see manual pages, figures and photos
- [ ] Stage 6: More tools: web, calculator, vehicle notes, better manual tools
- [ ] Stage 7: Model profiles and the unlocked specialist prompt
- [ ] Stage 8: Model panels: one model by default, "+" to add more, purposes
- [ ] Stage 9: The council: consensus mode for 2 to N models
- [ ] Stage 10: Speed pass (measured by the bench)
- [ ] Stage 11: Acceptance on the owner's PC and v0.4.0 release

Branch: `build/v0.4` (off `build/v0.3` once the owner accepts v0.3). Current stage pointer: **Stage 0**.
GPU selection and placement get their own session with the owner; nothing here changes GPU behaviour
beyond what Stage 9 needs to schedule local council members.

---

## Goal (owner's words, 2026-11-30 and 2026-12-01)

"Improve the inference capabilities … there's a lot more I expected to do than is currently possible. A lot
of the function doesn't work … enable true LLM inference and let the models act using their full
capabilities." And: "I really want to expand on the consensus idea."

Owner's answers that set the scope:

- He runs **build/v0.3 from source** on his PC (2 × RTX 3090 + RTX 4070, models on NVMe).
- Slow today: startup and general inference. **Model reloads on each launch are accepted**: VRAM is freed
  on close by choice; "if I'm done with my session, I'm done". No keep-loaded mode, and reload time on a
  new session is not a defect to fix.
- Wanted, all of: **free chat and follow-ups**, **models see pages and figures**, **live tokens and
  thinking**, **more tools and web**, a **debug log panel** with two streams, a **models page built from
  model panels**, and a **council** of 2 to N local and cloud models.
- Scope: **car-repair specialist, unlocked**. Not a general assistant, not an MCP host. Within car repair,
  the models get full freedom and every tool that helps.

## What the audit found (build/v0.3 at c0fb08e)

The harness is a thin wrapper round smolagents' `ToolCallingAgent`, with every model call (local
included) going through LiteLLM. It works with the scripted test model, but it blocks most of what real
models can do. Every row below was checked in the code:

| # | Limit today | Where | Effect for the owner |
|---|---|---|---|
| A1 | **No real model has ever run the answer path the UI uses** (`Core.ask(structured=True)`, step cards). v0.3 stages were verified with a scripted fake model; the "real-model check" lines in the v0.3 progress log are still pending. The only real-model run is the CI engine selftest: one plain-text question to `qwen3:0.6b`, on tags or by request. | ROADMAP-v0.3 progress log, `tests/conftest.py` `ScriptedModel`, `_engine_selftest_body` | Unknown failure modes with Qwen/gpt-oss on the real PC: the most likely source of "a lot doesn't work". |
| A2 | The model must write the **whole answer as one big JSON object inside the `final_answer` tool call** (steps, pages, kit, fasteners, detail rows). | `STRUCTURED_PROMPT`, `parse_answer()` | Long nested JSON inside a tool-call argument is a known weak spot for local models (broken or double-encoded JSON); when it breaks, `parse_answer` falls back to a flat "Answer" blob. Every answer spends tokens on JSON instead of reasoning. Stage 1 measures how often this happens on the owner's models. |
| A3 | **Thinking is thrown away.** smolagents' LiteLLM streaming yields only `content` and tool-call deltas, not `reasoning_content`. | smolagents `LiteLLMModel.generate_stream` | No live reasoning; long silent waits. |
| A4 | **No token streaming to the UI.** The app runs `agent.run(stream=True)` but only forwards tool calls and the final answer. Events are `step`, `answer`, `error`. | `Core.ask`, `ChatRun`, `ui/app.js` `realAsk` | Nothing on screen until the whole answer is done; no Stop button. |
| A5 | **Tool images never reach the model.** When a smolagents tool returns an image, `ToolCallingAgent` stores it in `agent.state` and tells the model "Stored 'image.png' in memory". | smolagents `agents.py` (tool result handling) | A vision model can't look at a manual page or figure. It only gets OCR text from `read_page` (capped at 6,000 characters). |
| A6 | **Three tools only**: `search_manuals`, `read_page`, `list_manuals`. Web search exists but runs *after* the answer as "web extras", outside the model's control. | `build_agent()`, `web_extras()` | The model can't look things up, calculate, convert units, remember the car, or zoom into a figure. |
| A7 | **Step budget 6 (8 for step cards)**, fixed. | `build_agent()` | Multi-page jobs run out of steps; smolagents then forces an answer from whatever it has. |
| A8 | **Routing by regex** (`OBD_CODE`, `THOROUGH_RE`, `QUICK_RE`) picks Quick or Thorough before the model sees the question. | `route()` | Wrong model for many questions; neither model can hand the question to the other. |
| A9 | **Follow-ups are fragile.** They ride on smolagents' memory, which carries every earlier tool output and the big answer JSON, so context fills fast. At 85 % (or when the answer mode changes) the agent is rebuilt and only `(question[-300:], title + intro[:200])` pairs survive, summarised. | `Core.ask`, `_summarise()` | After a few turns "what torque for that one?" loses what "that" was. |
| A10 | **No speed numbers per answer.** No time to first token, tokens/s or step count is shown or logged per answer (startup timings were added in c0fb08e). | none | Can't tell slow generation from too many steps. |
| A11 | Vision exists only as side features (`vision_box` for orange rings, photo attachments), outside the agent loop. | `vision_box()`, `locate_part()`, `_task_for()` | The model can't decide to look closer. |
| A12 | **The two models never talk to each other.** Consensus: both models answer separately; Python (`diff_answers`) compares the two JSON answers and flags only numbers with the same unit that differ (35 Nm vs 25 Nm). Different procedures, missing steps, part names or conclusions are never compared. Each flagged number goes to a fixed ballot (`DEBATE_PROMPT`): "Version 1 / Version 2", the two cited pages (3,000 characters each), reply `{"keep": 1 or 2, "quote": …}`; a vote counts only with a word-for-word quote; 3 rounds, then a "Models disagree" chip. No tools, no re-research, no discussion, no confidence. Review: one prompt, corrections applied only with a verbatim quote. | `_two_answers`, `diff_answers`, `_debate`, `vote_supported`, `_review` | Most disagreements are invisible to the check; the "debate" is a ballot, not a conversation; silent while it runs. |
| A13 | **LiteLLM sits in every model call**, local too: the app sends `ollama_chat/<model>` to LiteLLM, which forwards it to the engine (`/api/chat` on 11435). Its import takes **7.6 s** in the Windows build (measured in CI run 46580324132; now done in the background at launch). | `build_model()` | Start-up cost, a large dependency, and the layer that drops thinking (A3). |
| A14 | **Logging is a raw print stream.** The installed exe appends every run to one `logs\app.log` forever (no sessions, no rotation, no levels). Run from source, there is **no log file at all**: output goes to the terminal. No record of prompts, responses, tool calls or tokens. | `_ensure_std_streams()` | Nothing to debug "it doesn't work" with. |

Things that are fine and stay: the library (SQLite + BM25 + bge-small + RRF), OCR, the page and figure
service (`render_page_jpeg`, `figure_boxes`, `parse_legend`, `find_figure`, `locate_part`), the engine
(renamed Ollama on 11435, GPU selection, Job Objects), cloud keys in Credential Manager, the HTML UI, the
server and SSE, and the packaging. The verbatim-quote rule (`_quoted`) is kept and reused by the council.

## What stays and what swaps

```
GUI (ui/: unchanged; only the additions the owner asked for)
  │  local HTTP API + SSE events (/api/*)          ← stays
Core: the app's rules ("laws")                      ← stays
  citations must be pages the model opened · word-for-word quote checks · web only when switched on ·
  step-card schema · library/search · page & figure service · engine · settings · logs
  │  AgentLoop contract: run(question, history, model, tools) → events
  │  (delta · thinking · tool_start/tool_end · usage · stats · budget · answer · error)
Harness: the agent loop + model calls               ← the only part that swaps (D1)
  │
Models: engine (Ollama, local GPUs) · OpenAI · Anthropic · Gemini
```

The harness swap needs **no GUI change**: the GUI talks to Core, never to the harness. The GUI only
gains what the owner asked for (logs panel, model panels, live answer/thinking/Stop, council progress), in
its current style. The rules move with Core: they are tools, prompts and checks that any harness calls.

## Decisions (owner to confirm; recommended choice first)

- **D1 Harness.** Two of the blockers are inside smolagents (A3 thinking dropped, A5 tool images
  never shown); the rest (A2, A6–A9, A12) are this app's own choices and get fixed whatever harness runs.
  Candidates, checked 2026-12-01:
  - **(a) Strands Agents SDK** (AWS, Apache-2.0; the owner's fork `walladanger/Strands-harness`). Gives a
    maintained loop, tool registry, streaming events, hooks (feed the Models log), structured output,
    conversation management, and native Anthropic/OpenAI/Gemini providers with reasoning. Its Ollama
    provider streams thinking (upstream main) and sends tool images, but never sends Ollama's `think`
    switch and doesn't manage `num_ctx` (a ~30-line subclass adds both). Costs: core dependencies include
    boto3/botocore, MCP and OpenTelemetry (bigger installer, slower import); its Swarm/Graph don't
    implement the council, which is written here either way. The "Strands harness" package
    (`create_harness`) is a general work agent (files, todos, sub-agents) and isn't needed.
  - **(b) SmolAgent's own loop** (~400 lines) on Ollama's native `/api/chat` plus three small cloud
    adapters. Lightest and exact, but the provider code is ours to maintain.
  - **(c) Keep smolagents** and patch its internals for A3/A5 (fragile across releases).
  - **(d) The owner's DeepSeek harness**: not visible from this session (repo access not granted);
    evaluate once access is given.
  *Recommended:* build the **AgentLoop contract** first (Stage 2 step 1–2), implement it on **(a)
  Strands** with the Ollama subclass, and keep **(b)** as the fallback behind the same contract. Stage 2
  is done only if the bench shows on the owner's PC: thinking streamed and switchable, a page image
  actually seen by his vision model, start-up no slower than today, every bench case at least as good as
  baseline. **smolagents and LiteLLM are removed** in either case (no 7.6 s import; Strands has its own
  Anthropic/OpenAI/Gemini providers).
- **D2 Answer format.** *Recommended:* the model answers in Markdown with citations, streamed. When the
  answer is a procedure or a diagnosis, a second short call with **structured outputs** (`format` = the
  step-card JSON schema, so the JSON is always valid) turns it into step cards while the owner is already
  reading the streamed text. Citations are checked against the pages the model actually opened (as now).
  *Alternative:* the model calls a `show_steps` tool with the schema.
- **D3 Step budget.** *Recommended:* 24 tool rounds per answer, shown in the UI; when the budget runs out
  the model is asked for its best answer and the UI offers **Keep going**.
- **D4 Thinking.** *Recommended:* streamed into a collapsible "Thinking" panel above the answer, collapsed
  once the answer starts; kept in the chat file and the Models log; never sent back to the model on later
  turns (saves context).
- **D5 Web.** *Recommended:* `web_search` and `fetch_page` are offered to the model **only while a Web
  switch is on**, so "both off = never goes online" still holds. Web facts are marked as web, never as
  manual.
- **D6 Log exports.** *Recommended:* Markdown, PDF, Word (.docx), Excel (.xlsx), CSV, HTML, plain text
  and JSON Lines. PDF through PyMuPDF (already bundled); .docx and .xlsx need two small pure-Python
  packages (`python-docx`, `openpyxl`).
- **C1 Council agreement (3+ members).** *Recommended:* a claim is settled by evidence, not headcount:
  it stands when it has a word-for-word manual quote and no member has an unanswered contradicting quote.
  Headcount only breaks ties between two quoted versions. *Alternative:* every member must confirm every
  claim (unanimous).
- **C2 Council final answer.** *Recommended:* written by the member whose answer had the most claims
  confirmed by others, using only settled claims, and marked "agreed by N of N". *Alternative:* a chosen
  chair model writes it.
- **C3 Council timing.** *Recommended:* each debate round gets a time budget (default 3 minutes) and a
  tool budget (default 8 calls per member); the progress panel shows both counting down.
- **C4 Anonymous review.** *Recommended:* members see each other as "Answer A/B/C", never model names,
  during review and debate (names shown to the owner only).

---

## How to use this document

Same rules as v0.3: work the stages in order; each lists goal, files, steps, tests, Done when. A stage is
done when every Done-when line is true, `pytest` is green, the bench has been run (Stage 1 onwards), and
the work is committed and pushed. Then tick the status board, move the pointer, add a progress-log line,
commit `docs(roadmap): stage N done`, push. Record new calls under Decisions as `Ruling:` with the reason.
Stop and ask only for something irreversible (user data, releases, pushing to `main`).

## Conventions

- Single-file Python stays: `app.py`. UI stays vanilla HTML/CSS/JS in `ui/`. No build step.
- Python 3.12. Dependencies: **smolagents and LiteLLM are removed** in Stage 2; D1 (a) adds
  `strands-agents[ollama,anthropic,openai,gemini]`; D6 adds `python-docx` and `openpyxl`.
- Nothing outside the harness imports the harness library: Core, tools, council and GUI see only the
  AgentLoop contract, so the harness can be swapped again without touching them.
- Windows first; Linux CI must pass. Never hard-code GPUs (`detect_gpus()` + `resolve_gpus()`).
- API keys never reach a log, an export or a chat file (redacted at the logger).
- Every commit ends with the two trailer lines from the session's system reminder.
- Owner preferences: terse updates, show working output, whole files never partial edits, ask at each
  important stage.

---

## Stage 0: Logs panel: two telemetry streams, levels, location, exports  [ ]

**Goal.** One place to see what the app and the models actually did, per session, at the detail the owner
picks, exportable. Everything later (bench, new loop, council) reports into it.

**Files.** `app.py` (LOGGING section: `Telemetry`; SERVER: `/api/logs/*`), `ui/index.html`, `ui/app.js`,
`ui/app.css` (Settings → **Logs**, collapsible), `requirements.txt` (D6), `tests/test_logs.py`.

**Steps.**
1. Two streams, each its own JSON Lines file per session:
   - **App**: start-up phases and timings, settings changes, indexing, engine start/stop/download, model
     load/unload with times, server requests (method, path, status, ms), UI actions, warnings, errors with
     tracebacks.
   - **Models**: per request: model, provider, role, options (`num_ctx`, think), prompt and messages,
     streamed reply, thinking, tool calls with arguments and results, images sent (as thumbnails/refs),
     tokens in/out, time to first token, tokens/s, load time, errors; council messages (Stage 9).
2. Levels per stream, chosen separately: **Off · Errors · Normal · Detailed · Everything**. Normal = one
   line per event with timings; Detailed adds arguments and short results; Everything adds full prompts,
   replies, thinking and tool output.
3. Sessions: one folder per app run, `logs/<yyyy-mm-dd_hh-mm-ss>/app.jsonl` + `models.jsonl`. Keep the
   last N sessions or N MB (setting). Works the same from source and from the exe (fixes A14). Stdout and
   stderr still go to the console from source and into the App stream from the exe.
4. **Save location**: folder picker in the panel (default `%LOCALAPPDATA%\SmolAgent\logs`), moved
   safely when changed.
5. Panel: session list (newest first, size, duration); a viewer with stream tabs, level filter, text
   search, live tail for the current session; **Open folder**; **Clear old sessions**.
6. **Export** a session or a filtered view (D6): Markdown, PDF, Word, Excel, CSV, HTML, text, JSON Lines.
   Both streams in one export are merged by time with a stream column.
7. Redaction: API keys, tokens and the per-run UI token are masked before anything is written.

**Tests.** Levels filter what is written per stream; a session folder per run; retention deletes the
oldest; location change moves files; each export format opens (PDF page count, .docx paragraphs, .xlsx
rows, CSV header); a key set in settings never appears in any file.

**Done when.** From source and from the exe, a session's App and Models logs appear in Settings → Logs
and export to every format.

## Stage 1: Real-model test bench and baseline (truth first)  [ ]

**Goal.** Know exactly what works with real models on the owner's PC, and how fast, before changing the
harness. Every later stage is judged by this bench.

**Files.** `app.py` (ENTRY: `--bench`; SERVER: `POST /api/bench`), `bench/questions.json`, `ui/app.js`
(Settings → Engine → **Run benchmark**), `.github/workflows/build-windows.yml` (engine-smoke job),
`tests/test_bench.py`.

**Steps.**
1. `bench/questions.json`: about 20 cases over the owner's manuals, each with the question, mode,
   expected manual/pages where known, and checks: brake pads (how-to), front caliper torque (look-up),
   P0300 misfire (diagnosis), a two-turn follow-up ("…and the torque for the carrier?"), a photo question
   (needs a vision model), a question the manuals don't cover, a long multi-manual job, and a few cases
   with a known right answer that single models tend to get wrong (for the council in Stage 9). The owner
   adds one case for **each function he found broken** (asked for at the start of this stage).
2. `SmolAgent.exe --bench [--roles current|all-installed] [--cases …]`: runs the cases through the real
   `Core.ask` and records per case, from the Models log (Stage 0): wall time, time to first token, model
   load time, tool calls, steps, tokens in/out, tokens/s, answer kind, JSON parse success, citations
   valid, cited pages actually opened, right/wrong where the answer is known, errors.
3. Writes `bench/<date>.json` and a one-page `<date>.html` report (table + the answers) beside the logs,
   opened when done. The Settings button runs the same thing with a progress bar.
4. CI: the `engine-smoke` job runs `--bench --cases smoke` with `qwen3:0.6b` on CPU: catches harness
   breakages that only a real model shows (tool-call format, thinking tags, streaming).
5. Owner runs it once on build/v0.3 → `docs/bench/baseline-v0.3.md` (the numbers, and every failure
   becomes a numbered issue in this file's progress log).

**Tests.** Bench runner with the fake Ollama (`tests/fake_ollama.py`): records times, counts tool calls,
flags an invalid citation and a JSON parse failure; report file written.

**Done when.** The owner's baseline report is committed; every broken function he named has a bench case.

## Stage 2: The AgentLoop contract and the new harness (D1)  [ ]

**Goal.** One agent loop behind a contract the app owns (D1): streaming, thinking, tool images, timings,
parallel tools, budgets, cancel. Same `Core.ask` events so the GUI keeps working during the switch.

**Files.** `app.py` (AGENT, CORE, CLOUD), `tests/test_loop.py`, `tests/fake_ollama.py`, `tests/fake_cloud.py`.

**Steps.**
1. The contract (owned by the app, no harness types leak out): `Backend.chat(messages, tools, think,
   images, format, options, stream) -> Iterator[Delta]` where a `Delta` is `content` / `thinking` /
   `tool_calls` / `done(usage, timings)`; `AgentLoop.run(...) -> Iterator[Event]` as in step 3.
   - With D1 (a): the contract is implemented on Strands (`Agent` with the app's tools, hooks mapped to
     events and the Models log, streaming via its async event iterator). Ollama goes through a subclass of
     Strands' `OllamaModel` that adds `think` per request and always sends the model's `num_ctx` and
     `keep_alive: -1` (a different `num_ctx` makes Ollama reload the model); it also moves tool images
     to a following `role: user` message if the bench shows the owner's vision model ignores images on
     tool messages. Cloud uses Strands' Anthropic/OpenAI/Gemini providers.
   - With D1 (b): `OllamaBackend` on `POST /api/chat` (`stream`, `think`, `tools`, `keep_alive: -1`,
     `options.num_ctx`, images as base64; reads `message.thinking`, `message.tool_calls`,
     `prompt_eval_count/eval_count/*_duration`) and `OpenAIBackend`, `AnthropicBackend`, `GeminiBackend`
     (streaming HTTPS with tools, images, reasoning and JSON-schema output). Keys from Credential Manager.
2. `Tool` registry: name, description, JSON-schema parameters, `run(args, ctx) -> ToolResult(text,
   images=[], refs=[])`, `needs_vision`, `needs_web`. Port `search_manuals`, `read_page`, `list_manuals`.
   Tools are plain app functions; the harness adapter wraps them.
3. `AgentLoop.run(question, history, model) -> Iterator[Event]`:
   - builds messages (system prompt, compacted history, question, attachments);
   - streams one model turn, forwarding `delta`/`thinking` events;
   - runs the turn's tool calls **in parallel** (thread pool, max 4), forwards `tool_start`/`tool_end`;
   - feeds results back (text as `role: tool`; images where the model's chat template shows them: on the
     tool message, or a following `role: user` message; the bench checks which works per model);
   - stops on a turn with no tool calls (that text is the answer), on the budget (D3: asks once for the
     best answer, emits `budget`), or on **cancel** (an event flag checked between deltas; the HTTP stream
     is closed);
   - emits `usage` per turn and a final `stats` (time to first token, total, tokens/s, tool calls, load);
   - writes every request and reply to the Models log at its level.
4. Text-format tool calls: some models put a tool call in the text (`<tool_call>{…}</tool_call>`, bare
   JSON). Parse those as a fallback, so a model with a weak template still works.
5. Switch `Core.ask` and the existing review/consensus paths to `AgentLoop`. Keep `Event` kinds
   `step`/`answer`/`error` so the v0.3 UI still works; add `delta`, `thinking`, `tool_start`,
   `tool_end`, `usage`, `stats`, `budget`. Remove smolagents and LiteLLM (requirements, spec hidden
   imports, warm-up, selftest) once nothing imports them.
6. `ChatSession` keeps the real message list (tool results compacted to a summary line after the turn,
   thinking dropped), not `(question, title)` pairs.

**Tests.** Fake Ollama streams content, thinking and tool calls (including two calls in one turn and a
text-format call); images reach the next request; budget stop; cancel stops mid-stream; `num_ctx` is on
every request; each cloud adapter maps text, thinking, tool calls and usage from recorded streams.
Bench: no case worse than baseline.

**Done when.** All answers go through `AgentLoop`; smolagents and LiteLLM are gone; the bench on the
owner's PC shows thinking streamed and switchable, a page image actually seen by his vision model,
exact tokens/s per answer, start-up no slower than today, and no case worse than baseline. If the
Strands implementation misses any of these, the (b) implementation replaces it behind the same contract.

## Stage 3: Live answers: tokens, thinking, tool activity, Stop  [ ]

**Goal.** The owner sees the model work as it happens.

**Files.** `ui/app.js`, `ui/app.css`, `ui/index.html`, `app.py` (SERVER: `/api/stop`), tests.

**Steps.**
1. SSE `delta` events append to the answer bubble and render Markdown incrementally (headings, lists,
   tables, code; citations `(File.pdf, p.N)` become page links as they appear).
2. `thinking` events stream into a collapsible **Thinking** panel (D4), collapsed when answer text starts;
   "Thought for 14 s" label.
3. Tool timeline under the bubble: "Searching *front caliper bolt torque*… 8 hits", "Reading
   Brake_System.pdf p.40", "Looking at figure 3 on p.40" (Stage 5), each with its time.
4. **Stop** button (Esc also) → `POST /api/stop` → the loop's cancel flag; the partial answer is kept and
   marked "stopped".
5. Footer per answer: model, total time, time to first token, tokens/s, tool calls, load time
   (only when a load happened).
6. Budget reached → **Keep going** button (continues the same turn with a fresh budget).

**Tests.** Server: stop ends the run and keeps partial text; events order. UI: demo mode replays a
recorded event stream (deltas, thinking, tools) so it can be checked without a GPU.

**Done when.** First words appear on screen while the model is still writing; Stop works mid-answer.

## Stage 4: Free chat and follow-ups; step cards on demand  [ ]

**Goal.** Talk to the models normally. Step cards appear when the answer is a job, without forcing every
answer into JSON (D2).

**Files.** `app.py` (prompt, `cards_from_answer()`, `ChatSession`), `ui/app.js`, tests.

**Steps.**
1. Default answer = streamed Markdown with citations. The model can answer, explain, ask back ("Which
   engine code, CCZA or CDAA?"), or disagree.
2. After a how-to or diagnosis answer: `cards_from_answer(markdown, pages_read)` runs a structured-output
   call (`format` = the step-card schema from today's `STRUCTURED_PROMPT`, temperature 0). Output is
   always valid JSON; `parse_answer`'s checks (pages exist, page opened or "unverified") still apply. The
   UI swaps the streamed text for step cards when they arrive, with a "Show as text" toggle.
3. Follow-ups use the real message history (Stage 2 step 6). "That", "it", "the other side" resolve
   because the earlier tool results and answer are in context (compacted).
4. Context: when the history passes 70 % of `num_ctx`, the oldest turns are summarised in the background
   between turns (not in the middle of the owner's next question).
5. Routing: the regex router (A8) goes. Which model answers is decided by the model panels (Stage 8).

**Tests.** Schema pass returns cards from a markdown answer (fake Ollama checks `format` is sent); a
follow-up's request contains the earlier turn; a clarifying question ends the turn without cards.

**Done when.** Bench: follow-up case passes, JSON parse failures = 0, how-to answers still get cards.

## Stage 5: Vision: models see manual pages, figures and photos  [ ]

**Goal.** A vision-capable model looks at the real page and figures, decides where to look closer, and
places the orange markup itself.

**Files.** `app.py` (tools, page service), `ui/app.js` (markup from tool results), tests.

**Steps.**
1. `view_page(file, page)`: the rendered page as a JPEG (long side 1,600 px) plus its OCR text. Only
   offered when the model has the `vision` capability (`/api/show`, or the cloud model's spec);
   otherwise `read_page` text only.
2. `view_figure(file, page, figure)`: the figure crop from `figure_boxes()` at 2× with its legend
   (`parse_legend()`); `zoom(file, page, x, y, w, h)` for any region (fractions of the page).
3. `mark_part(file, page, x, y, w, h, note)`: the model's own box for the orange ring. Replaces the
   separate `vision_box` call when the answering model can see; the arrow/legend locator stays as the
   fallback for text-only models.
4. Image budget per turn (default 4 images, older images in history replaced by "[image of p.40 shown
   earlier]") so context doesn't fill with pixels.
5. Photo attachments go to the vision model with the instruction to compare against manual figures via
   `view_figure`.

**Tests.** Images arrive on the request after `view_page`; non-vision model isn't offered the tool;
budget replaces old images; `mark_part` boxes reach the step's markup data.

**Done when.** Bench photo case passes with the owner's vision model; markup on the brake-pad case comes
from `mark_part`.

## Stage 6: More tools  [ ]

**Goal.** Everything a repair specialist would reach for, chosen by the model.

**Steps.**
1. Web (D5): `web_search(query)` (existing `WebSearch`: DuckDuckGo or Brave) and `fetch_page(url)`
   (existing `WebSearch.fetch` with its robots check, text extracted, 8,000 characters). Add a guard that
   refuses private, loopback and link-local addresses (after DNS resolution and on every redirect), since
   the model now chooses the URLs. Answers mark web facts as web. "Web extras" becomes a prompt hint
   instead of a separate pipeline.
2. `calculate(expression)`: safe arithmetic (AST whitelist) and unit conversion (Nm/lb-ft/in-lb, bar/psi,
   °C/°F, mm/in, L/qt), so torque and capacity conversions are exact.
3. Vehicle notes: `remember(fact)` / `recall()`: per-car facts the owner confirms (VIN, engine and gearbox
   codes, mileage, jobs done, parts fitted) in `%LOCALAPPDATA%\SmolAgent\vehicles\<name>.json`, shown and
   editable in Settings; injected at the top of every chat. The model asks before saving.
4. Manual tools: `search_manuals(query, manual=None, k)` with a manual filter; `read_pages(file, from, to)`
   for runs of pages; `find_in_manual(file, text)` exact-phrase search; `table(file, page)` returns a page's
   torque/fastener tables as rows (PyMuPDF `find_tables`).
5. Tool availability shown in Settings → Tools (on/off per tool), so the owner can see and limit what the
   model may do.

**Tests.** Each tool with fixtures; web tools absent while both Web switches are off; calculator rejects
non-arithmetic; notes survive a restart.

**Done when.** Bench cases for web tips, unit conversion and remembered engine code pass.

## Stage 7: Model profiles and the unlocked specialist prompt  [ ]

**Goal.** Each model runs with settings that suit it, under a prompt that frees it to work like an expert.

**Steps.**
1. Profiles from `/api/show` (capabilities, context length, family, template) and the cloud model specs,
   plus a small table of known families (Qwen3, gpt-oss, Gemma, Mistral, Llama, GPT, Claude, Gemini):
   recommended temperature/top_p/top_k, how thinking is switched (`think: true/false` vs
   `"low"|"medium"|"high"`), max useful context, tool-call reliability. Shown on each model panel
   (Stage 8); overridable per model.
2. System prompt rewrite: a VW/Audi-literate repair specialist; manuals are the authority for specs and
   procedures and are always cited; general knowledge and web are allowed and labelled; ask when the car or
   job is ambiguous; say plainly when the manuals don't cover something; use tools freely (search more than
   once, open pages, look at figures). Kept short and stable (prefix caching, Stage 10).
3. Thinking per model and per question: the owner's toggle plus an automatic "think harder" for diagnosis
   and multi-system jobs.

**Done when.** Bench: no model-specific failures (thinking tags in answers, ignored tools, wrong
think switch) on the owner's installed models.

## Stage 8: Model panels: one model by default, "+" to add more, purposes  [ ]

**Goal.** The owner's layout for Settings → Models → Custom (2026-12-01): start with one model that does
everything; add more with "+"; give them purposes; switch on consensus.

**Files.** `ui/index.html`, `ui/app.js`, `ui/app.css`, `app.py` (SETTINGS: `models: list[ModelSlot]`,
migration from Thorough/Quick/check_model), tests.

**Steps.**
1. Default: **one open model panel**. Its **Load model** drop-down lists every usable model in two groups,
   **Local** (installed in the engine, with size and fit badge) and **Cloud** (models of every provider
   with a saved key), like most chat apps. That one model does everything: no checker, no routing.
2. Under it, a **collapsed panel with a "+"**. Clicking "+" opens it as a second model panel (same
   drop-down, local or cloud, same choices and effect) and a new collapsed "+" panel appears below it.
   Repeat for 3, 4 … N models. Each open panel has a remove (×) button.
3. With two or more models, each panel shows a **Purpose** drop-down: **Researcher** (answers),
   **Checker** (checks the researcher's answer against the cited pages with the same tools, corrections
   only with a page quote), **Council member** (Stage 9). Exactly one Researcher unless consensus is on.
   This is still single-model mode: one model answers, the others check.
4. A **Consensus** switch (also reachable from the purpose drop-down) turns every panel into a council
   member: true multi-model mode (Stage 9). Off again restores the previous purposes.
5. Each panel shows the model's profile (Stage 7), think setting, context size, and where it runs
   (GPU/CPU/cloud). GPU assignment UI waits for the owner's GPU session.
6. Presets become saved panel sets; v0.3 settings (Thorough/Quick/check_model/check_mode) migrate to
   panels on first start.

**Tests.** Settings migration; panel add/remove/purpose round-trips through `/api/settings`; only one
Researcher allowed outside consensus; drop-down lists local and cloud groups (fake engine + saved key).

**Done when.** The owner can build a 1-model, a researcher + checker, and a 3-model council set-up in
the UI, and each answers.

## Stage 9: The council: consensus mode for 2 to N models  [ ]

**Goal.** The owner's design (2026-12-01): every member researches and answers, every member checks the
others' sources, they talk only to settle disagreements, up to three rounds, a model yields when the
evidence says it is wrong, and the owner watches it happen. Built on the Stage 2 loop and Stage 6 tools.

**Why the safeguards below.** Published results are mixed: majority voting alone accounts for most of
the gains usually credited to multi-agent debate, and debate can lower accuracy when models give up
right answers under peer pressure or a weaker model joins. What helps: models from different families,
and evidence the members can check themselves. The manuals give this app that evidence, so the council
is built as **verification with a page quote**, not persuasion. The bench measures single model vs
majority vote vs council on the owner's own questions before the council becomes a default anywhere.

**Files.** `app.py` (COUNCIL section: `Council`, `Claim`, prompts), `ui/app.js`/`app.css` (council
progress panel and final view), `tests/test_council.py`.

**Protocol.**
1. **Independent research (parallel).** Each member runs the full agent loop alone: no member sees
   another's work. Output: its answer, plus a structured list of **claims** (structured-output call):
   each claim is one checkable statement (a value with unit, a part, a step, a conclusion) with its
   citation(s) and the member's confidence (0–100, rescaled per model because raw confidences run high).
2. **Cross-review (parallel).** Each member gets the other answers, anonymised as Answer A/B/C (C4), and
   must mark every claim of every other answer: **confirmed** (with a word-for-word quote), **contradicted**
   (quote + what the page says instead), **not on the cited page**, or **can't check**. A mark counts only
   if the reviewer **actually opened the cited page with a tool call** during this review (the loop
   records which pages each member opened) and the quote passes `_quoted()`. "I agree" without opening
   the source counts as "can't check".
3. **Tally.** Per claim (C1): settled when it has a valid confirming quote and no unanswered
   contradicting quote; disputed otherwise. If nothing is disputed → step 6.
4. **Debate (only stage where members talk).** A shared debate room per round, limited to the disputed
   claims. Members take turns posting messages to each other; every message must carry evidence (a page
   quote, a new search result, a figure) or a yield. Members may research more with their tools during
   the round. Time and tool budgets per round (C3). Rules in the prompt, enforced by the orchestrator:
   - **Yield** when another member's page quote contradicts your claim and you have no quote that
     supports yours, or your confidence after reading the evidence is low and theirs is backed: post
     "I withdraw X because p.N says Y". Holding a position with no evidence is not allowed; nor is
     agreeing without evidence. Yields are recorded and shown.
   - No arguing for the sake of it: a member with nothing new posts "no new evidence" and stops.
5. **Revise and re-review.** After the round each member revises (or keeps) its answer and claims; back to
   step 2 for the changed claims. **At most three rounds.**
6. **Result.**
   - All claims settled → one final answer (C2) marked "Agreed by N of N", each claim with its page and
     who confirmed it; yields listed ("Answer B withdrew 25 Nm: p.41 says 35 Nm").
   - Still disputed after round 3 → **all surviving answers side by side**, disputed claims highlighted,
     each side's quotes and pages shown, settled claims shared above them.
7. **Progress panel** (it can take minutes, cloud included): one row per member (model, local/cloud,
   phase: researching · reviewing B · debating · revising · done), pages opened, tokens and time;
   overall phase and **round x / 3**; claims settled / disputed counter; time budget bar; the live debate
   room (expandable) with members' messages streaming; Stop (keeps what is settled so far).
8. **Scheduling.** Cloud members run in parallel. Local members run in parallel only when they fit in
   VRAM together; otherwise they take turns per phase (a swap costs a model load, shown in the panel).
   GPU placement details follow the owner's GPU session.
9. **Checker mode on the same machinery.** Purpose = Checker (Stage 8) runs steps 2–3 once on the
   researcher's answer, with tool access, and applies only quoted corrections (replaces `_review`).
   `_two_answers`, `diff_answers`, `_debate`, `vote_supported` and `DEBATE_PROMPT` are removed once the
   council passes the bench.
10. Everything (claims, marks, debate messages, yields, timings, tokens per member) goes to the Models
    log (Stage 0) and is exportable.

**Tests.** Fake backends for 3 members: claim extraction; a review mark without a page-open tool call
doesn't count; a fake quote is rejected; tally rules (C1) incl. tie-break; a member with a contradicted,
unquoted claim yields; three-round cap then side-by-side result; anonymisation (no model names in member
prompts); Stop keeps settled claims; local members queued when they don't fit.

**Done when.** Bench: the council runs with 2 and 3+ members (local + cloud), the progress panel shows
every phase live, and the report compares single model, majority vote and council on accuracy and time.

## Stage 10: Speed pass (measured by the bench)  [ ]

**Goal.** Faster first words and faster whole answers on the owner's PC, from the Stage 1 baseline
(e.g. first token ≤ 3 s once a model is loaded; look-ups ≤ 10 s). Reloading models on a new session is
accepted (see Goal) and not a target.

**Steps.**
1. Prompt-prefix caching: system prompt and tool list byte-identical between turns and chats; history
   edits only append, so Ollama reuses the KV cache (prompt eval time drops on every turn after the first).
2. Never trigger reloads within a session: same `num_ctx`, KV type and GPU set on every request to a model
   (audit all calls: chat, cards, summaries, vision, council).
3. Compact tool results (snippets trimmed, page text cut to what matters) and keep the image budget.
4. Context size per model chosen so the model and its KV cache fit where it runs (flash attention + q8_0
   KV where it fits) instead of spilling to CPU. GPU-specific choices wait for the owner's GPU session.
5. Startup: keep c0fb08e's warm-up (pointed at whatever the harness imports); report installer size and
   launch-to-interface time per build in CI, and trim heavy imports the harness pulls in but never uses.

**Done when.** Bench shows the targets met, or the report says which hardware limit stops them.

## Stage 11: Acceptance on the owner's PC and v0.4.0 release  [ ]

Owner runs the bench and a short checklist (`docs/ACCEPTANCE-v0.4.md`, written in this stage): logs panel
and exports, live streaming, Stop, thinking panel, a follow-up chain, a photo question, a web question,
unit conversion, vehicle notes, model panels, checker, a council of 3+ with a disputed claim. Release:
owner creates `v0.4.0` in the GitHub UI (tag pushes are blocked for agents); PR `build/v0.4` → `main` only
when he says so.

---

## References for the council design

- Karpathy, *llm-council* (2025): parallel answers, anonymised peer ranking, a chair model synthesises.
  https://github.com/karpathy/llm-council
- Choi, Zhu, Li, *Debate or Vote* (NeurIPS 2025): majority voting accounts for most debate gains.
  https://arxiv.org/abs/2508.17536
- Wynn et al., *Talk Isn't Always Cheap* (2025): debate can lower accuracy; correct → incorrect flips under
  peer reasoning. https://arxiv.org/abs/2509.05396
- Chen, Saha, Bansal, *ReConcile* (ACL 2024): diverse model families, confidence-weighted voting with
  rescaling. https://arxiv.org/abs/2309.13007
- Jeong et al., *Tool-MAD* (2026): debaters with retrieval tools for fact verification.
  https://arxiv.org/abs/2601.04742

## Progress log

| Date | Stage | Commits | Notes |
|---|---|---|---|
| 2026-12-01 | plan | c3068a5 | Audit of build/v0.3 at c0fb08e; owner scope answers recorded. Installer/startup work landed in c0fb08e on build/v0.3. |
| 2026-12-01 | plan | (this commit) | Owner review: model reload per session accepted (not a defect); GUI stays (harness swap is behind the AgentLoop contract); added Stage 0 Logs panel, Stage 8 model panels, Stage 9 council (2–N models); D1 now compares Strands / own loop / smolagents / DeepSeek harness (pending access), recommends Strands behind the contract with the own loop as fallback; smolagents and LiteLLM removed either way; decisions D6, C1–C4 added. |

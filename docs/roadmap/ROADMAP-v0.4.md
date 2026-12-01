# SmolAgent v0.4 roadmap: an unlocked agent harness

> Picking this up? Read this file first, then `docs/HANDOFF.md` (how the code is laid out and how to work
> with the owner). v0.3 (`docs/roadmap/ROADMAP-v0.3.md`) built the interface; v0.4 rebuilds what sits
> between the interface and the models so the models can use everything they can actually do.

**Status board** (tick when the stage is done, committed and pushed)

- [ ] Stage 0: Real-model test bench and baseline (truth first)
- [ ] Stage 1: SmolAgent's own agent loop on the native Ollama API
- [ ] Stage 2: Live answers: tokens, thinking, tool activity, Stop
- [ ] Stage 3: Free chat and follow-ups; step cards on demand
- [ ] Stage 4: Vision: models see manual pages, figures and photos
- [ ] Stage 5: More tools: web, calculator, vehicle notes, better manual tools
- [ ] Stage 6: Model profiles and the unlocked specialist prompt
- [ ] Stage 7: Two-model work on the new loop (hand-off, review, consensus)
- [ ] Stage 8: Speed pass (measured by the bench)
- [ ] Stage 9: Acceptance on the owner's PC and v0.4.0 release

Branch: `build/v0.4` (off `build/v0.3` once the owner accepts v0.3). Current stage pointer: **Stage 0**.

---

## Goal (owner's words, 2026-11-30)

"Improve the inference capabilities … there's a lot more I expected to do than is currently possible. A lot
of the function doesn't work … enable true LLM inference and let the models act using their full
capabilities."

Owner's answers that set the scope:

- He runs **build/v0.3 from source** on his PC (2 × RTX 3090 + RTX 4070, models on NVMe).
- Slow today: **startup, model loading and general inference**. VRAM is **freed on close** (no
  keep-loaded mode).
- Wanted, all of: **free chat and follow-ups**, **models see pages and figures**, **live tokens and
  thinking**, **more tools and web**.
- Scope: **car-repair specialist, unlocked**. Not a general assistant, not an MCP host. Within car repair,
  the models get full freedom and every tool that helps.

## What the audit found (build/v0.3 at c0fb08e)

The harness is a thin wrapper round smolagents' `ToolCallingAgent`. It works with the scripted test model,
but it blocks most of what real models can do. Every row below was checked in the code:

| # | Limit today | Where | Effect for the owner |
|---|---|---|---|
| A1 | **No real model has ever run the answer path the UI uses** (`Core.ask(structured=True)`, step cards). v0.3 stages were verified with a scripted fake model; the "real-model check" lines in the v0.3 progress log are still pending. The only real-model run is the CI engine selftest: one plain-text question to `qwen3:0.6b`, on tags or by request. | ROADMAP-v0.3 progress log, `tests/conftest.py` `ScriptedModel`, `_engine_selftest_body` | Unknown failure modes with Qwen/gpt-oss on the real PC: the most likely source of "a lot doesn't work". |
| A2 | The model must write the **whole answer as one big JSON object inside the `final_answer` tool call** (steps, pages, kit, fasteners, detail rows). | `STRUCTURED_PROMPT`, `parse_answer()` | Long nested JSON inside a tool-call argument is a known weak spot for local models (broken or double-encoded JSON); when it breaks, `parse_answer` falls back to a flat "Answer" blob. Every answer spends tokens on JSON instead of reasoning. Stage 0 measures how often this happens on the owner's models. |
| A3 | **Thinking is thrown away.** smolagents' LiteLLM streaming yields only `content` and tool-call deltas, not `reasoning_content`. | smolagents `LiteLLMModel.generate_stream` | No live reasoning; long silent waits. |
| A4 | **No token streaming to the UI.** The app runs `agent.run(stream=True)` but only forwards tool calls and the final answer. Events are `step`, `answer`, `error`. | `Core.ask`, `ChatRun`, `ui/app.js` `realAsk` | Nothing on screen until the whole answer is done; no Stop button. |
| A5 | **Tool images never reach the model.** When a smolagents tool returns an image, `ToolCallingAgent` stores it in `agent.state` and tells the model "Stored 'image.png' in memory". | smolagents `agents.py` (tool result handling) | A vision model can't look at a manual page or figure. It only gets OCR text from `read_page` (capped at 6,000 characters). |
| A6 | **Three tools only**: `search_manuals`, `read_page`, `list_manuals`. Web search exists but runs *after* the answer as "web extras", outside the model's control. | `build_agent()`, `web_extras()` | The model can't look things up, calculate, convert units, remember the car, or zoom into a figure. |
| A7 | **Step budget 6 (8 for step cards)**, fixed. | `build_agent()` | Multi-page jobs run out of steps; smolagents then forces an answer from whatever it has. |
| A8 | **Routing by regex** (`OBD_CODE`, `THOROUGH_RE`, `QUICK_RE`) picks Quick or Thorough before the model sees the question. | `route()` | Wrong model for many questions; neither model can hand the question to the other. |
| A9 | **Follow-ups are fragile.** They ride on smolagents' memory, which carries every earlier tool output and the big answer JSON, so context fills fast. At 85 % (or when the answer mode changes) the agent is rebuilt and only `(question[-300:], title + intro[:200])` pairs survive, summarised. | `Core.ask`, `_summarise()` | After a few turns "what torque for that one?" loses what "that" was. |
| A10 | **No speed numbers per answer.** No time to first token, tokens/s, load time or step count is shown or logged per answer (startup timings were added in c0fb08e). | none | Can't tell slow generation from slow loading from too many steps. |
| A11 | Vision exists only as side features (`vision_box` for orange rings, photo attachments), outside the agent loop. | `vision_box()`, `locate_part()`, `_task_for()` | The model can't decide to look closer. |
| A12 | Two-model check (review/consensus) and web extras are separate, non-streaming pipelines bolted round the agent. | `_ask_checked`, `_debate`, `_review`, `web_extras` | Slow (two full runs plus a debate) and silent while running. |

Things that are fine and stay: the library (SQLite + BM25 + bge-small + RRF), OCR, the page and figure
service (`render_page_jpeg`, `figure_boxes`, `parse_legend`, `find_figure`, `locate_part`), the engine
(renamed Ollama on 11435, GPU selection, Job Objects), RoleSlots/presets, cloud keys in Credential
Manager, the HTML UI, the server and SSE, and the packaging.

## Decisions (owner to confirm; recommended choice first)

- **D1 Agent loop.** *Recommended:* SmolAgent's own loop (about 400 lines in `app.py`) that talks to
  Ollama's native `/api/chat` (streaming, `think`, `tools`, `images`, `format`, `options`) and to cloud
  providers through LiteLLM's `completion` with the same message shape. Reason: A3, A4, A5 and A10 are all
  inside smolagents' run loop; working round them means subclassing private internals that change between
  releases. smolagents is then no longer needed (smaller installer, faster start). *Alternative:* keep
  smolagents, subclass `LiteLLMModel` to keep reasoning deltas and `ToolCallingAgent` to inject tool
  images (more fragile, no Ollama timings). The app keeps its name either way.
- **D2 Answer format.** *Recommended:* the model answers in Markdown with citations, streamed. When the
  answer is a procedure or a diagnosis, a second short call with Ollama **structured outputs**
  (`format` = the step-card JSON schema, so the JSON is always valid) turns it into step cards, by the Quick
  model, while the owner is already reading the streamed text. Citations are checked against the pages the
  model actually opened (as now). *Alternative:* the model calls a `show_steps` tool with the schema.
- **D3 Step budget.** *Recommended:* 24 tool rounds for Thorough, 10 for Quick, shown in the UI; when the
  budget runs out the model is asked for its best answer and the UI offers **Keep going**.
- **D4 Thinking.** *Recommended:* streamed into a collapsible "Thinking" panel above the answer, collapsed
  once the answer starts; kept in the chat file; never sent back to the model on later turns (saves
  context).
- **D5 Web.** *Recommended:* `web_search` and `fetch_page` are offered to the model **only while a Web
  switch is on**, so "both off = never goes online" still holds. Web facts are marked as web, never as
  manual.

---

## How to use this document

Same rules as v0.3: work the stages in order; each lists goal, files, steps, tests, Done when. A stage is
done when every Done-when line is true, `pytest` is green, the bench has been run (Stage 0 onwards), and
the work is committed and pushed. Then tick the status board, move the pointer, add a progress-log line,
commit `docs(roadmap): stage N done`, push. Record new calls under Decisions as `Ruling:` with the reason.
Stop and ask only for something irreversible (user data, releases, pushing to `main`).

## Conventions

- Single-file Python stays: `app.py`. UI stays vanilla HTML/CSS/JS in `ui/`. No build step.
- Python 3.12. New dependencies: none planned. If D1 is accepted, **smolagents is removed** in Stage 1 and
  LiteLLM stays for cloud roles only.
- Windows first; Linux CI must pass. Never hard-code GPUs (`detect_gpus()` + `resolve_gpus()`).
- Every commit ends with the two trailer lines from the session's system reminder.
- Owner preferences: terse updates, show working output, whole files never partial edits, ask at each
  important stage.

---

## Stage 0: Real-model test bench and baseline (truth first)  [ ]

**Goal.** Know exactly what works with real models on the owner's PC, and how fast, before changing the
harness. Every later stage is judged by this bench.

**Files.** `app.py` (ENTRY: `--bench`; SERVER: `POST /api/bench`), `bench/questions.json`, `ui/app.js`
(Settings → Engine → **Run benchmark**), `.github/workflows/build-windows.yml` (engine-smoke job),
`tests/test_bench.py`.

**Steps.**
1. `bench/questions.json`: about 20 cases over the owner's manuals, each with the question, mode,
   expected manual/pages where known, and checks: brake pads (how-to), front caliper torque (look-up),
   P0300 misfire (diagnosis), a two-turn follow-up ("…and the torque for the carrier?"), a photo question
   (needs a vision model), a question the manuals don't cover, a long multi-manual job. The owner adds one
   case for **each function he found broken** (asked for at the start of this stage).
2. `SmolAgent.exe --bench [--roles current|all-installed] [--cases …]`: runs the cases through the real
   `Core.ask` against the configured engine and roles, and records per case: wall time, time to first
   token (Stage 2+), model load/swap time, tool calls, steps, prompt/eval tokens and tokens/s (from Ollama
   `/api/ps` + the engine log until Stage 1 gives exact timings), answer kind, JSON parse success,
   citations valid, cited pages actually opened, errors.
3. Writes `%LOCALAPPDATA%\SmolAgent\bench\<date>.json` and a one-page `<date>.html` report (table + the
   answers), opened when done. The Settings button runs the same thing with a progress bar.
4. CI: the `engine-smoke` job runs `--bench --cases smoke` with `qwen3:0.6b` on CPU: catches harness
   breakages that only a real model shows (tool-call format, thinking tags, streaming).
5. Owner runs it once on build/v0.3 → `docs/bench/baseline-v0.3.md` (the numbers, and every failure
   becomes a numbered issue in this file's Decisions/progress log).

**Tests.** Bench runner with the fake Ollama (`tests/fake_ollama.py`): records times, counts tool calls,
flags an invalid citation and a JSON parse failure; report file written.

**Done when.** The owner's baseline report is committed; every broken function he named has a bench case.

## Stage 1: SmolAgent's own agent loop on the native Ollama API  [ ]

**Goal.** One agent loop the app fully controls (D1): streaming, thinking, tool images, timings,
parallel tools, budgets, cancel. Same `Core.ask` events so the UI keeps working during the switch.

**Files.** `app.py` (AGENT, CORE), `tests/test_loop.py`, `tests/fake_ollama.py`.

**Steps.**
1. `Backend` interface: `chat(messages, tools, think, images, format, options, stream) -> Iterator[Delta]`
   where a `Delta` is `content` / `thinking` / `tool_calls` / `done(usage, timings)`.
   - `OllamaBackend`: `POST /api/chat` with `stream: true`, `think`, `tools` (JSON schema from the tool
     registry), `keep_alive: -1`, `options.num_ctx` (always the role's value: a different `num_ctx` makes
     Ollama reload the model), images as base64 on the message. Reads `message.thinking`,
     `message.tool_calls`, and `prompt_eval_count/eval_count/*_duration` for exact tokens/s.
   - `CloudBackend`: LiteLLM `completion(stream=True)`, mapping `reasoning_content` deltas to `thinking`.
2. `Tool` registry: name, description, JSON-schema parameters, `run(args, ctx) -> ToolResult(text,
   images=[], refs=[])`, `needs_vision`, `needs_web`. Port `search_manuals`, `read_page`, `list_manuals`.
3. `AgentLoop.run(question, history, role) -> Iterator[Event]`:
   - builds messages (system prompt, compacted history, question, attachments);
   - streams one model turn, forwarding `delta`/`thinking` events;
   - runs the turn's tool calls **in parallel** (thread pool, max 4), forwards `tool_start`/`tool_end`;
   - feeds results back (text as `role: tool`; images as a following `role: user` message with `images`,
     the place every vision model's chat template accepts them);
   - stops on a turn with no tool calls (that text is the answer), on the budget (D3: asks once for the
     best answer, emits `budget`), or on **cancel** (an event flag checked between deltas; the HTTP stream
     is closed).
   - emits `usage` per turn and a final `stats` (time to first token, total, tokens/s, tool calls, load).
4. Text-format tool calls: some models put a tool call in the text (`<tool_call>{…}</tool_call>`, bare
   JSON). Parse those as a fallback, so a model with a weak template still works.
5. Switch `Core.ask` and the two-model paths to `AgentLoop`. Keep `Event` kinds `step`/`answer`/`error`
   so the v0.3 UI still works; add `delta`, `thinking`, `tool_start`, `tool_end`, `usage`, `stats`,
   `budget`. Remove smolagents (requirements, spec hidden imports, selftest) once nothing imports it.
6. `ChatSession` keeps the real message list (tool results compacted to a summary line after the turn,
   thinking dropped), not `(question, title)` pairs.

**Tests.** Fake Ollama streams content, thinking and tool calls (including two calls in one turn and a
text-format call); images reach the next request; budget stop; cancel stops mid-stream; `num_ctx` is on
every request; cloud path maps reasoning deltas. Bench: no case worse than baseline.

**Done when.** All answers go through `AgentLoop`; smolagents is gone (if D1 accepted); bench shows exact
tokens/s per answer.

## Stage 2: Live answers: tokens, thinking, tool activity, Stop  [ ]

**Goal.** The owner sees the model work as it happens.

**Files.** `ui/app.js`, `ui/app.css`, `ui/index.html`, `app.py` (SERVER: `/api/stop`), tests.

**Steps.**
1. SSE `delta` events append to the answer bubble and render Markdown incrementally (headings, lists,
   tables, code; citations `(File.pdf, p.N)` become page links as they appear).
2. `thinking` events stream into a collapsible **Thinking** panel (D4), collapsed when answer text starts;
   "Thought for 14 s" label.
3. Tool timeline under the bubble: "Searching *front caliper bolt torque*… 8 hits", "Reading
   Brake_System.pdf p.40", "Looking at figure 3 on p.40" (Stage 4), each with its time.
4. **Stop** button (Esc also) → `POST /api/stop` → the loop's cancel flag; the partial answer is kept and
   marked "stopped".
5. Footer per answer: model, total time, time to first token, tokens/s, tool calls, load time
   ("loaded in 12 s" only when a load happened). Same numbers go to `app.log`.
6. Budget reached → **Keep going** button (continues the same turn with a fresh budget).

**Tests.** Server: stop ends the run and keeps partial text; events order. UI: demo mode replays a
recorded event stream (deltas, thinking, tools) so it can be checked without a GPU.

**Done when.** First words appear on screen while the model is still writing; Stop works mid-answer.

## Stage 3: Free chat and follow-ups; step cards on demand  [ ]

**Goal.** Talk to the models normally. Step cards appear when the answer is a job, without forcing every
answer into JSON (D2).

**Files.** `app.py` (prompt, `cards_from_answer()`, `ChatSession`), `ui/app.js`, tests.

**Steps.**
1. Default answer = streamed Markdown with citations. The model can answer, explain, ask back ("Which
   engine code, CCZA or CDAA?"), or disagree.
2. After a how-to or diagnosis answer: `cards_from_answer(markdown, pages_read)` runs the Quick model with
   Ollama `format` = the step-card schema (from today's `STRUCTURED_PROMPT`) at temperature 0. Output is
   always valid JSON; `parse_answer`'s checks (pages exist, page opened or "unverified") still apply. The
   UI swaps the streamed text for step cards when they arrive, with a "Show as text" toggle. Cloud roles
   use the provider's JSON-schema mode.
3. Follow-ups use the real message history (Stage 1 step 6). "That", "it", "the other side" resolve
   because the earlier tool results and answer are in context (compacted).
4. Context: when the history passes 70 % of `num_ctx`, the oldest turns are summarised by the Quick model
   in the background between turns (not in the middle of the owner's next question).
5. Routing (A8): **Auto** sends every question to Thorough, unless the Quick model is loaded and the
   question is a one-value look-up, in which case Quick answers and may call `hand_off` (Stage 7). The
   regex router stays only as the hint for that look-up test.

**Tests.** Schema pass returns cards from a markdown answer (fake Ollama checks `format` is sent); a
follow-up's request contains the earlier turn; a clarifying question ends the turn without cards.

**Done when.** Bench: follow-up case passes, JSON parse failures = 0, how-to answers still get cards.

## Stage 4: Vision: models see manual pages, figures and photos  [ ]

**Goal.** A vision-capable role model looks at the real page and figures, decides where to look closer,
and places the orange markup itself.

**Files.** `app.py` (tools, page service), `ui/app.js` (markup from tool results), tests.

**Steps.**
1. `view_page(file, page)`: the rendered page as a JPEG (long side 1,600 px) plus its OCR text. Only
   offered when the role model has the `vision` capability (`/api/show`); otherwise `read_page` text only.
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

## Stage 5: More tools  [ ]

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

## Stage 6: Model profiles and the unlocked specialist prompt  [ ]

**Goal.** Each model runs with settings that suit it, under a prompt that frees it to work like an expert.

**Steps.**
1. Profiles from `/api/show` (capabilities, context length, family, template) plus a small table of known
   families (Qwen3, gpt-oss, Gemma, Mistral, Llama): recommended temperature/top_p/top_k, how thinking is
   switched (`think: true/false` vs `"low"|"medium"|"high"`), max useful context, tool-call reliability.
   Shown in Settings → Models; overridable per model.
2. System prompt rewrite: a VW/Audi-literate repair specialist; manuals are the authority for specs and
   procedures and are always cited; general knowledge and web are allowed and labelled; ask when the car or
   job is ambiguous; say plainly when the manuals don't cover something; use tools freely (search more than
   once, open pages, look at figures). Kept short and stable (prefix caching, Stage 8).
3. Thinking per role and per question: the owner's toggle plus an automatic "think harder" for diagnosis
   and multi-system jobs.

**Done when.** Bench: no model-specific failures (thinking tags in answers, ignored tools, wrong
think switch) on the owner's installed models.

## Stage 7: Two-model work on the new loop  [ ]

**Goal.** Use both 3090s as a team, streamed, without the long silent pipelines (A12).

**Steps.**
1. `hand_off(reason)` tool for Quick → Thorough (the Thorough model gets the conversation and continues).
2. Review: the check model streams a short verdict per cited value (it opens the cited pages itself with
   the same tools); disagreements shown inline on the step.
3. Consensus: both models research in parallel (one per GPU), streamed side by side in the Thinking
   panel; differences settled by quoting the page (today's `_debate` rule), streamed.
4. Remove `_ask_checked`/`_debate`/`_review`/`web_extras` pipelines once replaced.

**Done when.** Bench consensus and review cases pass with streaming and no slower than baseline.

## Stage 8: Speed pass (measured by the bench)  [ ]

**Goal.** Faster first words and faster whole answers on the owner's PC. Targets set from the Stage 0
baseline (e.g. first token ≤ 3 s after a loaded model starts; look-ups ≤ 10 s).

**Steps.**
1. Prompt-prefix caching: system prompt and tool list byte-identical between turns and chats; history
   edits only append, so Ollama reuses the KV cache (prompt eval time drops on every turn after the first).
2. Never trigger reloads: same `num_ctx`, KV type and GPU set on every request to a model (audit all calls:
   chat, cards, summaries, vision, checks).
3. Compact tool results (snippets trimmed, page text cut to what matters) and keep the image budget.
4. Context size per role chosen from VRAM so the model and KV cache fit on one 3090 (flash attention +
   q8_0 KV where it fits) instead of spilling to the second card or CPU.
5. Load the Quick model first when it is much smaller, so look-ups are possible while Thorough loads.
6. Startup: keep c0fb08e's warm-up; drop smolagents (Stage 1) from the frozen build.

**Done when.** Bench shows the targets met, or the report says which hardware limit stops them.

## Stage 9: Acceptance on the owner's PC and v0.4.0 release  [ ]

Owner runs the bench and a short checklist (`docs/ACCEPTANCE-v0.4.md`, written in this stage): live
streaming, Stop, thinking panel, a follow-up chain, a photo question, a web question, unit conversion,
vehicle notes, consensus. Release: owner creates `v0.4.0` in the GitHub UI (tag pushes are blocked for
agents); PR `build/v0.4` → `main` only when he says so.

---

## Progress log

| Date | Stage | Commits | Notes |
|---|---|---|---|
| 2026-12-01 | plan | (this file) | Audit of build/v0.3 at c0fb08e; owner scope answers recorded above. Installer/startup work landed in c0fb08e on build/v0.3. |

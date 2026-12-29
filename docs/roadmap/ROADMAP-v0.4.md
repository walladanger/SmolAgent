# SmolAgent v0.4 roadmap: an unlocked agent harness

> Picking this up? Read this file first, then `docs/HANDOFF.md` (how the code is laid out and how to work
> with the owner). v0.3 (`docs/roadmap/ROADMAP-v0.3.md`) built the interface; v0.4 rebuilds what sits
> between the interface and the models so the models can use everything they can actually do, as many of
> them at once as the hardware allows.

**Status board** (tick when the stage is done, committed and pushed)

- [ ] Stage 0: Performance meter and stress test (baseline first) (built on build/v0.4; waiting for the owner's baseline run)
- [ ] Stage 1: Logs panel: two telemetry streams, levels, location, exports (built on build/v0.4; waiting for the owner's check from the exe)
- [ ] Stage 2: AgentLoop contract and the harness bake-off (own loop vs Strands) (both loops built; bake-off runner built (T2.2); check set (T2.1) and the run (T2.3) wait for the owner's PC)
- [ ] Stage 3: Live answers: tokens, thinking, tool activity, Stop (built; waiting for the owner's check with a real model)
- [ ] Stage 4: Free chat and follow-ups; step cards, diagrams and job help on demand (built; waiting for the owner's check with a real model; check-set numbers come with the Stage 2 check set)
- [ ] Stage 5: Vision: models see manual pages, figures and photos (built; waiting for the owner's check with a vision model; check-set numbers come with the Stage 2 check set)
- [ ] Stage 6: More tools: web research, engineering maths, data analysis, vehicle notes
- [ ] Stage 7: Knowledge store v1: a database behind the tools (P1 manuals, P2 diagnostic pack) (built on build/v0.4; waiting for the owner's run on his manuals and pack)
- [ ] Stage 8: Model profiles and the unlocked specialist prompt
- [ ] Stage 9: Local engines and GPU placement: Ollama, llama.cpp or both; N models on M GPUs
- [ ] Stage 10: Model panels: one model by default, "+" to add as many as fit
- [ ] Stage 10b: Decision router: a small model decides where every question goes before anything runs (area filter on catalogue v2 built early, T10b.0a)
- [ ] Stage 11: The council: consensus mode for 2 to N models
- [ ] Stage 12: Speed pass (measured by the stress test)
- [ ] Stage 13: Acceptance on the owner's PC and v0.4.0 release
- [ ] Stage 7b: Knowledge store P3 video (exact clip start) and P4 Revline pack export (after Stage 6)
- [ ] Catalogue v2 part 1: catalogue rules (repair group, system, zone per page and figure; clean text; vector SVG pages and figure traces; catalogue-based picture picker; `catalogue` tool) (built; waiting for the owner's run on his manuals) — spec `docs/superpowers/specs/2026-12-04-catalogue-v2-evidence-design.md`; parts 2 (vision-model enrichment, review screen) and 3 (evidence check on every value) next

Branch: `build/v0.4` (off `build/v0.3` at d3f1223). Current stage pointer: **Stage 6** (Stages 0, 1, 3, 4, 5 and 7 built, Stage 2 bake-off waiting for the owner's PC; owner checks pending).
**Build order** (owner, 2026-12-01): Stage 0 → Stage 1 → **Stage 7 (P1, P2)** → Stages 2–6 → **Stage 7b (P3, P4)** →
Stages 8–13. **Owner, 2026-12-06: Stage 9 moved up to run right after T6.2** (llama.cpp needed for the
speculative decoding bake-off, Stage 12 step 6, tracked as T9.7). Knowledge store design: `docs/superpowers/specs/2026-12-01-knowledge-store-design.md`; plan:
`docs/superpowers/plans/2026-12-01-knowledge-store-p1-p2.md`.

---

## Goal (owner's words, 2026-11-30 and 2026-12-01)

"Improve the inference capabilities … there's a lot more I expected to do than is currently possible. A lot
of the function doesn't work … enable true LLM inference and let the models act using their full
capabilities." "I really want to expand on the consensus idea." "It's imperative I'm able to operate two
local and two cloud." "I want to be able to keep adding a new model if I have extra GPUs."

What the council is for (owner, 2026-12-01): the manuals are the truth ("the torque specs and data
contained within is the 'truth'"); what matters is the questions they don't answer, "like upgrading the
turbo with an aftermarket one. Agents have to search the web if not provided the information from the
user. This is when the consensus agents really work, they have to use math, science, physics, mechanical
engineering, web search and data analysis to figure out the answer to the question when the answer isn't
in the manual."

## Hard requirements

- **R1 Two local + two cloud at the same time.** On the owner's PC (two compute GPUs; the display GPU not used by
  choice), two local models and two cloud models run concurrently: in a council, as researcher + checkers,
  or side by side. Pass/fail in the stress test (Stage 0 onwards) and in acceptance.
- **R2 Scales with the hardware.** Nothing counts models or GPUs in code. Every extra GPU allows another
  local model; cloud members are limited only by keys, rate limits and cost. Design target: **6 GPUs and 8
  models running at once** (local + cloud), tested with simulated GPU inventories of 1, 2, 4 and 6 cards.
  When a model can't start right now, the UI says why (queued behind another model, needs a swap, won't fit).
- **R3 The GUI stays.** It works well and is not redesigned. It only gains what the owner asked for: logs
  panel, live answer/thinking/Stop, model panels, council progress, diagrams in answers and a job-sheet
  export.
- **R4 The rules live in the app**, not in any harness: a citation counts only if the model opened that
  source (manual page or fetched web page); every value needs a word-for-word quote or a calculation the
  app re-ran; assumptions are labelled as assumptions; manual data is the truth and outranks every other
  source, so an answer that departs from it says so and why; web only when switched on; step-card schema.
- **R5 Local-first.** VRAM is freed on close by choice; reloading models on a new session is accepted
  ("if I'm done with my session, I'm done"), so reload time on a new session is not a defect.
- **R6 Off-manual questions are first-class** (owner, 2026-12-01). When the manuals don't answer
  (aftermarket parts, upgrades, modifications, failure analysis), the models work it out with web research,
  maths, physics, mechanical engineering and data analysis. Sources in this order: what the owner
  supplied, the manuals (stock specs anchor every calculation), the web, then calculation; assumptions
  last and labelled. This is the council's main job (Stage 11). The app still **guides the owner through
  the job** (owner, 2026-12-01: "it should still be able to guide you through the process, creating a step
  by step diagram and other help"): step cards, diagrams, parts and tools lists, a torque table, and
  checks before and after, with every step naming its source. Method (owner, 2026-12-01): the manual
  already holds most of what a job it doesn't cover needs ("all the information is in the manual to
  complete a task that isn't in the manual … after research you'll gain the missing pieces"), so the stock
  part's procedure, specs and torque values are the skeleton and research supplies the differences (D10).
- **Scope:** car-repair specialist, unlocked, including modifications and upgrades the manuals don't
  cover (R6). Not a general assistant, not an MCP host.

## What the audit found (build/v0.3 at c0fb08e)

The harness is a thin wrapper round smolagents' `ToolCallingAgent`, with every model call (local
included) going through LiteLLM. It works with the scripted test model, but it blocks most of what real
models can do. Every row below was checked in the code:

| # | Limit today | Where | Effect for the owner |
|---|---|---|---|
| A1 | **No real model has ever run the answer path the UI uses** (`Core.ask(structured=True)`, step cards). v0.3 stages were verified with a scripted fake model; the "real-model check" lines in the v0.3 progress log are still pending. The only real-model run is the CI engine selftest: one plain-text question to `qwen3:0.6b`, on tags or by request. | ROADMAP-v0.3 progress log, `tests/conftest.py` `ScriptedModel`, `_engine_selftest_body` | Unknown failure modes with real models on the owner's PC: the most likely source of "a lot doesn't work". |
| A2 | The model must write the **whole answer as one big JSON object inside the `final_answer` tool call**. | `STRUCTURED_PROMPT`, `parse_answer()` | Long nested JSON in a tool-call argument is a known weak spot for local models; when it breaks, `parse_answer` falls back to a flat "Answer" blob. Stage 0 measures how often. |
| A3 | **Thinking is thrown away.** smolagents' LiteLLM streaming yields no `reasoning_content`. | smolagents `LiteLLMModel.generate_stream` | No live reasoning; long silent waits. |
| A4 | **No token streaming to the UI**; events are only `step`, `answer`, `error`; no Stop. | `Core.ask`, `ChatRun`, `ui/app.js` `realAsk` | Nothing on screen until the whole answer is done. |
| A5 | **Tool images never reach the model**: smolagents stores them in `agent.state` and tells the model "Stored 'image.png' in memory". | smolagents `agents.py` | A vision model can't look at a manual page or figure. |
| A6 | **Three tools only**; web search runs *after* the answer, outside the model's control. | `build_agent()`, `web_extras()` | No look-ups, maths, unit conversion, vehicle memory or zoom. |
| A7 | **Step budget 6 (8 for step cards)**, fixed. | `build_agent()` | Multi-page jobs run out of steps. |
| A8 | **Routing by regex** picks Quick or Thorough before the model sees the question. | `route()` | Wrong model for many questions. |
| A9 | **Follow-ups are fragile**: smolagents memory fills with tool output and answer JSON; on rebuild only `(question[-300:], title + intro[:200])` pairs survive. | `Core.ask`, `_summarise()` | "What torque for that one?" loses what "that" was. |
| A10 | **No speed numbers per answer** (start-up timings added in c0fb08e). | none | Can't tell slow generation from too many steps. |
| A11 | Vision only as side features (`vision_box`, photo attachments). | `vision_box()`, `locate_part()` | The model can't decide to look closer. |
| A12 | **The two models never talk.** Python diffs two JSON answers on same-unit numbers only; each difference goes to a fixed "keep 1 or 2" ballot with a verbatim quote; 3 rounds; no tools, no re-research. | `_two_answers`, `diff_answers`, `_debate`, `_review` | Most disagreements are invisible; silent while it runs. |
| A13 | **LiteLLM sits in every model call**, local too (`ollama_chat/<model>` → engine). Import **7.6 s** in the Windows build (CI run 46580324132; now warmed in the background). | `build_model()` | Start-up cost, big dependency, drops thinking. |
| A14 | **Logging is a raw print stream**: one ever-growing `app.log` from the exe; **no file at all** from source. | `_ensure_std_streams()` | Nothing to debug "it doesn't work" with. |
| A15 | **One engine instance for all GPUs** (`CUDA_VISIBLE_DEVICES` = the ticked set); Ollama places models itself. | `resolve_gpus()`, `Engine.env()` | No way to pin a model to a card or plan N models on M GPUs. |

Things that are fine and stay: the library (SQLite + BM25 + bge-small + RRF), OCR, the page and figure
service, the engine manager (renamed Ollama on 11435, GPU detection, Job Objects), cloud keys in
Credential Manager, the HTML UI, the server and SSE, the packaging, and the verbatim-quote rule (`_quoted`).

## What stays and what swaps

```
GUI (ui/: unchanged; only the additions the owner asked for)
  │  local HTTP API + SSE events (/api/*)
Core: the rules · library / knowledge store · page & figure service · settings · logs
      placement manager (GPUs, VRAM, queue) · council orchestrator · tool registry
  │  AgentLoop contract: run(question, history, model, tools) → events
  │  (delta · thinking · tool_start/tool_end · usage · stats · budget · answer · error)
Harness adapter: own loop (default) │ Strands (challenger)          ← swappable (D1′)
  │  Backend contract: chat(messages, tools, think, images, format, options) → deltas
Backends: Ollama native /api/chat │ llama.cpp llama-server │ OpenAI │ Anthropic │ Gemini   ← add more freely
  │
Engines: one or more headless Ollama / llama.cpp processes, managed by Core (E1)
```

The GUI talks only to Core. Core, the tools, the council and the placement manager never import a
harness library. Tools are plain Core functions with JSON schemas that return evidence objects (source
id, page, quote span, image refs). The rules are enforced in Core after every model turn, never trusted
to a harness.

## Harness candidates reviewed (2026-12-01)

Deep research report (in this conversation, "SmolAgent v0.4 Harness Decision and Upgrade Plan") plus
source reading of Strands, DeepSeek Harness, ProofAgent, Syrin and Hive.

| Candidate | What it actually is | Verdict for SmolAgent |
|---|---|---|
| **Own loop** | ~400 lines on Ollama native `/api/chat` + three cloud adapters | **Default.** Every Ollama control guaranteed; no added dependencies. |
| **Strands SDK** (AWS, Apache-2.0; owner's fork `Strands-harness`) | Maintained loop, hooks, structured output, native Anthropic/OpenAI/Gemini | **Challenger in Stage 2.** Ollama thinking streams since PR #6295 (19 Nov 2026) but no `think` switch; agent-level structured output uses a forced tool call, not Ollama `format`; core deps include boto3/botocore, MCP, OpenTelemetry. |
| **LangGraph / LangChain** | Graph runtime with checkpoints; large RAG ecosystem; `ChatOllama` uses the native Ollama client (reasoning flag, `format`) | Third bake-off candidate **only if both fail**. SmolAgent's retrieval is already custom and page-grounded, so LangChain's generic retrievers would replace tuned parts, not add ability. Heaviest dependency stack. |
| **Deep Agents** (LangChain) | Opinionated coding/research agent on LangGraph (planner, virtual filesystem, sub-agents) | Not needed: its middleware would be switched off. |
| **DeepSeek Harness** (owner's fork) | TypeScript/Node, everything-is-a-plugin (Cordis), developer preview; Python SDK drives a Node subprocess over JSON-RPC; local models via OpenAI-compatible `/v1` | Not embedded: second runtime, own web UI, `/v1` ignores `think:false`. Ideas borrowed: compaction, token meter, plugin boundary. |
| **ProofAgent Harness** | A jury that **grades another agent's transcripts** (metrics, traps); deterministic no-LLM consensus with blind Delphi re-vote and debate only on split items; LangGraph + LangChain + LiteLLM | Not a runtime. Its jury pattern is ported into the council (Stage 11) as a **research jury**; optional red-team tool alongside the check set (dev only). |
| **Syrin** | Python agent kit; "consensus" swarm = vote on whole answer texts (majority/unanimous/weighted); Ollama via LiteLLM; last commit May 2026 | Not used. Budget objects with an exceed policy are borrowed. |
| **Hive** (Aden) | Platform whose "queen" generates and evolves agent graphs; own dashboard; LiteLLM pinned | Rejected: self-rewriting graphs vs rules in Core. |
| **vLLM Semantic Router v0.5 "Ariadne"** (reviewed 2026-12-05) | Routing gateway: one decision model returns probabilities for typed questions; rules, guards and judges act on them; small model first with escalation; every decision recorded; serves its own models through its own runtime (`vllm-srun`) | Not embedded: a third server beside Ollama and llama.cpp; no Ollama support or latency figures published. Its ideas are ported into the decision router (Stage 10b, D11). |
| **smolagents** (current) | See A3–A9, A13 | Removed in Stage 2. |

## Decisions

Rulings (owner, 2026-12-01):

- **D1′ Harness. Ruling:** own loop is the default; Strands is the challenger; both implement the
  AgentLoop contract; the Stage 2 bake-off on the owner's PC picks the default with the scorecard below.
  smolagents and LiteLLM are removed either way. The losing adapter is deleted unless it brings something
  the winner lacks (then it stays for that only, e.g. cloud-only).
- **E1 Local engines. Ruling:** Ollama, llama.cpp, **or both at once**; the user picks per model.
  Both-at-once relies on the placement manager (Stage 9) to keep the two engines from fighting over VRAM.
- **D11 Decision router. Ruling (owner, 2026-12-05):** a small decision model reads every question before the
  agent loop and decides the car system and area, the request type, difficulty, the tools needed, thinking and
  whether the council joins (Stage 10b). Built in the app from vLLM Semantic Router v0.5's ideas, not embedded.
  **Runs on CPU and system RAM by default** (owner: "prefer CPU and RAM versus GPU"), with a GPU as an option in
  Settings → Router. **Auto-loads** the model it picks from the owner's panels; the route is shown and can be
  overridden on every answer. The car-system search filter is built first, on rules (T10b.0, owner: "just
  build"); the router model later sets the same tags.

Recommended, waiting for the owner (recommended choice first):

- **D2 Answer format:** streamed Markdown with citations; procedures/diagnoses turned into step cards by a
  second structured-output call (Ollama `format`, provider JSON schema), with a two-pass "answer, then
  format" fallback for models that break schemas. Off-manual jobs get step cards too: each step names its
  source and tier (D8), e.g. stock-part removal from the manual page, new-part fitting from the vendor's
  instructions; a step with no source is marked "general practice". *Alt:* a `show_steps` tool.
- **D3 Tool budget (owner asked for a slider, 2026-12-01):** the loop runs until the model stops calling
  tools or the answer passes its completion check, inside limits the owner sets **per model panel**:
  - **Max tool calls per answer** slider: 1–100 plus Unlimited. Suggested defaults 25 for local models and
    50 for cloud models, replaced by each model's measured sweet spot once known (check set, Stage 8).
  - **Max time per answer** slider: off, or 1–30 minutes.
  - Reminders at 50 % and 80 % of either limit tell the model to start wrapping up (ZCode-style budget
    warnings). At the limit, tools switch off and the model writes up what it found and what is left;
    **Keep going** grants one more budget of the same size.
  - Advanced: repeat-call reminder threshold (default 3 identical calls).
  - The same sliders set each council member's per-round budget (C3).
- **D4 Thinking:** streamed into a collapsible Thinking panel; kept in the chat file and Models log; never
  sent back to the model on later turns.
- **D5 Web:** a Web switch, **on by default** (R6: agents search the web when neither the owner nor the
  manuals give the answer); off keeps everything local and the model says when it would need the web. Web
  facts carry source, date and a source tier (D8). *Alt:* off by default, with a one-click "search the
  web" offered when the manuals don't answer.
- **D6 Log exports:** Markdown, PDF (PyMuPDF), Word (`python-docx`), Excel (`openpyxl`), CSV, HTML, text,
  JSON Lines.
- **D7 Calculation and data tools:** `calculate` (unit-aware arithmetic), `engineering` (documented
  formulas with units and validity ranges) and `analyze` (Python for the owner's data in a Windows
  AppContainer with no network capability and access only to a scratch folder, Job Object CPU/RAM/time
  limits, import allow-list as a second layer). Every call is logged with its inputs so Core can re-run it.
  *Alt:* `calculate` and `engineering` only, no free-form code.
- **D8 Source tiers** for evidence, highest first: manual (truth) · owner's own data (datalogs,
  measurements, photos) · a calculation the app re-ran with sourced inputs · manufacturer or vendor
  datasheet · technical reference (standards, textbooks, engineering articles) · forum post or anecdote ·
  labelled assumption (no weight).
- **D9 Diagrams in answers:** the model fills a diagram spec by structured output (nodes, connections,
  labels, step numbers; schema-checked in Core like step cards); Core turns it into Mermaid text and the
  UI draws it with a vendored `mermaid.min.js` (MIT, a few MB, no build step). Kinds: the job as a
  step-by-step flow (step numbers link to the step cards), layout and plumbing (parts and their
  connections: oil feed and return, coolant, charge piping, vacuum), and wiring. Plus annotated images:
  rings and labels on manual figures and on fetched vendor photos. An invalid spec falls back to a
  numbered list. *Alt:* the model writes Mermaid directly (fluent for cloud models, more syntax errors
  from small local ones).
- **D10 Off-manual jobs are built as manual + differences** (owner, 2026-12-01, bigger-turbo example):
  1. **Skeleton from the manual:** the closest manual procedures (e.g. turbocharger removal and
     installation, plus everything they refer to: heat shields, downpipe, oil and coolant lines, coolant
     drain and refill) and the stock specs (part data, torque values, gaskets and one-time parts, fluids).
  2. **Fitment first:** the new part's fitment list against the car's engine code and model year (vehicle
     notes, or asked); a mismatch stops the job plan and says why. A retailer's vehicle filter is not
     proof of fitment; the part maker's own list is.
  3. **Research the differences:** the maker's install guide and kit contents; what differs from stock
     (flanges, oil and coolant lines, inlet, outlet, actuator); new torque values; required supporting
     changes (software tune, fuelling, intake, intercooler, clutch).
  4. **The job as a diff:** every step tagged **Manual** (unchanged, with page), **Manual, changed** (what
     changes and the source), **New** (source) or **Dropped** (why it no longer applies). The torque
     table merges manual values for reused fasteners with the maker's values for new parts and flags any
     conflict.
  5. **Engineering check** that the part meets the goal (Stage 6 tools), and a **comparison table** when
     there are several candidates: fitment, what's included, specs, supporting changes, install
     differences, price with source and date.
  A screenshot of a product listing is a valid starting point: a vision model reads the part names and
  numbers from it and the research starts there.
- **C1 Council tally:** done by code, never by a model. A claim is settled by evidence, not headcount;
  weight = verified evidence × its source tier (D8) × the model's measured reliability from the check
  set. *Alt:* unanimous.
- **C2 Council final answer:** settled claims assembled by the member with the most verified claims; no
  "chair" model synthesises over unresolved evidence.
- **C3 Council budgets:** per round and per member (time, tool calls, tokens, cloud cost) with an exceed
  policy: stop, warn, or switch that member to a cheaper model.
- **C4 Anonymous review:** members see each other as Answer A/B/C…, never model names.
- **C5 Debate seats:** every member researches and reviews; a member joins debates only if its check-set
  reliability is above a threshold. Owner decides whether local models may hold debate seats.
- **C6 Split result:** after round 3, all surviving answers side by side; optionally also a non-binding
  "most-evidenced" pick.
- **C7 Default council size:** whatever panels the owner has set up (no cap); the UI shows an estimated
  time and cloud cost before starting.
- **C8 When the council runs:** the Consensus switch has three positions: Off · **Auto** (the first model
  answers; the council joins only when Core finds key claims with no manual evidence) · Always. Manual
  look-ups stay one model plus a page check (owner: "they just have to look at the page").
- **K1 Knowledge store timing. Ruling (owner, 2026-12-01):** P1–P2 right after Stage 1; video (P3) and the
  Revline pack export (P4) after Stage 6, so video is in v0.4, not v0.5.
- **K2 Data types. Ruling (owner, 2026-12-01):** manuals (PDF), decoded diagnostic data (CarApp / Revline pack,
  linked live to `example/diagnostic-packs`), YouTube how-to videos downloaded with the owner's
  permission and clearly attributed (e.g. a VW master mechanic), all growing fast. Revline is fed from the store.
  Clips open at the exact moment with a 3 s lead-in.
- **B1 Check set** (answer quality; speed and load are the stress test's job, Stage 0). Two parts:
  - **Manual set:** about 40 VW CC questions answered in the manuals (values, how-tos, where-is,
    follow-up chains, figure-only values), drafted by Claude from the owner's manuals with the page and the
    exact sentence; the owner confirms each key by looking at the page. Marked by code: value and unit,
    page cited and opened, quote matches. A question the manuals don't cover passes only if the answer says
    so and labels everything else as web, calculation or assumption.
  - **Off-manual set** (owner's examples; first case: a bigger turbo on the CC 2.0T, with a reference
    answer Claude drafts by hand from the manual and research and the owner confirms): marked four ways: calculation keys
    (given the stated inputs, the number matches within a tolerance); checklists of what the answer must
    cover, including the guidance (step cards with a source on every step, a valid diagram, parts, tools
    and torque table); source checks (every quote is on a page the model fetched, every computed number
    re-runs); and the owner's **blind side-by-side** of single model, majority vote and council (names
    hidden), the main measure of whether the council earns its time.
  - Half of each set is held back and never used while tuning prompts. The manual set starts in Stage 2,
    the off-manual set in Stage 6; together they grow to about 100–120 questions before the Stage 11
    decision.
- **B2 Installer budget:** e.g. at most +40 MB and +0.5 s import for any new dependency.
- **B3 ProofAgent red-team runs** against SmolAgent alongside the check set (dev only, never shipped).

---

## How to use this document

Work the stages in order; each lists goal, files, steps, tests, Done when. A stage is done when every
Done-when line is true, `pytest` is green, the stress test and the check set have been run, and the work is
committed and pushed. Then tick the status board, move the pointer, add a progress-log line, commit
`docs(roadmap): stage N done`, push. Record new calls under Decisions as `Ruling:` with the reason. Stop and
ask only for something irreversible (user data, releases, pushing to `main`).

## Conventions

- Single-file Python stays: `app.py`. UI stays vanilla HTML/CSS/JS in `ui/`. No build step.
- Python 3.12. smolagents and LiteLLM are removed in Stage 2. New dependencies only within B2.
- Nothing outside the harness adapter imports a harness library.
- Never hard-code models, engines or GPUs: everything comes from the placement manager (R2).
- Windows first; Linux CI must pass. API keys never reach a log, an export or a chat file.
- Every commit ends with the two trailer lines from the session's system reminder.
- Owner preferences: terse updates, show working output, whole files never partial edits, ask at each
  important stage.

---

## Stage 0: Performance meter and stress test (baseline first)  [ ]

**Goal.** A built-in performance meter and stress test (owner, 2026-12-01: "by benchmark I mean stress
test, a performance meter"): how fast each model loads, thinks and answers on this PC, how far the hardware
can be pushed (how many models at once, how much context, for how long), and where it slows or breaks. It
runs fixed synthetic workloads, so no answer keys are needed. It runs first on build/v0.3 to set the
baseline, then after every stage, and measures for itself until the logs panel (Stage 1) exists.

**Files.** `app.py` (PERF: sampler, workloads, `--stress`, `/api/perf/*`), `perf/workloads.json`,
`ui/*` (Settings → **Performance**, collapsible: live meter, Run stress test, past runs), CI job,
`tests/test_perf.py`.

**Steps.**
1. **Live performance meter** (in the panel, plus an optional thin strip under the chat): per running
   model: state (loading · reading prompt · generating · idle · queued), generation tokens/s,
   prompt-reading tokens/s, time to first token, context used; per GPU: VRAM used/total, utilisation,
   temperature, power and clocks (`nvidia-smi`, once a second); CPU and RAM; engine queue. Detailed GPU
   views wait for the owner's GPU session.
2. **Fixed workloads**, deterministic (temperature 0, fixed seed, fixed output length) so runs compare
   across builds, engines (Ollama, llama.cpp) and harness adapters (own loop, Strands): short prompt; long
   prompt at 4k / 16k / 32k context; 256 and 1,024 generated tokens; thinking on vs off; a structured
   answer (JSON parse success rate); a scripted agent run (fixed tool sequence: search, open 3 pages, view a
   figure) that measures loop overhead and each tool's own time. Raw model numbers come straight from the
   engine or provider (independent of the harness); the structured-answer and agent-run workloads go through
   the app's real answer path, so they measure the harness.
3. **Tests** (each selectable; run per selected model, local and cloud):
   - **Cold load**: load time from disk (NVMe vs SATA shows here), VRAM after load.
   - **Single-model speed**: time to first token, prompt tokens/s, generation tokens/s per workload.
   - **Concurrency ramp**: 1 → N models at once (local + cloud), then 1 → K parallel requests per model;
     total and per-model tokens/s, slowdown, queueing, errors. **R1 check**: 2 local + 2 cloud at once,
     pass/fail with the numbers.
   - **Context stress**: grow a conversation until compaction triggers; tokens/s against context length;
     compaction time.
   - **Soak**: sustained load for a chosen time (5–60 min): clock throttling, temperature, VRAM creep,
     error rate.
   - **App internals**: search, page render, OCR and indexing speed on the owner's library.
4. **Safety.** Stop at any time; abort when a GPU passes a temperature limit (setting); cloud tests are
   opt-in per provider, with the estimated token cost shown and a spending cap before starting.
5. **Report.** Live charts while running; at the end a one-page HTML + JSON (per model, per GPU, per
   test) with a summary score per model; a history of runs to compare builds, engines, adapters and
   settings; exports in the Stage 1 formats once they exist.
6. CLI `--stress [--tests …] [--models …] [--minutes N]`. CI runs a short CPU pass with `qwen3:0.6b` to
   catch slowdowns in the app's own code (loop overhead, tool times).
7. Baseline: the owner runs it on build/v0.3 → `docs/perf/baseline-v0.3.md`; slow spots become numbered
   issues for the speed pass (Stage 12).

**Tests.** Sampler parsing of `nvidia-smi` and engine timings (recorded fixtures); workloads deterministic;
ramp scheduling; temperature abort; cloud cost cap; report renders; R1 check on fake engines.

**Done when.** The owner's baseline report is committed: per-model load, first-token and tokens/s numbers,
the concurrency ramp, the R1 result and a soak run.

**Rulings (2026-12-01, while building).**
- Workloads live in `app.py` (`PERF_WORKLOADS`), not `perf/workloads.json`: single-file rule, nothing extra
  for the exe to bundle.
- The baseline is taken on `build/v0.4` at the Stage 0 commit: that is build/v0.3 plus the meter, nothing else.
- Ollama doesn't report its request queue, so "queued" shows for requests waiting their turn in a test; the
  engine-side queue length is not shown.
- Context stress runs on the raw engine until the context is 90 % full; compaction time is added once the
  Stage 2 loop compacts history.
- The CI pass (`engine-smoke` job: `--stress --install … qwen3:0.6b` on CPU) uploads its report and fails only
  on errors for now; slowdown thresholds are set from the first baseline numbers. Agents can't write
  `.github/`, so the owner commits that workflow step himself (file handed over 2026-12-01).
- The structured workload is measured twice: raw (engine `format` = JSON schema) and through the app's real
  answer path (`perf_app_answer`: smolagents + LiteLLM + step-card JSON), so the Stage 2 harness has a number to beat.

## Stage 1: Logs panel: two telemetry streams, levels, location, exports  [ ]

**Goal.** One place to see what the app and the models actually did, per session, at the detail the owner
picks, exportable. Everything later reports into it, and the stress test (Stage 0) switches to reading its numbers from it.

**Files.** `app.py` (LOGGING: `Telemetry`; SERVER: `/api/logs/*`), `ui/*` (Settings → **Logs**,
collapsible), `requirements.txt` (D6), `tests/test_logs.py`.

**Steps.**
1. Two streams, each a JSON Lines file per session:
   - **App**: start-up phases and timings, settings changes, indexing, engine start/stop/download, model
     load/unload with times and GPU, placement decisions and queue reasons, server requests, UI actions,
     warnings, errors with tracebacks.
   - **Models**: per request: model, engine/provider, role, options (`num_ctx`, think), messages, streamed
     reply, thinking, tool calls with arguments and results, images sent (refs), tokens in/out, time to
     first token, tokens/s, load time, errors; council claims, ballots, debate messages and yields.
2. Levels per stream, chosen separately: **Off · Errors · Normal · Detailed · Everything**.
3. One folder per app run: `logs/<yyyy-mm-dd_hh-mm-ss>/app.jsonl` + `models.jsonl`; keep the last N
   sessions or N MB. Works the same from source and from the exe (fixes A14).
4. **Save location** folder picker (default `%LOCALAPPDATA%\SmolAgent\logs`), moved safely when changed.
5. Panel: session list; viewer with stream tabs, level filter, search, live tail; Open folder; Clear old.
6. **Export** a session or a filtered view in every D6 format; both streams merged by time.
7. Redaction of keys and tokens before anything is written.

**Tests.** Levels per stream; session folders; retention; location move; every export format opens; a
saved key never appears in any file.

**Done when.** From source and from the exe, a session's App and Models logs appear in Settings → Logs
and export to every format.

**Rulings (2026-12-03, while building; the owner can overturn any of them).**
- Both streams default to **Normal**.
- The Models stream is written at the LiteLLM model (`LoggedLiteLLMModel`) until Stage 2. v0.3's agent calls
  models without streaming, so agent requests have total time and tokens/s but no time to first token and no
  streamed deltas yet; the stress test's own requests have both. The Stage 2 backends write the same record
  with time to first token, and the deltas at Everything.
- The stress test writes every request to the Models log (`purpose: stress test`) with the fields its report
  uses, from the same record. It does not read the files back: a log level of Off must not empty a report.
- Retention runs at start, when the limits change and on **Clear old logs**; never during a run, and never on
  the current run (one run at Everything can pass the MB limit on its own).
- `logs_folder` changes only through **Save location**, which moves the logs; the settings API refuses it. A
  failed move puts everything back. `engine.log`, `selftest.log` and the exe's raw console (`app.log`, now
  restarted past 5 MB as `app.log.old`) stay in `%LOCALAPPDATA%\SmolAgent\logs` and don't move.
- **Export** asks where to save (Save As, starting in `<logs>\exports`); in a browser (`--no-window`) it
  saves straight there. Open and Show in folder work only on files exported in this run.
- The viewer shows the last 2,000 events of a filter; exports have all of them.
- UI actions are the label of what was clicked, never what was typed.
- Redaction, before anything is written: by value (every saved key as the app reads it, the interface token)
  and by shape (`sk-…`, `AIza…`, `ghp_…`, `github_pat_…`, `hf_…`, `xox…`, `Bearer …`, `key=`/`token=` in
  URLs, fields named like `api_key`, `authorization`, `token`, `password`). Server requests are logged
  without their query string.

## Stage 2: AgentLoop contract and the harness bake-off (own loop vs Strands)  [ ]

**Goal.** One agent loop behind a contract the app owns (D1′): streaming, thinking, tool images, timings,
parallel tools, budgets, cancel. Pick the default adapter by measurement.

**Files.** `app.py` (AGENT, BACKENDS, CLOUD), `tests/test_loop.py`, `tests/fake_ollama.py`,
`tests/fake_cloud.py`.

**Steps.**
1. Freeze the contracts first: `Backend.chat(messages, tools, think, images, format, options, stream) ->
   Iterator[Delta]` (`content` / `thinking` / `tool_calls` / `done(usage, timings)`) and
   `AgentLoop.run(question, history, model, tools) -> Iterator[Event]`.
2. Backends: `OllamaBackend` on native `/api/chat` (`think`, `tools`, `keep_alive: -1`, `options.num_ctx`
   on every request, images, `format`; reads `message.thinking`, `tool_calls`, timings), and
   `OpenAIBackend`, `AnthropicBackend`, `GeminiBackend` (streaming, tools, images, reasoning, JSON schema).
   Thin: only what SmolAgent uses; each covered by recorded-fixture tests.
3. Tool registry: name, description, JSON schema, `run(args, ctx) -> ToolResult(text, images, refs)`,
   `needs_vision`, `needs_web`. Port `search_manuals`, `read_page`, `list_manuals`.
4. **Own-loop adapter**: streams turns; runs a turn's tool calls in parallel (max 4); feeds results back
   (images on the tool message or a following user message, per model, decided by a check-set case); stops on no
   tool calls, budget (D3) or cancel; emits `usage`/`stats`; writes everything to the Models log; parses
   text-format tool calls (`<tool_call>…`, bare JSON) as a fallback.
5. **Strands adapter**: `Agent` with the same tools; hooks mapped to contract events and the Models log;
   Ollama through a subclass of `OllamaModel` adding `think` and `num_ctx`; cloud through Strands'
   providers.
6. **Bake-off scorecard** on the owner's PC with the Stage 0 stress test and the check set: Ollama thinking on/off verified on the
   wire; `num_ctx` set per request; tool-image round trip seen by his vision model; schema-valid step
   cards; time to first token; Stop latency; added installer MB and import seconds; adapter lines of code;
   check-set results; R1 concurrency. Record the ruling here; delete the loser per D1′.
7. Switch `Core.ask` and the old review/consensus paths to the AgentLoop; keep `step`/`answer`/`error`
   events for the v0.3 UI; add the new ones. Remove smolagents and LiteLLM.
8. `ChatSession` keeps the real message list (tool results compacted after the turn, thinking dropped).
9. **Loop mechanics borrowed from opencode, DeepSeek Harness and ZCode** (read in source 2026-12-01; all
   three are TypeScript coding agents, so the mechanics are ported, not the code). Both adapters must
   provide them; the bake-off checks them:
   - **Explicit turn state machine** (ZCode `turn-machine`): request → stream → schedule tools →
     execute → settle results; message-order invariants kept (no reminder ever lands between a tool call
     and its result).
   - **Run until done** (D3): no small step cap; at the hard cap tools are disabled and the model writes
     what it found and what is left (opencode `MAX_STEPS_PROMPT`).
   - **Completion check before finishing** (ZCode goals): when the model stops, Core checks the answer
     against the rules (citations opened, quotes match, units present). If it fails, a reminder says what
     is missing and the loop continues, within the budget; otherwise the answer is shown with the failures
     marked.
   - **Repeat-call nudge** (DeepSeek `repeat-tool-reminder` at 3/5/8, ZCode at 3): identical tool calls
     with identical arguments trigger an advisory reminder to change approach or finish; never a block.
   - **System reminders** for state the model must not forget: vehicle notes, budget left, open job steps,
     council phase; few, short, placed at turn boundaries.
   - **Context management in two steps**: first prune old tool results without a model call (ZCode
     microcompact keeps the last 5; DeepSeek head + tail with a "pruned" marker), then summarise older turns
     while keeping recent ones verbatim (opencode keeps ≥ 15 % / 16k tokens free and pre-summarises in the
     background). Old images are replaced by a text placeholder (DeepSeek image offload). Full originals
     stay in the Models log.
   - **Spill large tool output** (DeepSeek spill): a long page run or table goes to storage; the model gets
     a preview plus a locator it can open.
   - **Parallel tools with per-tool timeouts** and **cooperative Stop**: ask tools to cancel, interrupt
     after a short grace period, keep streamed text (opencode, DeepSeek).
   - **Provider retries with backoff** on rate limits and transient errors, shown in the timeline.
   - **Prompts per model family** (opencode ships separate system prompts for Anthropic, GPT, Llama…):
     the specialist prompt (Stage 8) gets small per-family variants.
   - **Every model request reconstructable from the log** (DeepSeek "model-visible means logged").
   - **Sub-agents with their own context** for long reads (e.g. "read this 40-page section and report the
     torque table"), returning a short report; the same mechanism runs council members.
10. **Check set v1 (B1, manual set).** Cases with known answers that test function, not speed: a look-up,
    a how-to, a follow-up chain, a structured answer, a figure-only value, a question the manuals don't
    cover.
    Drafted by Claude from the owner's manuals; the owner confirms the answer keys. Later stages add theirs.

**Owner rulings (2026-12-04).** Strands is bundled in the exe (not an optional extra), so the bake-off runs from
the installed app. Settings → Models → **Agent loop** picks the loop per question: Own loop (default), Strands
(Strands' own model clients), or Strands on the app's backends (only the loop differs). Loops are registered in
`AGENT_LOOPS`; a new loop is one adapter class that emits the contract events.

**Bake-off runner (T2.2, built 2026-12-06).** `Bakeoff` in the BAKE-OFF section of `app.py`; Settings → Performance →
**Agent loop bake-off** (loop tickboxes, all on, at least one; vision model; step-card questions 0–5; uses the models
ticked for the stress test) and `--bakeoff --loops own,strands,strands-app --models … --vision-model … --step-questions N`.
How each column is measured, per loop, on the first local model ticked:
- **Thinking on / off, num_ctx:** every local request goes through `WireTap`, a recording proxy in front of the engine,
  so the `think` switch and `options.num_ctx` are read off the request bodies the engine actually received, not
  trusted to the adapter. A model without the "thinking" capability is marked "model can't think".
- **Tool images:** the vision model is asked to `view_page` page 1 of the first manual; "yes" only when a request
  after the tool call carries the image.
- **Step cards:** `structured_answer()` (the app's real path, also used by the stress test) on up to 5 fixed how-to
  questions; % schema-valid.
- **First token / short answer:** median over the thinking-on and thinking-off runs of one look-up question.
- **Stop latency:** Stop is pressed at the first streamed word of a long question; seconds until the loop ends.
- **Check set:** `checkset/manual-v1.json` scored by `score_case(case, {"text", "read", "ok"}) -> {"pass", "why"}`
  (T2.1); follow-ups are asked in the same conversation. Until T2.1 lands the column reads "waiting for T2.1".
- **R1:** with 2 local + 2 cloud models picked, all four answer at once through the loop; pass when all four
  stream and finish.
- **Extra install MB, import s, adapter lines:** the loop's own dependency closure minus the rest of
  `requirements.txt` (from source; the exe shows "n/a", CI's numbers apply), a fresh-interpreter import of
  Strands, and the source lines of the adapter's classes and helpers.
Output: `perf/<run>/bakeoff.json` + `bakeoff.html`, opened from Past runs like a stress-test report; the CLI prints
the same scorecard. Every bake-off request is in the Models log (`purpose: bake-off`).

**Done when.** All answers go through the AgentLoop; the default adapter is chosen by the scorecard;
smolagents and LiteLLM are gone; no check-set case and no stress-test number worse than baseline.

## Stage 3: Live answers: tokens, thinking, tool activity, Stop  [ ]

1. `delta` events render Markdown as it arrives; citations become page links as they appear.
2. `thinking` streams into a collapsible Thinking panel (D4), collapsed when the answer starts.
3. Tool timeline under the bubble ("Searching … 8 hits", "Reading Brake_System.pdf p.40") with times.
4. **Stop** (button and Esc) cancels the stream and tools within 1 s; the partial answer is kept, marked
   "stopped".
5. Footer per answer: model, engine/GPU, total time, time to first token, tokens/s, tool calls, load time.
6. Budget meter in the tool timeline ("tool calls 12 / 25 · 1:40 / 5:00"); limit reached → the model's
   write-up of what it found and what is left, and a **Keep going** button (D3).

**Done when.** First words appear while the model is still writing; Stop works within 1 s.

**Rulings (2026-12-04, while building; the owner can overturn any of them).**
- Stop cuts the HTTP stream itself: while the engine is still silent (loading the model, reading the prompt) the
  wait for its first byte is abandoned at once, and mid-stream a watcher shuts the socket down so a blocked read
  returns. On Windows a blocked read can ignore the cut socket (and `close()` waits for it), so streams are read on
  a helper thread (`_StopLines`) and the answer ends within 50 ms of Stop whatever the socket does; the close
  happens off the answer's thread. Running tools get 0.5 s to finish (`LOOP_STOP_GRACE_S`). Measured: 0.04–0.21 s
  from Esc to the stopped answer on screen (fake model, real UI); the backend tests require < 1 s with a real HTTP
  server (silent and mid-stream) and with a Windows-like read that never returns.
- A stopped answer skips the step-card pass (another model call): the text so far is shown as written, marked
  Stopped; half-written step-card JSON is never shown raw. The session keeps it, marked "[stopped by the user]", so a
  follow-up knows.
- While the answer is step-card JSON (the v0.3 format, until Stage 4's D2), the bubble shows "Writing the step
  cards… N characters" instead of raw JSON; prose streams as Markdown with page citations as links.
- Text the model writes before a tool call, or before a completion-check reminder makes it answer again, moves into
  the tool timeline (italic) so the live text always holds the current attempt.
- Thinking: open while it streams, folds when the answer starts (unless the owner opened or closed it); saved with
  the answer in the chat file (D4) and shown there collapsed; never sent back to the model.
- Footer: model, where it ran, total time, first token, tokens/s over generation, tool calls, load time, and the
  loop when it isn't the own loop. "Where" is the engine plus its GPU/CPU share from `/api/ps`; per-card placement
  arrives with Stage 9. Load time is the time to get the model ready before the question (the app loads it ahead
  of the first request), shown from 0.5 s.
- Keep going: the same model carries on with a fresh budget of the same size; the step-card pass and the chat
  summary still use the original question.

**Owner review (2026-12-04, from annotated screenshots).**
- Live bubble made compact. One header line: the role, the model and chips for tool calls against the budget (with
  a small bar), tokens written, tokens a second and context, plus Stop. **Thinking** is one strip whose last line
  scrolls as the model thinks; click it to open the full text (up to 45 % of the window, resizable). **Activity**
  is one strip showing the last three actions, rolling up like film credits, with the oldest fading out at the
  top (45 px); click it to see every call. Neither restarts while tokens stream: the bubble is updated in place,
  piece by piece. Finished answers keep both strips, collapsed; the tool list is saved with the answer.
- The "Answering…" pill is gone. A working indicator sits at the bottom of the live answer: four orange dots spin
  on a tilting axis, unravel into a line, get typed out one by one, then gather and spin again. Next to it is
  what the model is doing (Thinking, Searching, Reading, Writing) and the time.
- The context bar at the bottom rises live while the answer is written; the meter events carry the model's held
  context and the tokens written.
- **Monitor pill** (top right, with a chevron): donuts with the live number inside. Default: VRAM per used GPU
  (the owner didn't pick; VRAM shows whether a model fits). GPU load, CPU and RAM can be added. The pill gets
  wider with each donut. Its panel shows each GPU (load donut, VRAM bar, temperature, power, clock, 90 s
  sparklines), CPU and RAM, the models in memory, what the app is doing, engine status and notices. A gear opens
  Settings → Monitor. Data: `/api/perf/live`, once a second.
- **Chat menu** under the Chat tab (Ctrl+K); New chat leaves the top bar. It has New chat (Ctrl+N), New private
  chat (Ctrl+Shift+N: never saved, never listed, and the logs keep timings and counts only), search across
  questions and answers, Recent chats with pinned ones first (pin, rename, delete, open in a side panel). For this
  chat: rename, pin, export (Markdown, PDF, Word, HTML, text), open in a side panel, open in a new window, delete.
  Chat settings is at the bottom. Every answer gets **Copy** and **Branch**: Branch starts a new chat with
  everything up to that answer.
- **Side panels**: any chat can open in its own resizable panel beside the chat and the diagram viewer, and
  several can be open at once. A panel's citations open in the main viewer.
- Composer: Diagrams is now a round button on the left with a new schematic icon, and it toggles the viewer. The
  message box is taller, and the context bar is twice as thick.
- **Settings → Chat**: default mode; max tool calls (model default, 5–100, or no limit) and max time per answer
  (these feed D3 until the model panels of Stage 10); web search (Web extras for now); open cited diagrams
  automatically; Thinking and Activity compact, expanded or hidden; the footer numbers; text size and spacing;
  notify when done (taskbar flash and window title, a chime, only after N seconds); the chats folder (Change…
  moves the chats); and delete old chats (pinned ones kept). **Settings → Monitor**: which donuts the pill shows,
  with a preview.
- **Monitor donuts (owner, second pass):** the owner's example style (grey track, solid band, the percentage
  inside), with a label under each. Default layout: CPU, RAM (used of the total the app reads), then two per
  graphics card: load and VRAM (used of the card's total). Every donut shows a percentage; the GB are in the
  tooltip. Colour slides smoothly from green at 0 % to red at 100 %. The pill and the panel update in place, so band
  and colour change smoothly. A glow on the donuts was tried and taken out (owner, 2026-12-04: "we'll come back
  to it another time"); nothing of it is in the code. The status dot is replaced by a state icon: three dots, the working
  animation's smaller sibling. It is red and still when no model is loaded and nothing runs, orange and still
  when a model is loaded, and green and animated while answering or stress-testing (`/api/perf/live` →
  `active`). Its speed eases up in about 0.3 s and down in about 0.6 s, with a glow that follows the speed. Per-donut
  colours and styles come in the monitor spec later.

## Stage 4: Free chat and follow-ups; step cards, diagrams and job help on demand  [ ]

1. Default answer = streamed Markdown with citations; the model may explain, ask back or disagree.
2. Step cards via structured output (D2); `parse_answer`'s page checks still apply to manual sources;
   every step shows its source and tier (D8); off-manual jobs show the D10 tags (Manual · Manual, changed
   · New · Dropped); "Show as text" toggle.
3. **Diagrams** (D9) drawn in the answer: the job as a step-by-step flow linked to the step cards, with
   manual, changed and new steps drawn differently; layout and plumbing; wiring. Invalid spec → numbered
   list.
4. **Job help** around the cards, each item with its source: parts list (stock parts from the manuals,
   new parts from the vendor), tools list, torque table (manual values for stock fasteners, vendor values
   for new parts), time and difficulty (labelled as estimates), before-you-start checks, after-the-job
   checks (leaks, first start, what to datalog).
5. **Job sheet export**: step cards, diagrams and tables to PDF, Markdown or Word for use in the garage
   (D6 formats).
6. Follow-ups use the real message history; summarise oldest turns in the background past 70 % of context.
7. The regex router goes; which model answers is set by the model panels (Stage 10).

**Done when.** Check set: follow-up chains pass; ≥ 95 % schema-valid step cards and diagram specs; how-tos
still get cards; a manual job comes with a flow diagram, parts and tools lists and a torque table, and
exports as a job sheet.

**Built (V4.16).** Rulings taken while building (owner can overturn):
- D2 default taken: the model answers in Markdown (`ANSWER_STYLE_PROMPT`); a second, short format pass
  (Ollama `format` = `ANSWER_SCHEMA`) turns it into step cards. Setting **Chat → Step cards**: Auto (two or
  more numbered steps), Always, or Ask (a "Make step cards" button). A failed format pass leaves the text
  answer; v0.3 JSON answers still parse.
- Each step carries its tier (manual / manual, changed / vendor / web / general); manual steps keep
  `parse_answer`'s page check. D10 tags wait for Stage 6 (web research) to have something to tag.
- The flow diagram is built by code from the cards (top-down for a how-to, left-right from the symptom for a
  diagnosis), so it is always valid; clicking a box opens its card. The model may add a layout or wiring
  spec (≤ 40 nodes); an invalid spec is dropped and the numbered list stands. Mermaid 11.17.2 is vendored
  (MIT).
- Job help: before/after checklists, tools, parts, torque table, time and difficulty (labelled estimates).
- Job sheet: PDF (text, tables, then a page per diagram), Word or Markdown. Diagrams go in as PNGs drawn by
  the browser, because MuPDF's SVG support drops Mermaid's styles and overlaps its text.
- History: past 70 % of context the oldest turns are summarised in the background; the last 3 turns stay
  word for word.
- Item 7 (regex router) moves to Stage 10, where the model panels replace it.

## Stage 5: Vision: models see manual pages, figures and photos  [ ]

1. `view_page`, `view_figure` (crop + legend), `zoom` return images to vision-capable models only.
2. `mark_part` lets the model place the orange ring and a label itself, on manual figures and on fetched
   images (vendor install photos); the locator stays for text-only models.
3. Image budget per turn (default 4); older images replaced by a placeholder line.
4. Photo attachments compared against manual figures.

**Done when.** Check set: a torque value shown only in a figure is read correctly; the photo case passes.

**Built (V4.17).** Owner rulings 2026-12-04: image budget 4, settable (Settings → Chat → Images per answer,
1–12); photos by attach button, paste, drag and drop **and the phone camera by QR code**; the model's marks use the
same orange ring and label as the locator.
- Tools (vision models only): `view_page`, `view_figure` (crop + legend text), `zoom` (into any image, sharper
  render), `mark_part` (ring + label, optional step number, ≤ 12 per answer). Every image gets an id (image1 …) that
  carries on from the question's own images (the photos first, then candidate figures), with 0–1000 coordinates.
- Marks on manual pages replace the locator's guess for that step's ring (`how: model`); marks on photos are drawn
  over the photo at the top of the answer ("Marked on your photo").
- Image budget: the newest N tool images stay; older ones become a placeholder line (both loops). The user's
  photos always stay.
- Phone photos: a QR code opens a page served on the local network only while a link is open (random token,
  15 minutes, 20 photos), the app's own API stays on 127.0.0.1. Photos arrive as attachment chips. HEIC is refused
  with a hint to set the camera to JPEG. Windows asks once to allow private networks. QR by segno (BSD-3).
- Photo prompt: compare shapes, bolt patterns and connectors with the figures, ring the part on both.

## Stage 6: More tools: web research, engineering maths, data analysis  [ ]

**Goal.** Give the models what off-manual questions need (R6): the web, real calculation and the owner's
own data, with every result traceable.

1. **Web** (D5): `web_search`; `fetch_page` and `fetch_pdf` (vendor datasheets) keep the fetched text so
   Core can check quotes against it, and record URL, date and source tier (D8). Images on fetched pages
   (compressor maps, dyno charts, diagrams) go to vision models through the same path as manual figures.
   Robots check, private-address guard on every redirect, size and time limits.
2. **`calculate`**: unit-aware arithmetic (Nm/lb-ft, bar/psi, °C/°F, mm/in, L/qt, g/s, lb/min, kg/h,
   cc/min).
3. **`engineering`** (D7): documented formulas with units and validity ranges, e.g. pressure ratio at
   altitude; engine airflow from displacement, rpm, volumetric efficiency and boost; power from airflow and
   air-fuel ratio; fuel flow and injector duty cycle; intercooler outlet temperature from efficiency;
   torque and power; gearing and road speed; compression ratio. Each result returns the formula, the inputs
   with units, and a warning when an input is outside the formula's valid range.
4. **`analyze`** (D7): Python in the sandbox for the owner's data (datalogs as CSV, dyno files,
   measurements). Returns text, tables and data series the UI draws as a chart in the answer. Sandbox
   verified on the owner's PC.
5. Every calculation and analysis call is logged with inputs and output so Core can re-run it (Stage 11).
6. Owner data in: attach CSV logs alongside the existing photo attachments.
7. Vehicle notes: `remember`/`recall`, per car, confirmed by the owner, editable in Settings (engine code,
   stock or modified parts, tune, measurements).
8. Manual tools: manual filter on search, `read_pages`, exact-phrase `find_in_manual`, `table` extraction,
   and `follow_refs`: a procedure's cross-references (e.g. "remove the heat shield, see page Y") resolved
   to the referenced pages, so the D10 skeleton is complete.
9. Settings → Tools: on/off per tool.
10. **Check set: off-manual set v1 (B1)** starts here, from the owner's examples.

**Tests.** Unit conversions; each formula against worked examples; out-of-range warnings; the sandbox
blocks network, files outside scratch, disallowed imports and runaway CPU/RAM/time; a logged call re-runs
to the same result; quote checks against fetched text.

**Done when.** Check-set cases for web tips, unit conversion and remembered engine code pass; the first
off-manual case (owner's example: a bigger turbo on the CC 2.0T, starting from a product-listing
screenshot) is answered as a D10 job (manual skeleton, fitment check, researched differences, engineering
check), with every number re-runnable and step cards, a diagram and a merged torque table (Stage 4) in
which every step and value names its source; web tools are absent from the schema while Web is off.

## Stage 7: Knowledge store v1: a database behind the tools (video-ready)  [ ]

> Designed in `docs/superpowers/specs/2026-12-01-knowledge-store-design.md` (approved 2026-12-01; section 2a maps
> every step below to it). Build order: P1–P2 after Stage 1, P3–P4 as Stage 7b after Stage 6.

**Goal.** The owner's car-repair information lives in a database that grows (several data types, video
later), behind the same tools, so no harness or council code changes when the data does.

**Steps.**
1. Start with K2: the owner's list of data types and expected sizes.
2. SQLite stays the system of record. Typed tables: documents → pages → regions (text, figure, table);
   procedures and steps (with step ids, so a D10 job can point at the manual step it keeps, changes or
   drops); specs (values with units, torque, capacities); parts; vehicle notes; photos and
   media. Every row has a stable **evidence id** and a renderable source (page crop, photo, later a video
   segment with keyframe).
3. The hybrid index (BM25 + embeddings + RRF) moves onto the store; choose a vector index that scales to
   the owner's expected size (measured in this stage).
4. Tools become store tools: `search(query, types, vehicle)`, `open(evidence_id)` → text + image,
   `get_table`, `get_spec`, `notes.read/write`; the quote rule works on any evidence id.
5. Importers: the existing PDF library migrates without re-indexing from scratch where possible; new types
   get importers as the owner adds them.

**Done when.** All existing tools run on the store with no harness change; citations point at evidence
ids that render in the GUI.

**Rulings (2026-12-04, while building; the owner can overturn any of them).**
- `Library` keeps its public methods and moves onto `<library>/carlib.db` (default `data_dir()/library`). Three
  connections: lookups, searches and one writer, so status calls never wait for a search and readers see the
  last committed state while a manual is re-imported. A re-import keeps the source id: evidence ids stay valid.
- Migration from v0.3's `index.db` runs inside the first index run (background, with page progress), not when
  the library opens: text, OCR and embeddings are reused for unchanged PDFs; renders and figures are made. Then
  `index.db` is renamed `index.db.v03` and kept as a backup.
- `sources.sha256` is not unique (the same PDF under two names is allowed); manuals are keyed by relative path.
- Figure analysis crops are stored at 300 dpi (the markup code's resolution), not 2×, so ring placement is
  unchanged. The per-figure code OCR is skipped on pages whose full-page OCR shows nothing code-like; table
  detection (~0.3 s a page) runs only on pages with at least two values with units.
- Page services read the store; a stand-in library or a page imported without extras falls back to the PDF.
- Tools: the v0.3 names (`search_manuals`, `read_page`, `list_manuals`) stay model-facing until Stage 2's
  registry (the v0.3 page check and prompts key on them); new: `open`, `get_spec`, `get_table`, `lookup_dtc`,
  `lookup_diag`. `open(pg:..)` counts as reading the page.
- `library_folder` changes only through Library → Move (copy, verify, switch, then delete the old copy); a folder
  that already holds a library (a backup) is used as it is: that is Restore.
- Every pack row of every key goes to `pack_rows` (not only untyped keys), so the export is exact (checked against
  the real 1.49 M-row pack); typed tables are the query index. Pack source tier: technical reference.
- Only VW-group and generic OBD-II fault codes become search chunks (26,882 for the current pack); other makes
  are exact lookups. Embedding runs shortest-first in batches of 32: the real pack's import was killed at 6 GB
  with the old one-call embedding; now memory stays flat.
- Float vectors stay: 1 M synthetic chunks search in 2.0 s p50 on a 2-vCPU VM (numbers in the spec, 6.7).
  `--store-bench N` re-measures on the owner's PC.

## Stage 8: Model profiles and the unlocked specialist prompt  [ ]

1. Profiles from the engine (capabilities, context length, family, template), cloud specs, the stress test (speed, VRAM) and the check set (quality):
   think default and switch style, sampling, useful context, KV type, vision flag, **measured VRAM**,
   **tool-call reliability** and **council reliability** scores, and a **recommended tool budget**: the
   smallest max-tool-calls value at which the model's check-set accuracy stops improving (fills the D3 slider
   default for that model).
2. System prompt: VW/Audi-literate specialist; manuals/store are the authority and always cited; general
   knowledge and web allowed and labelled; ask when ambiguous; use tools freely. Short and stable.
   For off-manual questions (R6) an engineering method: state the goal; list knowns with sources (the
   manual's stock specs first); state assumptions; compute with the tools, units always; sanity-check
   against stock values and physical limits; give a range and the biggest uncertainty; list the risks
   (fuelling, clutch, cooling, knock, reliability, emissions and legality) and what to measure on the car
   to confirm.
3. Thinking per model and per question (owner toggle + "think harder" for diagnosis).

**Done when.** No model-specific failures in the check set for the owner's installed models.

## Stage 9: Local engines and GPU placement: Ollama, llama.cpp or both; N models on M GPUs  [ ]

**Goal.** As many local models as the GPUs can hold, each placed deliberately, on either engine (E1),
running in parallel with any number of cloud models (R1, R2). GPU defaults and preferences come from the
owner's separate GPU session; this stage builds the machinery.

**Files.** `app.py` (ENGINE: `EnginePool`, `LlamaCppEngine`; PLACEMENT: `Placement`, `plan_placement()`;
BACKENDS: `LlamaCppBackend`), `ui/*` (placement shown on model panels), `tests/test_placement.py`.

**Steps.**
1. **Engines.** The existing Ollama manager becomes one engine type; `LlamaCppEngine` adds llama-server
   (downloaded on first use, pinned version, renamed binary, own port, Job Object). Both headless.
   `LlamaCppBackend` implements the Backend contract (thinking via `chat_template_kwargs`, JSON schema,
   images via the model's image-encoder file, tools, timings). `LlamaCppEngine` also accepts an optional
   **draft model** per panel (llama-server's draft-model, draft GPU and draft-length options), so Stage 12
   can test speculative decoding; it counts in the placement plan like any other model.
2. **Engine pool.** Any number of engine processes. To pin models to cards, Ollama runs one instance per
   GPU group (`CUDA_VISIBLE_DEVICES` per instance, own port, shared model folder); llama.cpp uses
   per-model device and split settings. Both pinning methods are verified on the owner's PC.
3. **GPU inventory.** `detect_gpus()` (name, total/free VRAM, PCIe link) + the owner's ticked cards + CPU.
4. **Fit estimate** per model: weights + KV cache for its context and KV type + image encoder + overhead;
   replaced by the measured VRAM from the profile after the first load.
5. **`plan_placement(models, inventory)`** (pure function): one model per GPU when it fits (parallel, no
   cross-card traffic); split across cards only when a model fits no single card (llama.cpp split mode or
   Ollama's own spreading); CPU only when chosen; returns a plan plus, for each model that can't start
   now, a reason (queued, needs swap, won't fit).
6. **Admission control.** Before every load, check free VRAM on every card across all engines; unload the
   least-recently-used model only if swapping is allowed (existing switch); otherwise queue with the
   reason shown. Two engines never load onto the same card blind (Both mode).
7. **Concurrency.** Models on different cards run in parallel; models sharing a card queue. Cloud calls
   always run in parallel, within each provider's rate limits.
8. Model library: Ollama library pulls (existing) and GGUF files from Hugging Face for llama.cpp (search,
   download, image-encoder pairing); test whether llama.cpp can load models Ollama already downloaded.

**Tests.** `plan_placement` with simulated inventories of 1, 2, 4 and 6 GPUs (24 GB and mixed sizes): 6
local models placed one per card on 6 GPUs; a model too big for one card gets split; reasons for
queued/won't-fit; admission never over-commits VRAM across two engines; R1 on fake engines.

**Done when.** On the owner's PC two local models (one per compute GPU) + two cloud run at once on Ollama, on
llama.cpp and with one model on each engine (R1); a simulated 6-GPU inventory places 6 local + 2 cloud (R2).

## Stage 10: Model panels: one model by default, "+" to add as many as fit  [ ]

1. Default: **one open model panel**; its **Load model** picker lists every usable model grouped as
   **Local · Ollama**, **Local · llama.cpp** and **Cloud** (providers with a saved key). One model does
   everything: no checker, and the decision router (Stage 10b) only tags the question (system, needs, thinking).
2. Under it a collapsed **"+"** panel; clicking it opens a new model panel and a new "+" appears below.
   No limit on panels (R2); each shows engine, placement (GPU n / split / CPU / cloud), a VRAM bar, and,
   when it can't start now, the reason from the placement manager. × removes a panel.
3. With two or more models, each panel has a **Purpose**: **Researcher** (answers), **Checker** (checks the
   researcher's answer against the cited sources with the same tools; corrections only with a quote), or
   **Council member**. One Researcher unless consensus is on.
4. **Consensus** switch, Off · Auto · Always (C8): when the council runs, every panel becomes a council
   member (Stage 11); otherwise the purposes apply.
5. Each panel has the **budget sliders** (D3: max tool calls, max time) with the model's recommended value
   marked; panels show profile details (Stage 8); saved panel sets replace presets; v0.3 settings migrate.

**Done when.** The owner builds a 1-model set-up, a researcher + 3 checkers (2 local + 2 cloud), and a
4-member council (2 local + 2 cloud) in the UI, and each answers.

## Stage 10b: Decision router: a small model decides where every question goes before anything runs  [ ]

**Goal.** Owner (2026-12-05), after vLLM Semantic Router v0.5 (D11): a small decision model reads every question
before the agent loop and decides which car system and area it is about, what kind of request it is, how hard it
is, which tools it needs, whether to think, and which model answers; the app then loads that model
automatically. It replaces the regex router (A8, removed in T10.4) and keeps retrieval to the right system, so a
radiator question can't come back with a trunk-lid figure.

**Ported from vLLM-SR (not embedded):** one decision model answering typed questions with probabilities; plain
rules acting on those outputs; small model first, hard cases escalated ("System One Auto"); escalation on tool
failures; every decision recorded.

**Built first (T10b.0 → T10b.0a, owner 2026-12-05 "just build", base chosen 2026-12-06).** The area filter runs on
catalogue v2's tags (repair group → system, titles → zone and side, per page and figure); T10b.0's own keyword
tagging (`page_tags`) was taken out so there is one set of tags. On top of the catalogue's search (question area
first) the `search` tool now:
- keeps to one area: the area the search words name (a catalogued part, else a zone word), else the area of the
  user's question; follow-ups ("what torque for that one?") keep the last question's area. Engine bay and front
  count as neighbours (a radiator job goes through the lock carrier); pages with no area are always kept;
- takes `zone` (front, engine_bay, cabin, rear, underbody, roof, wheel, or "all") and `system` (a repair-group
  system name or number) for a step in another area;
- shows every area and says so when nothing in the area matches, and ends with the area it kept to and how many
  pages from other areas it left out;
- shows the area in the tool timeline ("8 hits · engine bay, front").

**Keyword tags as a second layer (T10b.0b, owner 2026-12-06, "option 1": one main tag per page, plus extras).**
- The repair group and titles still decide a page's main system and zone. Only where they leave a blank do words
  in the page's own clean text fill it: the system only when the page prints no repair group (an unknown group is
  flagged, never guessed); the zone from the zone words in the text (two or more hits, a clear winner), else the
  keyword system's usual zone. `pages.filled_by` says which fields the keywords set.
- Up to two extra systems per page (`pages.systems_extra`, each at least half the score of the strongest), e.g.
  the radiator page also covers Body (bumper, lock carrier). Search's `systems` filter and the search tool match
  them; they never change the main tag, the zone or the picture picker. Hits show them as "also Body".
- Owner edits (`cat_by='owner'`) win over both; `CATALOGUE_VERSION` 2 re-runs the rules pass on start-up, so
  existing libraries get the layer without re-importing.

**Steps (router, T10b.1–T10b.5).**
1. **Decision schema** (structured output; every field with a probability): `system` (set, the same tags as
   `CAR_SYSTEMS`), `area` (choice), `type` (spec look-up · how-to · where-is · diagnosis · off-manual /
   modification · follow-up · free chat · off-topic), `difficulty` (0–1), `needs` (set: manual pages ·
   figures / vision · web · calculation · data analysis · video clip · diagram · photo comparison), `think`,
   `council` (an input to C8 Auto), `vehicle` (span).
2. **Where it runs (owner: CPU and RAM preferred, GPU optional).** Settings → Router → Device: **CPU** (default)
   · GPU n. A small model (0.6–4B class, chosen by the routing set and its CPU speed) loaded at session start,
   kept for the session, freed on close (R5); counts in the placement plan only when put on a GPU.
3. **Model choice (owner: auto-load).** Rules act on the decision and choose among the owner's panels only:
   easy manual look-ups → the fastest capable panel; hard questions, diagnosis and off-manual work → the largest
   panel with thinking on; needs vision → a vision panel; `council` yes with Consensus on Auto → the council.
   The placement manager loads the choice automatically (swapping if allowed; with swapping off it picks among
   loaded models and says so). Low router confidence → the default panel, never a guess.
4. **Retrieval and tools.** The router's `system` replaces the rule-based question systems of T10b.0; only the
   needed tools go into the schema (the Web switch still wins, D5); `think` per question (Stage 8 can override).
5. **Escalation (small first).** To the next bigger panel when the completion check still fails after the
   fix-up retries, when the tool-error rate passes a threshold, or when the model says it can't answer from the
   evidence; shown in the timeline.
6. **Route chip** on every answer (system, type, model, think, why); click to re-run with another model or
   route; overrides logged. Settings → Router: on/off, device, router model, confidence threshold, escalation.
7. **Logged:** every decision to the Models log (`purpose: route`) with probabilities, rule, chosen model,
   load/queue time, router latency, escalations, overrides.
8. **Routing set (B1):** ~100 questions labelled with system, area, type, needs and difficulty, drafted from
   the owner's manuals and confirmed by him; marked by code; the stress test measures routing time on CPU and GPU.

**Done when.** Every answer on the owner's PC goes through the router; routing set: system ≥ 95 %, type ≥ 90 %;
routing adds ≤ 2 s on CPU once loaded; the radiator question never returns a trunk figure; an escalation is
seen in a real run.

## Stage 11: The council: consensus mode for 2 to N models  [ ]

**Goal.** The owner's design: every member researches and answers, every member checks the others'
sources, they talk only to settle disagreements, at most three rounds, a model yields when the evidence
says it is wrong, all surviving answers are shown if still split, and the owner watches it happen. Its
main job is the questions the manuals don't answer (R6), where members reason with web sources, maths,
physics, engineering and data analysis; manual look-ups need only one model and a page check (C8).

**Why it is built this way.** Majority voting over independent answers accounts for most of the gains
usually credited to multi-agent debate (Choi, Zhu & Li, NeurIPS 2025), and free debate makes models drop
correct answers under peer pressure, worse in mixed-strength groups (Wynn, Satija & Hadfield 2025).
Gains come from different model families (ReConcile) and from debate grounded in evidence the members
fetch themselves (Tool-MAD). The manuals and the knowledge store give this app that evidence. The
**research jury** structure is ported from ProofAgent's evaluation jury: independent ballots, a blind
re-vote before any debate, debate only on split items, a tally done by code, ballots that carry quotes.
Off-manual questions have no page to settle a claim, so evidence widens to fetched web sources, re-run
calculations and the owner's data, each with a tier (D8). Members disagree most here, so checking each
other's sources and calculations has the most to catch. It cannot fix errors every member shares (all
finding the same bad forum post), which is why tiers and re-runs matter and why the blind side-by-side
(B1) decides whether the council beats a vote.

**Protocol.**
1. **Independent research.** Every member runs the full agent loop alone, scheduled by the placement
   manager (cloud in parallel; local models in parallel where each has its own card, otherwise queued).
   Each answer is turned into **claims** (structured output): statement, value + unit (or range), and
   its evidence: manual or web quotes, owner data, calculation ids, labelled assumptions. For a D10 job,
   the fitment verdict and every Changed, New or Dropped step are claims too.
2. **Verification by Core.** A quote counts only if that member opened or fetched the source during its
   own run and the quote matches the stored text. A calculation counts only if Core re-runs the logged call
   and gets the same result, and every input traces to evidence or a labelled assumption. A claim that
   departs from manual data is flagged and must say why the manual doesn't apply (e.g. an aftermarket
   part). Unverified claims carry no weight; the rest are weighted by tier (D8).
3. **Alignment by Core.** Numbers and units normalised in code; ranges compared by overlap; a cheap model
   only matches non-numeric claims. Claims all members agree on are settled at once.
4. **Blind re-check (round start).** For each disputed claim, every member sees the opposing **verified
   quotes only** (anonymised, C4), not the others' reasoning, may research again, and re-answers on its own.
5. **Evidence-only debate (only stage where members talk).** For claims still split, a debate room
   limited to those claims, for members with debate seats (C5). Every message must carry a verified quote
   or new evidence, or a yield. A member may change its answer only by citing a new verified quote; Core
   rejects a change without new evidence (anti-sycophancy) and records every yield ("Answer B withdrew 25
   Nm: p.41 says 35 Nm"). "No new evidence" ends a member's turn. On off-manual claims members attack
   inputs and assumptions: Core re-runs one member's calculation with another member's sourced inputs and
   shows whether the conclusion still holds (e.g. "holds only if volumetric efficiency ≥ 0.9"). Budgets per
   C3.
6. **Tally by code (C1).** Weighted by verified evidence × source tier × measured reliability. Steps 4–6 form one
   round; **at most three rounds**.
7. **Result.** All settled → one answer (C2) marked "agreed by N of N" with each claim's source and who
   confirmed it, plus the yields. Still split → **all surviving answers side by side** (C6) with their
   quotes; settled claims above them. Off-manual answers come as a recommendation with ranges, the
   assumptions, the sources by tier, the calculations (re-runnable), the risks and what to verify on the
   car, plus the guidance (Stage 4): step cards, diagrams, parts, tools and torque table, each step marked
   with its source and the members that confirmed it; a split shows the exact assumption or source the
   members disagree on.
8. **Progress panel.** One row per member (model, engine/GPU or cloud, phase, sources opened, tokens,
   time, cost); round x / 3; settled / disputed counters; budget bars; the live debate room; estimated
   time and cost before start (C7); Stop keeps what is settled.
9. **Checker purpose** runs steps 2–3 on the researcher's answer with tool access and applies only quoted
   corrections. The v0.3 `_two_answers`, `diff_answers`, `_debate`, `vote_supported`, `_review` are removed.
10. Everything goes to the Models log and exports.

**Tests.** Fake backends: claim extraction; a ballot without a source-open tool call doesn't count; a
fake quote is rejected; blind re-check hides reasoning and names; a flip without new evidence is
rejected; yields recorded; three-round cap then side-by-side; tally weights; Stop keeps settled claims;
a calculation that doesn't re-run is rejected; an input with no source or assumption label is rejected; a
claim departing from manual data without a reason is flagged; re-run with swapped inputs; an 8-member
council (6 local on a simulated 6-GPU inventory + 2 cloud) completes with correct scheduling.

**Done when.** On the owner's PC a 4-member council (2 local + 2 cloud, R1) runs with every phase live,
including an off-manual question (e.g. an aftermarket turbo); the check set compares best single model,
majority vote and council (manual set by code; off-manual set by code checks and the owner's blind
side-by-side) and the stress test compares time; Auto (C8) uses the council only where it beats the vote.

## Stage 12: Speed pass (measured by the stress test)  [ ]

Targets from the Stage 0 baseline (e.g. first token ≤ 3 s once loaded; look-ups ≤ 10 s); reload on a new
session is not a target (R5).
1. Stable prompt prefixes so engines reuse their KV cache; append-only history.
2. No reloads within a session: same context, KV type and placement on every request to a model.
3. Compact tool results; image budget.
4. Context and KV type per model chosen so each model fits its placement (with the GPU session's defaults).
5. Lazy imports; installer size and launch-to-interface time reported per CI build (B2).
6. **Speculative decoding bake-off** (owner, 2026-12-06; needs Stage 9's llama.cpp engine). A small draft
   model from the same family (same tokenizer, e.g. a 0.6–1.7B Qwen for a 27B Qwen) proposes tokens and the
   big model checks them in one pass, so output is unchanged and only speed moves. Stress-test workloads,
   each run with the draft off and on: the 27B on one compute GPU and the 27B split over both compute GPUs; draft on the
   same card as its model vs the other compute GPU (GPU only: the owner never runs a draft on CPU, 2026-12-06); a few
   draft lengths; VRAM left over on each card, so spare VRAM goes to the draft or to more context, never wasted. Measured: generation tokens/s, time to first
   token, the draft's acceptance rate, extra VRAM, and the same check-set answers (any change is a bug).
   It runs alongside the other GPU loads in the R1 set-up (2 local + 2 cloud) to show whether the gain holds
   when a card is shared. Result: a per-panel **Draft model** setting (Off by default) with the measured
   best pairing recorded in the model profile (Stage 8). NVIDIA Model Optimizer was reviewed for this and
   not taken (2026-12-06): its checkpoints target TensorRT/TensorRT-LLM rather than GGUF, and FP8/FP4 need
   Ada/Blackwell, not the compute GPUs.

## Stage 13: Acceptance on the owner's PC and v0.4.0 release  [ ]

Owner runs the stress test, the check set and `docs/ACCEPTANCE-v0.4.md` (written in this stage): logs and
exports; live streaming, Stop, thinking; follow-ups; photo and figure questions; web; unit conversion;
engineering calculations and datalog analysis; vehicle notes; knowledge store citations; model panels on
both engines; **R1** (2 local + 2 cloud at once) in checker and council set-ups; a 4-member council with a
disputed claim and an off-manual engineering question (R6) that ends in step cards, a diagram and a job
sheet. Release: owner creates `v0.4.0` in the GitHub UI; PR `build/v0.4` → `main` only when he says so.

## Stage 7b (was v0.5): Video in the knowledge store, and Revline pack export

> Moved into v0.4 by the owner (2026-12-01): spec phases P3 (video, exact clip start, 3 s lead-in) and P4
> (Revline pack export with a parity test).

Video as timestamped transcript segments plus keyframes (every N seconds or on scene change); transcripts
in the text index, keyframes in an image-capable index; `media.open_segment` returns segment id,
start–end, transcript quote and 1–3 keyframes; citations "video X @ 03:12–03:40" with a verbatim
transcript quote, so the quote rule carries over unchanged.

---

## References

- Choi, Zhu & Li, *Debate or Vote* (NeurIPS 2025). https://arxiv.org/abs/2508.17536
- Wynn, Satija & Hadfield, *Talk Isn't Always Cheap* (2025). https://arxiv.org/abs/2509.05396
- Chen, Saha & Bansal, *ReConcile* (ACL 2024). https://arxiv.org/abs/2309.13007
- Jeong et al., *Tool-MAD* (2026). https://arxiv.org/abs/2601.04742
- Karpathy, *llm-council* (2025). https://github.com/karpathy/llm-council
- ProofAgent Harness (jury consensus: independent / delphi / debate). https://github.com/ProofAgent-ai/proofagent-harness
- Strands PR #6295 (Ollama thinking) and #6000 (Ollama structured output). https://github.com/strands-agents/harness-sdk
- llama.cpp router mode and split modes. https://github.com/ggml-org/llama.cpp
- Agent loops read for Stage 2 mechanics: opencode https://github.com/sst/opencode (session runner,
  compaction, max-steps); DeepSeek Harness https://github.com/deepseek-ai/deepseek-harness (agent-loop,
  guard, compaction, spill, goal); ZCode https://github.com/zai-org/ZCode (turn machine, model-anomaly,
  microcompact, goals).

## Progress log

| Date | Stage | Commits | Notes |
|---|---|---|---|
| 2026-12-01 | plan | c3068a5 | Audit of build/v0.3 at c0fb08e; scope answers recorded. |
| 2026-12-01 | plan | 6eb209e | Logs panel, model panels, council added; GUI stays behind the AgentLoop contract. |
| 2026-12-01 | plan | 7886ee7 | Deep research + source review of 8 harness candidates. Rulings: D1′ own loop default with Strands as challenger (bake-off in Stage 2); E1 Ollama, llama.cpp or both. Hard requirements R1 (2 local + 2 cloud at once) and R2 (scales with GPUs; target 6 GPUs / 8 models). New stages: knowledge store (7) and engines + GPU placement (9); council reworked as an evidence-gated research jury. |
| 2026-12-01 | plan | ce904c4 | Loop mechanics from opencode, DeepSeek Harness and ZCode (read in source) added to Stage 2; D3 changed to run-until-done with a completion check and a high hard cap. |
| 2026-12-01 | plan | a3daecc | D3 becomes per-panel budget sliders (max tool calls 1–100/Unlimited, max time), wrap-up reminders at 50/80 %, Keep going; bench measures each model's recommended budget. |
| 2026-12-01 | plan | 5400475 | Owner: bench first. Stage 0 is now the real-model bench (measures for itself), Stage 1 the logs panel. |
| 2026-12-01 | plan | ecf9971 | Owner: "benchmark" means stress test / performance meter. Stage 0 rewritten as a live performance meter + stress test (fixed workloads, concurrency ramp, R1 check, soak, safety limits); answer accuracy moves to a separate check set that starts in Stage 2. |
| 2026-12-01 | plan | (this commit) | Owner: the manuals are the truth; the council's main job is questions they don't answer (e.g. an aftermarket turbo), using web, maths, physics, engineering and data analysis. Added R6; R4 widened (re-run calculations, labelled assumptions, manual outranks all); D5 web on by default; D7 calculation and data tools; D8 source tiers; C8 council Off/Auto/Always; B1 split into manual and off-manual sets (blind side-by-side); Stage 6 adds web research, engineering formulas and sandboxed analysis; Stage 8 engineering method; Stage 11 verifies calculations and web quotes. Owner: it must still guide the job: D9 diagrams (spec → Mermaid), off-manual step cards with a source per step, job help (parts, tools, torque table, checks) and a job-sheet export in Stage 4. Owner (turbo screenshot): the manual is the skeleton and research fills the gaps: D10 (manual + differences: skeleton, fitment first, researched differences, tagged diff, merged torque table, engineering check, comparison table; screenshots as a starting point), `follow_refs` manual tool, step ids in the store. |
| 2026-12-01 | plan | ee83918 | Owner approved the knowledge-store design (P1 manuals, P2 diagnostic pack as a live link, P3 video with exact clip start and 3 s lead-in, P4 Revline export) and the build order 0 → 1 → 7 (P1–P2) → 2–6 → 7b (P3–P4) → 8–13. K1 and K2 ruled. Branch `build/v0.4` created off d3f1223. |
| 2026-12-01 | 0 | 5bc0289 | Stage 0 built: PERF section (`StressTest`, `PerfMeter`, raw engine + direct OpenAI/Anthropic/Gemini streaming calls, app-answer path), Settings → Performance (live meter, stress test, past runs, live charts), `--stress` CLI (+ `--install` for CI), report HTML + JSON; CI step handed to the owner. 30 new tests; suite green. Waiting for the owner's baseline run. |
| 2026-12-03 | 1 | (this commit) | Stage 1 built: LOGGING section (`Telemetry`, redaction, Python logging and crash hooks, readers, exports in md/pdf/docx/xlsx/csv/html/txt/jsonl), App events from startup, settings, engine, models, placement, indexing, chats, stress tests, server requests and UI clicks; Models records from every LiteLLM request, tool calls and results, part-finding, the council's claims, ballots and verdicts, and the stress test. Settings → Logs (levels, save location with move, retention, viewer with live tail, export). `python-docx`, `openpyxl` added (D6). 41 new tests; suite green. |
| 2026-12-04 | 1 | 96a3788 | Stage 1 applied from the owner's zip and pushed (the PC wasn't connected; the session had push access). |
| 2026-12-04 | 7 | 3acfc4c..ef0a0ff | Knowledge store P1 and P2 built. P1: schema v1 (`open_store`, WAL, FTS5, sqlite-vec, content-addressed media), Library on the store (sections, labels, fitments, one transaction per manual), search = exact codes + FTS5 bm25 + vectors with RRF and kind/tier/vehicle filters, import extras (renders, 300-dpi figure crops, legends, page meta, specs verbatim with `checked`, tables, procedures and steps with cross-references, codes), page services with no PDF opened, `index.db` migration without re-OCR, tools `open`/`get_spec`/`get_table`, Library folder Move/Back up with network and OneDrive guard, sqlite-vec bundled + selftest step, `--store-bench`. P2: Revline pack import (typed tables, `pack_rows`, keyword index, fault-code chunks with engine/model fitments), exact `export_pack`, live link (folder / address / GitHub release, token in Credential Manager) checked at start-up, `lookup_dtc`/`lookup_diag`, Library → Diagnostic data. Suite 489 passed; real pack imports with counts equal to index.json. |
| 2026-12-04 | 2 | 8aa39e0, 63bc969, (this commit) | Stage 2 part 1: own loop is the app's only agent path. BACKENDS (Ollama native /api/chat, OpenAI, Anthropic with signed-thinking replay, Gemini with thought signatures; 429/5xx retry; Models log per request), LOOP (`AgentTool` registry with v0.3 aliases, `OwnLoop` with D3 budgets, completion check, repeat nudge, pruning, spill + `read_more`, text tool-call fallback, parallel tools with per-tool timeouts, Stop), Core switched to the loop (format pass for step cards, review/consensus paths), smolagents and LiteLLM removed (requirements, spec, notices). Suite 508 passed, selftest OK. Next: Strands challenger adapter and bake-off scorecard. |
| 2026-12-04 | 2 | 42db2fb | Strands challenger adapter (`StrandsLoop`): same tools (v0.3 aliases via a hook), budgets with 50/80 % reminders on tool results then tools off and a write-up, repeat nudge, completion check, pruning, spill + `read_more`, per-tool timeouts, Stop through `cancel_signal`, usage/TTFT, Models log from Strands hooks. Ollama via `ThinkingOllama` (adds `think`; `num_ctx`/`keep_alive` in options), cloud via Strands' OpenAI/Anthropic/Gemini providers, `AppModel` bridge for the app's backends. `AGENT_LOOPS` registry, `Settings.harness`, Settings → Agent loop. Bundled in the exe (requirements, spec, notices); selftest adds strands-roundtrip. 14 new tests; suite 522 passed. |
| 2026-12-04 | 3 | 76076bb, f3b4627 | Live answers: Core forwards the loop's text, thinking, tool start/end (label, short result, time) and a budget meter; Stop through `/api/stop` and Esc (backends abandon a silent request and cut a live stream; 0.5 s tool grace), stopped answers kept and marked; Keep going (`keep_going`) with a fresh budget; answer footer (model, where, total, first token, tokens/s, tool calls, load). UI: live bubble repainted alone once a frame, Markdown with citation links, Thinking panel, tool timeline, meter, Stop, footer, Keep going. 16 new tests; Windows CI caught Stop waiting on a blocked read mid-stream, fixed with `_StopLines`. Suite 537 passed. Bake-off scorecard deferred until the owner's PC is connected (check set from his manuals). |
| 2026-12-04 | 3 | (this commit) | Owner review of Stage 3 (annotated screenshots): compact live bubble (Thinking strip with a live ticker, Activity credits roll of 3, metric chips, working dots), live context bar, monitor pill with donuts and its panel, Chat menu (new, private, search, recent, pin, rename, delete, export in 5 formats, side panel, new window), Copy and Branch on answers, side panels, Diagrams as a round button, taller message box, thicker context bar, Settings → Chat and → Monitor. New: `Chats` with list/search/pin/rename/delete/branch/move/prune, `export_chat`, private-chat log redaction, `/api/chats`, `/api/chat/{rename,pin,delete,branch,export,window}`, `/api/chats/location`, `/api/notify`. 10 new tests; suite 547 passed. |
| 2026-12-04 | 3 | (this commit) | Monitor donuts second pass: example style with labels, default CPU/RAM/GPU load/VRAM per card, all percentages, green→red gradient, exponential glow above 25 %, in-place updates; state icon (red idle, orange loaded, green working with eased speed and glow) replaces the status dot. |
| 2026-12-04 | 3 | (this commit) | Monitor glow third pass: reach capped after 40 % of the strength, then a solid same-colour band thickens the ring (≤ 2.5 px out, 1 px in). |
| 2026-12-04 | 3 | (this commit) | Owner: leave the donut glow out for now. Glow and solid-band code removed (V4.12/V4.13 had it); colour gradient, labels, percentages and smooth updates stay. |
| 2026-12-04 | 3 | (this commit) | Donut colour: green holds longer, red comes later (hue = 120 × (1 − (p/100)^1.9)). |
| 2026-12-04 | 4 | (this commit) | Stage 4 built: Markdown answers by default (D2), format pass to step cards (Auto/Always/Ask), step tiers (D8), job help (before/after, tools, parts, torque table, time, difficulty), code-built flow diagram linked to the cards plus optional layout/wiring spec (D9, Mermaid 11.17.2 vendored), Show as text / Make step cards, job sheet export (PDF with tables and diagram pages, Word, Markdown), background history summary past 70 %. Regex router removal moved to Stage 10. 557 tests pass. |
| 2026-12-04 | 5 | (this commit) | Stage 5 built: view_page, view_figure, zoom, mark_part for vision models; image ids and 0–1000 coordinates; model marks drive the step ring and are drawn on the user's photo; image budget (default 4, Settings → Chat) in both loops; phone photos by QR (LAN-only link, 15 min, token); photo prompt compares with figures. 569 tests pass. |
| 2026-12-05 | cat-1 | V4.20 | Catalogue v2 part 1, from the owner's radiator report (step card showed the rear-lid lock: the old picker matched legend item "Lock" to "lock carrier"; reproduced by `test_radiator_answer_never_shows_the_trunk` on the old code). Store schema 2 (columns added in place; `systems`, `parts`, `part_mentions`, `catalogue_flags`); rules pass `_catalogue_source` (Rep. gr. → system from `SYSTEM_SEED`, zone/side from section and page titles, header/footer noise and clean text, legends and steps tied to their own figure by position, parts by normalised name with their area) at import and by `recatalogue()` from the store at start-up; page SVGs (glyph outlines) and figure traces (vtracer, 2× enlarged so 1-px lines survive) with a viewer badge to switch trace/original past 3×; `pick_figure` (step → page → procedure → cross-reference → section → nearby → area; never another zone); search ranks the question's area first and filters by `systems`/`zones`; `catalogue` tool. vtracer added (3.2 MB). Note: `DESIGN-library-import-and-data-files.md` also plans schema 2; whichever lands second takes 3. |
| 2026-12-05 | cat-1 | V4.20 | Final review (self-review): a step with no page of its own took the answer's first source page as its area (`own=0` now marks that page as a file hint only); lone common part words (bolt, lock…) no longer give a text an area. Rebased on build/v0.4-stage2-agentloop b943f6c. 629 tests pass; `--selftest` OK. |
| 2026-12-05 | 10b | (this commit) | Owner, after vLLM Semantic Router v0.5: a decision model before everything (D11: CPU and RAM by default, GPU optional; auto-loads the model it picks). Stage 10b added. Built now (T10b.0, "just build"): car-system and area tags on every manual page (rules at import and once on older stores, `page_tags`), search keeps to the question's system with relaxation and a "left out" count, `system` argument on the search tool, follow-ups inherit the system, tool timeline shows it. Owner check: ask a radiator how-to on his manuals; the trunk-lid page must not appear, and the tool line should read "N hits · cooling". |
| 2026-12-06 | 12 | (this commit) | Owner: add speculative decoding as a bake-off. Stage 9 step 1: optional draft model on `LlamaCppEngine`; Stage 12 step 6: draft off/on bake-off on the compute GPUs (same card, other card, CPU; draft lengths; acceptance rate; answers unchanged; under R1 load). NVIDIA Model Optimizer reviewed and not taken (TensorRT-only output, FP8/FP4 need newer GPUs). |
| 2026-12-06 | 9 | (this commit) | Owner: move Stage 9 (llama.cpp, engine pool, placement, admission control) ahead, right after T6.2; speculative decoding bake-off tracked as T9.7. |
| 2026-12-06 | 2 | (this commit) | Owner: Stage 2 bake-off (T2.1–T2.3) is the next project, ahead of T6.2 and Stage 9. |
| 2026-12-06 | 12 | (this commit) | Owner: drafts run on GPU only, sharing a card with a main model; bake-off reports VRAM left over per card. |
| 2026-12-06 | 10b | (this commit) | Owner chose catalogue v2 as the base (T10b.0a): merged `V4.20-Catalogue-rules-0bc36`; T10b.0's `page_tags` tagging and system filter taken out; its search extras rebuilt on the catalogue's zones and systems (area from the search words or the question, follow-ups inherit it, engine bay + front as neighbours, `zone`/`system` arguments, relax when nothing matches, "left out" line, area in the tool timeline). Owner check: on his manuals, ask a radiator how-to and a follow-up ("what torque for that one?"); no rear-lid page or figure, timeline reads "N hits · engine bay, front". |
| 2026-12-06 | 10b | (this commit) | Owner, option 1: keyword tags as a second layer under catalogue v2 (T10b.0b): page-text keywords fill a blank system (no repair group printed) or zone, marked `filled_by`; up to two extra systems per page that search matches ("also Body"); rules, titles and owner edits always win; catalogue version 2 re-runs on start-up. Owner check: Library → after start-up re-catalogue, pages without a "Rep. Gr." header carry a system and zone; a radiator search still never shows a rear-lid page. |
| 2026-12-06 | — | (this commit) | Owner: merge every completed branch and package with an auto start. Merged the code review notes; recorded `V4.21-Spec-decode-bakeoff`, `build/v0.4-store`, `docs/production-guide` and `main` as merged (their changes were already here); `Deepseek_4_version` stays separate (owner). Added `Start SmolAgent.bat` (Python 3.12 via winget if missing, `.venv`, packages only when requirements change, prewarm, desktop shortcut) and `Start SmolAgent with Windows.bat` (log-in start on/off). Windows CI still blocked by the Actions budget. |
| 2026-12-06 | 2 | (this commit) | T2.2 bake-off runner built: Settings → Performance → Agent loop bake-off and `--bakeoff`; on-the-wire checks through a recording proxy (think on/off, num_ctx), tool images, step cards %, first token, Stop latency, check set (waits for T2.1), R1 (2 local + 2 cloud), extra install MB, import s, adapter lines; scorecard `perf/<run>/bakeoff.html` + `.json`. `perf_app_answer` now calls the shared `structured_answer()`. 13 new tests. Owner check (OC-2): Settings → Performance, tick your models (and a vision model), Run bake-off, open the scorecard. |
| 2026-12-06 | 2 | 6a40511 | Owner: merge Claude's T2.2 (PR #6, `V4.28-Bakeoff-runner-4fbab`) into `build/v0.4-stage2-agentloop`; the parallel take-over of T2.2 is closed. Next open Stage 2 task: T2.1 (needs the owner's PC for the manuals). |
| 2026-12-06 | 6 | 6243808 | T6.2 built (`V4.29-Datalogs-62438`): CSV datalogs attach to a chat (CSV chip; Windows Excel/plain-text types accepted by name), `log_stats` and `log_chart` with row conditions, charts drawn as inline SVG with hover values under the answer, calls re-runnable, logs keep data1/data2 for the whole chat and after reopening, "Datalog" badge. The sandboxed `analyze` from the same draft waits for T6.3. Owner check: attach a real VCDS or OBDeleven log and ask about boost or timing. 671 tests green. |
| 2026-12-06 | release | ac329e5 | Owner: "merge everything finished". main merged into build (history joined, build tracker kept), then build → main as PR #7 through V4.29 (671 tests + selftest green on Linux; Windows CI blocked by the Actions budget). Left out: wip/*, Deepseek_4_version, build/v0.2, V4.27-Production-guide-ce048 (superseded). No v0.4.0 tag. |
| 2026-12-12 | TD.1 | (this commit) | Owner request: Docling becomes the PDF parser, Granite-Docling-v2-2B (preset `granite_docling_v2_2b`, verified on docling 2.158.0) the default VLM, downloaded at first launch even on CPU. Auto = 2B on CUDA, Docling Standard (TableFormer accurate, OCR for scans) on CPU; legacy parser kept. Chunks gain `meta_json` (type, page, bbox, heading path, caption); kinds `table` and `figure`. Parse cache by hash + mode + model. Installer build stays legacy (no PyTorch). Owner checks: first launch from the .bat on the GPU PC, Re-index all, a torque-table question. |
| 2026-12-22 | fix | (this commit) | Owner request: Review no longer reports an all-clear when the checking model gave no usable reply or had no page (`agreement.status` full / partial / none, shown in the header, tag and notes), and the review and debate prompts carry whole cited pages within a context-based limit instead of the first 3,000 characters. A correction also updates a look-up headline (own commit). Owner to check: one Review answer with the real checker model. |
| 2026-12-22 | 7 | (this commit) | Owner request (outside the stage order): torque lookup fixed. `get_spec` gave 8 Nm for the wheel bolts (manual: 120 Nm) and a torque wrench's range for the spark plugs. Ranking uses words printed together and rare words, text values carry the lines above them, other values carry their heading (it names the brake version), tool ranges and engine sizes are left out, and the best manual pages always come with the values. Owner check: ask for the wheel bolt torque on his own library. |

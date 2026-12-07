# SmolAgent — Design

**Date:** 2026-11-27 (rev. 2026-11-28: built-in engine + model manager) · **Status:** approved by the owner · **Repo:** `walladanger/smolagent`

---

## 1. Intent

A quick, simple, effective way to search ~50 car-repair PDFs by asking questions in a normal chat thread. An agent (Hugging Face **smolagents**) searches the PDFs as many times as it needs, reads the relevant pages, and answers on screen with either **diagnostic clues** or a **basic how-to guide**, showing the manual pages (including diagrams) it used.

It runs its own **headless LLM engine**, a renamed copy of Ollama on its own port with its own models folder. That lets it run alongside the owner's normal Ollama, and models are searched, pulled and selected from inside the app.

Completely standalone: no code, files, data, or research from any other project.

## 2. Goals

1. Ask in plain English ("P0171 and rough idle", "how do I replace the front pads") and get an answer in a chat thread.
2. The agent searches iteratively: rephrases, tries part names and codes, opens full pages before writing steps.
3. Two answer shapes:
   - **Diagnosis**: likely causes, most likely first, plus the checks to do for each.
   - **How-to**: numbered steps, with tools and parts if the manual lists them.
4. Every point names its source as `(File.pdf, p.N)`, and the cited pages are shown as clickable images under the answer, so diagrams are visible.
5. Text inside diagrams (callout labels, part numbers, connector IDs) is searchable via OCR.
6. One Windows installer `.exe`, built by GitHub Actions. You pick the PDF folder during setup, and the first launch indexes it with a progress bar.
7. **Built-in engine:**
   - The first launch downloads Ollama's official Windows build.
   - It runs headless as `smolagent-engine.exe` on its own port (default 11435) with its own models folder.
   - It runs side by side with a normal Ollama on 11434, and is stopped when SmolAgent closes.
8. **Model manager in Settings:**
   - Search the Ollama library (tool-capable models only).
   - Pull with a progress bar, or pull any model by name (including `hf.co/user/repo:quant`).
   - See installed models with sizes, switch between them, delete them.
   - Get a warning if a model can't do tool calls.
   - Update the engine.
9. Model providers: **Built-in engine** (default), **External Ollama** (any URL), or **Cloud** (API key).

## 3. Non-goals

- No per-vehicle or VIN profiles, safety or torque verification, or spec checking.
- No accounts, sync, multi-user, or chat history kept across restarts.
- No auto-update of SmolAgent itself, PDF editing, web search, or vision-model captions of diagrams.
- No engine bundled inside the installer (it's downloaded on first launch).
- No Hugging Face model *search* in v0.1. Pulling `hf.co/…` by name works; search is on the roadmap.

## 4. Anti-goals (failure even if it technically works)

- It grows into a platform with features nobody asked for.
- Installing it needs a manual Python or dependency setup, or a separate Ollama install.
- A multi-GB **installer file**. The engine (~1.5 GB download) and models download separately. Total disk use is expected to be several GB.
- Answers that need fiddling with settings to get anything useful.
- The built-in engine interferes with the owner's normal Ollama (port, models, or process).

## 5. Constraints

- Target: Windows 11 x64. Per-user install, no admin needed.
- Python **3.12** (`rapidocr-onnxruntime` requires < 3.13).
- ONNX Runtime only for embeddings and OCR. No PyTorch.
- Manuals are **English**, confirmed by the owner, so the English-only embedding model is fine.
- The repo `walladanger/smolagent` is **public**. Release downloads need the owner signed in to GitHub.
- The repo is created **from the dev PC** (the cloud workspace's GitHub login is broken).
- **Engine source:** Ollama's official GitHub release assets `ollama-windows-amd64.zip` (1.48 GB in v0.40.9), plus `ollama-windows-amd64-rocm.zip` (245 MB) only if an AMD GPU is detected. Both are verified against the release's `sha256sum.txt`. Ollama is MIT-licensed, so renaming the exe and redistributing it is allowed. Attribution goes in `THIRD_PARTY_NOTICES.txt`.
- GitHub release files must be < 2 GiB. The installer stays far below that because the engine isn't bundled.

## 6. Approaches considered

| Decision | Options | Picked | Why |
|---|---|---|---|
| Relation to other projects | reuse an existing pipeline / clean standalone | **Clean standalone** | the owner: keep this completely separate and simple |
| Where the LLM runs | local only / cloud only / both via settings | **Both, default local** | Free and offline day to day, with a stronger cloud model available for hard diagnoses. One `LiteLLMModel` code path covers both. |
| Diagrams | OCR + show page image / OCR + vision captions / OCR only | **OCR + show page image** | Labels are searchable and you see the actual diagram. No hours-long captioning pass. |
| UI | A stock smolagents `GradioUI` / B custom Gradio Blocks / C hand-built HTML | **B now, C on the roadmap** | B gives tabs and thumbnails at a third of C's work. The owner wants HTML long-term. |
| Local LLM | use the separately installed Ollama / built-in headless engine | **Built-in engine, External Ollama still selectable** | the owner: self-contained, and able to run two at once |
| Engine shipping | A download on first launch / B bundle in installer / C NVIDIA-only trimmed bundle | **A** (the owner) | Small installer, engine updates without rebuilding. B is ~1.8 GB, close to GitHub's 2 GiB file cap. C is fragile across Ollama releases and breaks AMD. |
| Model search | Ollama library (tools filter) + pull-by-name / also a Hugging Face GGUF search tab | **Ollama library + pull-by-name** (builder's call) | Nearly everything listed works with the agent. Many HF GGUFs lack tool-calling templates, and HF pulls have had redirect errors. |

## 7. Design

### 7.1 Architecture

```
FIRST LAUNCH
  GitHub release (ollama/ollama) ─▶ download + sha256 check ─▶ %LOCALAPPDATA%\SmolAgent\engine\<ver>\smolagent-engine.exe

SETUP / ADD PDFs
  PDF folder ─▶ PyMuPDF (text layer per page)
              └▶ RapidOCR (pages with images or no text) ─▶ OCR text
              ─▶ chunks ─▶ SQLite index.db (text + embedding BLOBs) ─▶ BM25 + dense matrix in memory

CHAT
  You ─▶ Gradio chat ─▶ smolagents ToolCallingAgent ─▶ tools: search_manuals / read_page / list_manuals
                              │                                   │
                              └─▶ LiteLLMModel                     └─▶ index (hybrid BM25 + embeddings)
                                  ├ built-in:  ollama_chat/<model> @ 127.0.0.1:11435  (smolagent-engine.exe serve)
                                  ├ external:  ollama_chat/<model> @ <url>
                                  └ cloud:     <litellm id> + API key
  Final answer ─▶ UI parses (File, p.N) citations ─▶ PyMuPDF renders those pages ─▶ thumbnails under the answer
```

### 7.2 Ingestion

- **Text:** PyMuPDF extracts the text layer per page.
- **OCR:** if embedded images cover at least 10% of the page area, or the page has under ~50 chars of text, it's rendered at ~200 DPI and OCR'd with RapidOCR (rev. 2026-11-29: was "any embedded image"; header logos made first-run indexing take hours). OCR lines already present in the text layer are dropped. What's left is stored as the page's diagram text. Scanned PDFs are covered automatically.
- **Chunks:** ~1,000 chars with ~150 overlap, never crossing a page boundary. Each chunk stores `file, page, chunk_idx, kind (text|diagram)`.
- **Index store:**
  - SQLite holds `files(file, path, sha256, mtime, pages, indexed_at)`, `pages(...)` and `chunks(..., emb BLOB)`.
  - Embeddings come from fastembed `BAAI/bge-small-en-v1.5` (384-d) and are stored as float32 BLOBs. That keeps incremental deletes trivial.
  - BM25 (`rank_bm25`) and the dense matrix are rebuilt in memory from SQLite.
- **Incremental:** only new or changed files (by sha256) are re-indexed. Deleted files are purged. Each file is committed in one transaction with its `files` row written last, so an interrupted run resumes cleanly.
- **Feedback:** a progress bar per file and overall. An indexing log lists skipped files (corrupt or encrypted) and pages with no text and no OCR result.
- **Data location:** `%LOCALAPPDATA%\SmolAgent\` holds `config.json`, `index.db`, `page_cache\`, `logs\`, `engine\` and `models\`. PDFs stay where they are.

### 7.3 Retrieval

- **Hybrid search:** BM25 top 30 + embedding top 30, merged by reciprocal rank fusion (constant 60), deduplicated per page, top `k` (default 8) returned.
- **Query embedding** uses fastembed `query_embed`.
- **Hit format:** `[n] (File.pdf, p.N) [text|diagram] <~400-char snippet>`, the same form the agent is told to cite (rev. 2026-11-29). The citation parser also accepts `p N`, `page N`, `pp. N-M`, `—` separators and several pages per citation.

### 7.4 Agent

- **`ToolCallingAgent`** (JSON tool calls, no model-written code is executed). `max_steps` = 6.
- **Tools:**
  - `search_manuals(query, k=8)`
  - `read_page(file, page)` returns the full page text plus diagram text. It matches file names case-insensitively and returns a helpful message instead of raising on unknown files.
  - `list_manuals()`
- **System prompt rules:**
  - Decide whether the question is a diagnosis or a how-to.
  - Search with 2–3 phrasings, including part names and codes.
  - Read the page before writing steps.
  - Use the answer format from §2.
  - Cite every point as `(File.pdf, p.N)`.
  - If nothing relevant is found, say so and list what was searched.
  - Label anything that comes from general knowledge rather than the manuals.
- **Conversation:** one agent per chat with `run(..., reset=False)`. A **New chat** button resets it.

### 7.5 Model providers

`smolagents.LiteLLMModel` for all three:

| Provider | model_id | api_base | Notes |
|---|---|---|---|
| **Built-in engine** (default) | `ollama_chat/<engine_model>` | `http://127.0.0.1:<engine port>` | `num_ctx` 16384 |
| External Ollama | `ollama_chat/<ollama_model>` | `ollama_url` (default `http://localhost:11434`) | `num_ctx` 16384 |
| Cloud | LiteLLM id (`anthropic/…`, `openai/…`, `huggingface/…`) | n/a | API key in Windows Credential Manager via `keyring` |

- **Status check** (shown as a banner when not OK), with an exact one-line fix for each problem:
  - engine not installed (shows download progress)
  - engine not running
  - port problem
  - no model pulled
  - model lacks tool support
  - external Ollama unreachable
  - missing cloud key

### 7.6 Built-in engine

- **Install (first launch, automatic, in the background):**
  1. Downloads `ollama-windows-amd64.zip` for the pinned version (`ENGINE_PINNED`, the tested Ollama release recorded at build time, currently v0.40.9) from `https://github.com/ollama/ollama/releases/download/<ver>/`. If an AMD GPU is detected (`Win32_VideoController` name contains AMD/Radeon), it also downloads the ROCm zip.
  2. The download resumes after interruptions (HTTP Range to a `.part` file).
  3. It's checked against `sha256sum.txt`. On a mismatch the files are deleted and an error is shown.
  4. Extracted to `engine\<ver>\`, with `ollama.exe` renamed to **`smolagent-engine.exe`**.
  5. `engine\current.json` is written atomically, then older versions are removed.
- **Update engine** button in Settings: resolves the latest version from the `releases/latest` redirect (no GitHub API needed), installs it beside the current one, switches, then removes the old one.
- **Run:**
  - Command: `smolagent-engine.exe serve`, started hidden (`CREATE_NO_WINDOW`).
  - Environment:
    - `OLLAMA_HOST=127.0.0.1:<port>`
    - `OLLAMA_MODELS=<models dir>` (default `%LOCALAPPDATA%\SmolAgent\models`; a setting can point it at an existing Ollama models folder to reuse downloads)
    - `OLLAMA_CONTEXT_LENGTH=16384`
    - `OLLAMA_KEEP_ALIVE=10m`
  - Output goes to `logs\engine.log`.
  - The process is added to a Windows **Job Object** with kill-on-close, so the engine dies with SmolAgent even on a crash.
  - Ready when `GET /api/version` answers (up to 60 s). Otherwise the last 20 log lines are shown.
- **Port:** the default is **11435**. If it's taken by something else, the next free port from 11436 to 11460 is used for this session and the banner shows the actual URL. 11434 (normal Ollama) is never used.
- **Risk to verify in CI:** Ollama re-launches its own executable for model runners. The renamed exe must work for that. CI runs an engine smoke test (Task 7). If renaming breaks runners, the fallback keeps the name `ollama.exe` inside SmolAgent's own engine folder. Port, models and process path all stay separate.

### 7.7 Model manager (Settings tab)

- **Installed:** table of name, size and tools ✓/✗ (from `/api/tags` + `/api/show` capabilities), with **Use** (sets the active model) and **Delete** buttons.
- **Find models:**
  - A search box queries `https://ollama.com/search?q=<q>&c=tools` and parses the results: name, description, capability tags, sizes (e.g. qwen3: 0.6b … 235b).
  - Each result has a size dropdown and a **Pull** button.
  - If the page can't be parsed, it shows "Search isn't available right now. Type a model name below."
- **Pull by name:** a free-text box (`qwen3:8b`, `hf.co/user/repo:Q4_K_M`) with **Pull**.
- **Pull progress:** streamed from `/api/pull` (status, bytes done/total, progress bar). It can be cancelled.
- **After a pull:** `/api/show` capabilities are checked. If there's no `tools`, it warns "This model can't call tools, so SmolAgent can't search with it."
- **First run:** if no model is installed, the Chat banner offers **Pull recommended model** (`DEFAULT_ENGINE_MODEL`, a tool-capable model that fits 8–12 GB VRAM, chosen at build time, e.g. `qwen3:8b`). One click; models are never pulled without asking.
- **Note in Settings:** both engines share the GPU. Each loads into whatever VRAM is free at that moment, so large models in both can spill to the CPU and slow down.

### 7.8 UI

Gradio Blocks app, opened in its own window via `pywebview` (WebView2, included with Windows 11).

```
┌ SmolAgent ─────────────────────────────── [Chat] [Library] [Settings] ┐
│ ⓘ Engine ready · qwen3:8b · 127.0.0.1:11435                            │
│ You: P0171 lean bank 1, rough idle when warm                           │
│  ▸ searched 2 times · read 1 page                                      │
│ SmolAgent: Likely causes                                               │
│  1. Intake / PCV vacuum leak — smoke test the intake (Engine_Mgmt.pdf  │
│     p.212)                                                             │
│  2. Contaminated MAF — check readings at idle (Engine_Mgmt.pdf p.215)  │
│  [p.212 ▢] [p.215 ▢]   ← thumbnails, click to enlarge                  │
│ [ Ask about a fault or a job…                              ] [Send]   │
│                                                          [New chat]   │
└────────────────────────────────────────────────────────────────────────┘
```

- **Chat:** a status line (provider, model, URL), agent steps as one collapsed line above the answer, answer markdown, cited-page gallery (up to 6, diagram pages first). Citations are parsed from the answer, so this is deterministic and doesn't rely on the model returning images.
- **Library tab:** PDF folder, Index now, progress, stats (files, pages, chunks, OCR'd pages, last indexed), log.
- **Settings tab:**
  - Provider radio (Built-in engine / External Ollama / Cloud).
  - Engine section: version, status, port, models folder, Update engine.
  - Model manager (§7.7).
  - External Ollama URL and model.
  - Cloud model id and API key.
  - Theme picker with 3–4 built-in Gradio themes, applied on restart.
  - Test connection.
- **UI choice: option B, custom Gradio Blocks** (the owner's pick).
- **Core API kept separate from the UI:** the UI only calls a small core API:
  - `ask(question, session)`
  - `index_folder(path)`
  - `library_stats()`
  - `render_page(file, page)`
  - `get/set_settings()`
  - `engine_status()`
  - `install_engine()`
  - `models.installed() / search_library() / pull() / delete()`

  This lets the roadmap's HTML window (§9) replace Gradio without touching ingestion, search, the agent or the engine.

### 7.9 Code layout

Single Python file for the app, with packaging alongside:

```
smolagent/
  app.py                         # everything: config, ingest, index, agent, engine, models, core, UI, entry
  requirements.txt  requirements-dev.txt
  tests/  (conftest.py, fake_ollama.py, fixtures/, test_*.py)
  packaging/smolagent.spec  packaging/installer.iss  packaging/fetch_model.py  packaging/icon.ico
  THIRD_PARTY_NOTICES.txt
  .github/workflows/build-windows.yml
  docs/superpowers/specs/…  docs/superpowers/plans/…
  README.md
```

`python app.py` runs from source.
- `--selftest` indexes a generated sample PDF, runs searches, and exits 0 or 1.
- `--engine-selftest` installs the engine, starts it, pulls a tiny tool model, asks one question, stops it, and exits 0 or 1.

### 7.10 Packaging and release

- **PyInstaller, onedir, windowed.** The spec collects data for `gradio` and `gradio_client` (gradio as `.py`), `safehttpx`, `groovy`, `litellm`, and the RapidOCR models.
- **Embedding model:** downloaded during the CI build into the app folder, so indexing works offline.
- **Inno Setup installer `SmolAgent-Setup-<ver>.exe`:**
  - Installs to `%LOCALAPPDATA%\Programs\SmolAgent` (no admin).
  - Start-menu shortcut, plus an optional desktop shortcut.
  - **Wizard page: "Choose your PDF folder"** writes `config.json`.
  - Finish page has "Launch SmolAgent" ticked. The first launch auto-indexes and auto-downloads the engine, both with progress.
- **`.github/workflows/build-windows.yml`** (runs on `windows-latest`; triggered by a `v*` tag push or manually):
  1. Set up Python 3.12 and install requirements.
  2. Fetch the embedding model.
  3. Run `pytest`.
  4. Build with PyInstaller.
  5. Smoke-run the built exe with `--selftest`.
  6. Compile the installer with Inno Setup.
  7. Upload it as a workflow artifact, and attach it to a GitHub Release on tags.

  A second job, **engine-smoke**, runs on tags and on manual request: the built exe runs `--engine-selftest`.
- **Unsigned exe:** first run shows a SmartScreen prompt. The README covers "More info → Run anyway".

### 7.11 Repo creation and delivery

- **Create the repo:** public `walladanger/smolagent`, empty, via github.com/new in the Claude desktop app's built-in browser on the dev PC. The owner may need to sign in to GitHub there once.
- **Push:** attach the repo to the cloud session with push access, then push from there.
- **Local clone:** `<repo root>`, set up at acceptance.
- **First release:** tag `v0.1.0`. Actions builds the installer and attaches `SmolAgent-Setup-0.1.0.exe` to the Release.

### 7.12 Testing

- **Ingestion and search:** generated PDFs (text page + image-with-label page). Text is found, the OCR label is found, citations parse, pages render, corrupt PDFs are skipped, interrupted indexing resumes.
- **Agent wiring:** a scripted fake `Model` calls tools and then answers. No LLM in CI unit tests.
- **Engine and model manager:** a fake Ollama HTTP server (`tests/fake_ollama.py`: `/api/version`, `/api/tags`, `/api/show`, `/api/pull` streaming, `/api/delete`) plus a local file server serving a fake engine zip and `sha256sum.txt`. Tests cover:
  - install
  - checksum mismatch
  - resumed download
  - port fallback when 11435 is busy
  - start/stop
  - pull progress
  - the tools warning
  - search parsing against a saved copy of the real ollama.com search page
- **Engine smoke (CI, Windows):** a real engine download, a real tiny tool model, one real answer.
- **Acceptance on the dev PC:**
  - Normal Ollama runs on 11434 while SmolAgent's engine runs on 11435, and both answer.
  - Task Manager shows `smolagent-engine.exe`.
  - 5 real questions (2 diagnosis, 2 how-to, 1 diagram lookup), each with a sensible answer and correct page images.

## 8. Left to the builder

- Exact version pins, `ENGINE_PINNED`, `DEFAULT_ENGINE_MODEL`, and the tiny model used by `--engine-selftest`.
- `rapidocr-onnxruntime` vs the newer `rapidocr` package.
- RRF constants, chunk sizes, OCR trigger threshold, DPI, thumbnail count.
- How ollama.com search results are parsed (written against a saved copy of the real page).
- Whether Inno Setup is preinstalled on the runner or installed via choco.

## 9. Roadmap (after v0.1 is up and running)

1. **Hand-built HTML window (option C).** Replace the Gradio UI with a custom HTML/JS chat page in the pywebview window. It talks to the same core API (§7.8) through a small local HTTP or pywebview JS bridge, and adds a side pane that shows the cited page or diagram full-size next to the answer. Gradio is dropped from the bundle.
2. **Hugging Face GGUF search tab** in the model manager: Hub search with a `gguf` filter, showing quant files and sizes, and pulling via `hf.co/{repo}:{quant}` with the tools-capability check.

## 10. Builder's calls made in this doc (for the owner to check)

- `ToolCallingAgent` over `CodeAgent`.
- Custom Gradio Blocks UI in a pywebview window.
- Single `app.py`.
- SQLite with embedding BLOBs instead of a vector database.
- `bge-small-en-v1.5` via fastembed.
- PDF folder picked in the installer.
- Per-user install, unsigned exe.
- Up to 6 page thumbnails per answer.
- **Engine defaults:**
  - `smolagent-engine.exe` on 127.0.0.1:11435, falling back to 11436–11460.
  - Separate models folder by default.
  - Pinned tested Ollama version, with Update engine to move to the latest.
  - Automatic engine download on first launch, but models only pulled on a click.
  - Job Object so the engine dies with the app.
- Model search uses the Ollama library only; Hugging Face search is on the roadmap.

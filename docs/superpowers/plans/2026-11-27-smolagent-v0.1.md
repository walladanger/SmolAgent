# SmolAgent v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows desktop chat app that agentically searches ~50 car-repair PDFs (text + OCR'd diagrams) with smolagents, answers with diagnostic clues or how-to steps, shows the cited pages, runs its own headless Ollama engine side by side with a normal Ollama, has a model manager in Settings, and ships as one installer built by GitHub Actions.

**Architecture:** One `app.py`, organised as sections that call each other in this order:

1. CONFIG
2. INGEST (PyMuPDF + RapidOCR)
3. INDEX (SQLite + BM25 + fastembed, hybrid RRF)
4. AGENT (smolagents `ToolCallingAgent` + `LiteLLMModel`)
5. ENGINE (download/verify/rename/run Ollama as `smolagent-engine.exe`)
6. MODELS (Ollama API + ollama.com search)
7. CORE API
8. UI (Gradio Blocks in a pywebview window)
9. ENTRY

The UI only calls the Core API. Builds are PyInstaller onedir + Inno Setup on `windows-latest`.

**Tech Stack:** Python 3.12, smolagents[litellm] ≥1.26, gradio, pymupdf, rapidocr-onnxruntime 1.4.4, fastembed (`BAAI/bge-small-en-v1.5`), rank-bm25, numpy, requests, keyring, pywebview, pillow, pytest, PyInstaller, Inno Setup 6. Ollama ≥ v0.40.9 is downloaded at runtime.

**Spec:** `docs/superpowers/specs/2026-11-27-smolagent-design.md`

## Global Constraints

- Python **3.12** exactly. No PyTorch anywhere in requirements.
- Windows 11 x64 target. Per-user install to `%LOCALAPPDATA%\Programs\SmolAgent`, no admin.
- Data dir `%LOCALAPPDATA%\SmolAgent\` (override with env `SMOLAGENT_HOME`; non-Windows fallback `~/.smolagent`).
- Embedding model `BAAI/bge-small-en-v1.5` (384-d), bundled at build time.
- Chunks ~1,000 chars, 150 overlap, never cross a page. OCR when images cover ≥10% of the page or text <50 chars (rev. 2026-11-29), render 200 DPI.
- Retrieval: BM25 top 30 + dense top 30 → RRF (constant 60) → top `k` (default 8). Snippet ≤400 chars.
- Agent: `ToolCallingAgent`, `max_steps=6`, tools `search_manuals`, `read_page`, `list_manuals`. Citations `(File.pdf, p.N)`. Max **6** thumbnails, diagram pages first.
- **Engine:**
  - Binary renamed to `smolagent-engine.exe`, run as `serve`, hidden.
  - Host `127.0.0.1`, default port **11435**, fallback 11436–11460. Never 11434.
  - `OLLAMA_MODELS` default `data_dir()/models`, `OLLAMA_CONTEXT_LENGTH=16384`, `OLLAMA_KEEP_ALIVE=10m`.
  - Downloaded from `https://github.com/ollama/ollama/releases/download/<ver>/ollama-windows-amd64.zip`, plus `-rocm.zip` on AMD, and verified against `sha256sum.txt`.
- Models are never pulled without a click. Search URL is `https://ollama.com/search?q=<q>&c=tools`.
- Providers: `engine` (default), `ollama` (external, default `http://localhost:11434`), `cloud`. `num_ctx` **16384**. Cloud key in keyring service `SmolAgent`, user `cloud_api_key`.
- Repo `walladanger/smolagent`, **private**. Installer `SmolAgent-Setup-<ver>.exe` (must stay < 2 GiB; target a few hundred MB).
- Non-goals (spec §3): no VIN profiles, no safety/torque checks, no persisted chat, no app auto-update, no vision captions, no HF search in v0.1.

## Review Focus

1. **Engine download interrupted, or checksum mismatch** (1.5 GB on a flaky connection): it resumes, or fails cleanly with partial files removed and a Retry button. It never runs an unverified binary. Tests in Task 5.
2. **Port 11435 already in use** (another program, or a second SmolAgent): falls back to 11436+, shows the real URL, and never touches 11434. Test in Task 5.
3. **Corrupt or encrypted PDF in the folder:** skipped with a logged reason, and the rest is indexed. Test in Task 3.
4. **Filenames with spaces, parentheses or odd case:** citations still resolve to thumbnails. Test in Task 4.
5. **Selected model can't call tools**, or ollama.com search markup changes: a clear warning or fallback message, never a stack trace. Tests in Task 6.

---

### Task 1: Create the repo and push the spec

**Files:**
- Create: `README.md` (one paragraph + "Status: in development")
- Create: `.gitignore` (Python, `dist/`, `build/`, `packaging/models/`, `.venv/`)
- Already exists: the spec and this plan

**Interfaces:** Produces remote `walladanger/smolagent` `main`, which every later task pushes to.

- [ ] **Step 1:** On Warwick's PC, open `https://github.com/new` in the desktop app's built-in browser. Owner `walladanger`, name `smolagent`, **Private**, no README/.gitignore/license. Ask Warwick to sign in if needed, and confirm with him before clicking Create.
- [ ] **Step 2:** Run `add_repo(owner="walladanger", repo="smolagent", access="push")` and configure the remote in `/home/claude/smolagent` as instructed.
- [ ] **Step 3:** `git init -b main`, commit `docs: design spec and v0.1 plan`, push.
- [ ] **Step 4: Verify:** `git ls-remote origin main` returns a SHA.

---

### Task 2: Config + ingestion (text, OCR, chunks)

**Files:**
- Create: `app.py` (CONFIG, INGEST), `requirements.txt`, `requirements-dev.txt` (`pytest`)
- Create: `tests/conftest.py` (fixtures `tmp_home` sets `SMOLAGENT_HOME`; `text_pdf`, `diagram_pdf`, `corrupt_pdf`)
- Test: `tests/test_ingest.py`

**Interfaces:**
- Produces:
  - `data_dir() -> Path` (creates if missing)
  - `@dataclass Settings` with fields:
    - `pdf_folder: str = ""`
    - `provider: str = "engine"`
    - `engine_port: int = 11435`
    - `engine_models_dir: str = ""` (`""` means `data_dir()/models`)
    - `engine_model: str = DEFAULT_ENGINE_MODEL`
    - `ollama_url: str = "http://localhost:11434"`
    - `ollama_model: str = DEFAULT_ENGINE_MODEL`
    - `num_ctx: int = 16384`
    - `cloud_model: str = ""`
    - `theme: str = "Soft"`
    - `k: int = 8`
  - `load_settings() -> Settings`: missing keys get defaults; a missing or corrupt file gives defaults.
  - `save_settings(s: Settings) -> None`
  - `@dataclass Page(file: str, page: int, text: str, diagram_text: str, has_images: bool)`. `page` is 1-based.
  - `class IngestError(Exception)`
  - `ocr_png(png: bytes) -> list[str]`: lazy module-level RapidOCR.
  - `extract_pages(pdf_path: Path, rel_name: str, ocr=ocr_png) -> Iterator[Page]`. Raises `IngestError` on open failure or encryption.
  - `@dataclass Chunk(file: str, page: int, chunk_idx: int, kind: str, text: str)`. `kind` is `"text"` or `"diagram"`.
  - `chunk_page(p: Page, size: int = 1000, overlap: int = 150) -> list[Chunk]`
  - `make_sample_pdf(path: Path) -> None`:
    - Page 1 text: "To remove the brake caliper, loosen the two caliper guide bolts and lift the caliper off the rotor."
    - Page 2: only an embedded PNG (Pillow, `ImageFont.load_default(size=48)`) showing "RELAY 167" and "FUSE SB12".

- [ ] **Step 1: Write failing tests**

```python
def test_text_page_extracted(text_pdf):
    pages = list(extract_pages(text_pdf, "brakes.pdf"))
    assert pages[0].page == 1 and "caliper guide bolts" in pages[0].text

def test_ocr_reads_diagram_label(diagram_pdf):
    p = [pg for pg in extract_pages(diagram_pdf, "wiring.pdf") if pg.has_images][0]
    up = p.diagram_text.upper().replace(" ", "")
    assert "RELAY167" in up and "SB12" in up

def test_diagram_text_drops_lines_already_in_text_layer(tmp_path):
    # page whose text layer AND embedded image both contain "RELAY 167"
    # assert "RELAY 167" in page.text and "RELAY" not in page.diagram_text.upper()

def test_chunks_stay_on_page_with_overlap():
    cs = chunk_page(Page("a.pdf", 7, "x" * 2500, "", False))
    assert [c.page for c in cs] == [7, 7, 7] and all(len(c.text) <= 1000 for c in cs)
    assert cs[0].text[-150:] == cs[1].text[:150]

def test_diagram_text_becomes_diagram_chunk():
    assert chunk_page(Page("w.pdf", 2, "", "RELAY 167\nFUSE SB12", True))[0].kind == "diagram"

def test_corrupt_pdf_raises_ingest_error(corrupt_pdf):
    with pytest.raises(IngestError):
        list(extract_pages(corrupt_pdf, "bad.pdf"))

def test_settings_roundtrip_and_corrupt_file(tmp_home):
    s = load_settings(); s.engine_model = "x"; save_settings(s)
    assert load_settings().engine_model == "x"
    (data_dir() / "config.json").write_text("{not json")
    assert load_settings().engine_port == 11435 and load_settings().provider == "engine"
```

- [ ] **Step 2:** `pytest tests/test_ingest.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement CONFIG and INGEST.
  - OCR trigger: `page.get_images()` non-empty or `len(text.strip()) < 50`. Render with `page.get_pixmap(dpi=200)`.
  - Dedup drops an OCR line whose normalised form (upper, no spaces) is a substring of the normalised text layer.
  - Chunks break on the last `\n` or `. ` before the limit.
  - `DEFAULT_ENGINE_MODEL`: pick a current tool-capable 7–14B Ollama library model that fits 8–12 GB VRAM (e.g. `qwen3:8b`) and record the reason in a comment.
- [ ] **Step 4:** `pytest tests/test_ingest.py -v`. Expected: 7 passed.
- [ ] **Step 5:** Commit `feat: config and PDF ingestion with OCR`, push.

---

### Task 3: Index + hybrid search

**Files:**
- Modify: `app.py` (INDEX)
- Test: `tests/test_index.py`

**Interfaces:**
- Consumes: Task 2 names.
- Produces:
  - `model_dir() -> Path | None`: env `SMOLAGENT_MODEL_DIR`, else `<exe dir>/models` when `sys.frozen`, else `None`.
  - `class Embedder`: `embed_docs(texts: list[str]) -> np.ndarray` (n×384 float32, L2-normalised) and `embed_query(text: str) -> np.ndarray` (384,). Uses fastembed `query_embed` for queries.
  - `@dataclass Hit(rank: int, file: str, page: int, kind: str, snippet: str, score: float)`
  - `@dataclass IndexReport(added: list[str], updated: list[str], removed: list[str], skipped: list[tuple[str, str]], no_text_pages: list[tuple[str, int]])`
  - `class Library(home: Path, embedder: Embedder)`:
    - `index_folder(folder: Path, progress: Callable[[str, int, int], None] | None = None) -> IndexReport`
    - `search(query: str, k: int = 8) -> list[Hit]`
    - `page_text(file: str, page: int) -> tuple[str, str]`. Raises `KeyError`.
    - `page_counts() -> dict[str, int]`
    - `diagram_pages(file: str) -> set[int]`
    - `pdf_path(file: str) -> Path`
    - `stats() -> dict`, with keys `files, pages, chunks, ocr_pages, last_indexed`
- `file` = path relative to the indexed folder, POSIX separators.
- Storage `home/index.db` (WAL):
  - `files(file PK, path, sha256, mtime, pages, indexed_at)`
  - `pages(file, page, text, diagram_text, has_images)`
  - `chunks(id PK, file, page, chunk_idx, kind, text, emb BLOB)`
- Per-file transaction: delete the old rows, insert the new ones, write the `files` row last, commit.

- [ ] **Step 1: Write failing tests** (module-scoped `embedder` fixture; `lib_with_sample` indexes `make_sample_pdf` as `sample.pdf`)

```python
def test_keyword_search_finds_page(lib_with_sample):
    h = lib_with_sample.search("caliper guide bolts")[0]
    assert (h.file, h.page) == ("sample.pdf", 1)

def test_paraphrase_search_finds_page(lib_with_sample):
    assert lib_with_sample.search("how do I take off the brake caliper")[0].page == 1

def test_diagram_label_search(lib_with_sample):
    h = lib_with_sample.search("relay 167")[0]
    assert (h.page, h.kind) == (2, "diagram") and lib_with_sample.diagram_pages("sample.pdf") == {2}

def test_incremental_reindex(tmp_path, embedder):
    # unchanged -> added == updated == []; overwrite -> updated == ["sample.pdf"];
    # delete -> removed == ["sample.pdf"] and search("caliper") == []

def test_corrupt_pdf_skipped_others_indexed(tmp_path, embedder, corrupt_pdf):
    r = lib.index_folder(folder)  # folder has bad.pdf + sample.pdf
    assert r.skipped[0][0] == "bad.pdf" and "sample.pdf" in r.added

def test_interrupted_index_resumes(tmp_path, embedder):
    # progress callback raises KeyboardInterrupt after file 1 completes;
    # fresh Library on same home: index_folder().added == [file 2 only]; stats()["files"] == 2

def test_hit_snippet_length(lib_with_sample):
    assert all(len(h.snippet) <= 400 for h in lib_with_sample.search("brake"))
```

- [ ] **Step 2:** `pytest tests/test_index.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. BM25 is `rank_bm25.BM25Okapi` over `re.findall(r"[a-z0-9]+", text.lower())`. Dense search is the matrix @ query. RRF is `Σ 1/(60 + rank)`, deduplicated to the best chunk per (file, page).
- [ ] **Step 4:** `pytest tests/test_index.py -v`. Expected: 7 passed.
- [ ] **Step 5:** Commit `feat: SQLite index with hybrid BM25+embedding search`, push.

---

### Task 4: Agent, tools, citations, model factory

**Files:**
- Modify: `app.py` (AGENT)
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `Library`, `Hit`, `Settings`.
- Produces:
  - `SearchManualsTool(library)`: `name="search_manuals"`, inputs `query: string`, `k: integer (nullable)`. Output lines `[n] File.pdf — p.N (text|diagram) — snippet`, or `No matches for "<q>".`
  - `ReadPageTool(library)`: `name="read_page"`, inputs `file: string`, `page: integer`. Output `File.pdf — p.N\n<text>\n[Diagram text]\n<diagram_text>`. File names are matched case-insensitively on basename. Unknown files get `No page N in "<file>". Known manuals: …` (no exception).
  - `ListManualsTool(library)`: `name="list_manuals"`. Output `File.pdf (N pages)` lines.
  - `SYSTEM_PROMPT: str` (copy below)
  - `build_model(s: Settings, engine_url: str | None = None) -> Model`, by provider:
    - `engine`: `LiteLLMModel(model_id=f"ollama_chat/{s.engine_model}", api_base=engine_url, num_ctx=s.num_ctx)`
    - `ollama`: the same with `s.ollama_model` and `s.ollama_url`
    - `cloud`: `LiteLLMModel(model_id=s.cloud_model, api_key=keyring.get_password("SmolAgent", "cloud_api_key"))`
  - `build_agent(library: Library, model: Model) -> ToolCallingAgent`: `max_steps=6`, `instructions=SYSTEM_PROMPT` (if `instructions` doesn't exist in the pinned version, append to the system prompt template).
  - `find_citations(answer: str, page_counts: dict[str, int]) -> list[tuple[str, int]]`: per known file, `re.escape(basename) + r"\s*,\s*(?:p\.?|page)\s*(\d+)"` (IGNORECASE). Drops pages outside 1..count. Deduplicated in order.

`SYSTEM_PROMPT` (fixed copy):

```
You are a repair-manual assistant. Answer only from the user's PDF manuals using your tools.
1. Decide if the question is a DIAGNOSIS (symptom/fault code) or a HOW-TO (a job to do).
2. Search with 2-3 different phrasings: include part names, component codes, fault codes and synonyms.
3. Before writing steps, open the most relevant pages with read_page.
4. DIAGNOSIS answer: "Likely causes", most likely first, each with the checks to do.
   HOW-TO answer: numbered steps, then tools/parts if the manual lists them.
5. Cite every point as (File.pdf, p.N) using the exact file names from the tools.
6. If the manuals don't cover it, say so and list what you searched for.
7. If you add anything from general knowledge, label it "(general knowledge)".
```

- [ ] **Step 1: Write failing tests**

```python
def test_find_citations_handles_parens_case_and_bounds():
    pc = {"Bentley (2014) Brakes.pdf": 300, "sample.pdf": 2}
    a = "Do X (Bentley (2014) Brakes.pdf, p.12). Then (SAMPLE.PDF, page 2) and (sample.pdf, p.9) (sample.pdf, p.2)"
    assert find_citations(a, pc) == [("Bentley (2014) Brakes.pdf", 12), ("sample.pdf", 2)]

def test_read_page_unknown_file_is_message_not_error(lib_with_sample):
    out = ReadPageTool(lib_with_sample).forward(file="nope.pdf", page=1)
    assert out.startswith('No page 1 in "nope.pdf"') and "sample.pdf" in out

def test_read_page_basename_case_insensitive(lib_with_sample):
    assert "caliper" in ReadPageTool(lib_with_sample).forward(file="SAMPLE.pdf", page=1)

def test_agent_flow_with_scripted_model(lib_with_sample):
    # ScriptedModel (tests/conftest.py): step 1 tool call search_manuals(query="remove caliper");
    # step 2 final_answer("Loosen guide bolts (sample.pdf, p.1)")
    ans = build_agent(lib_with_sample, ScriptedModel()).run("how to remove caliper")
    assert find_citations(str(ans), lib_with_sample.page_counts()) == [("sample.pdf", 1)]

def test_build_model_engine_uses_engine_url():
    m = build_model(Settings(provider="engine", engine_model="qwen3:8b"), engine_url="http://127.0.0.1:11435")
    assert m.model_id == "ollama_chat/qwen3:8b" and "11435" in str(m.api_base)
```

- [ ] **Step 2:** `pytest tests/test_agent.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement AGENT. `ScriptedModel` lives in `tests/conftest.py` and returns `ChatMessage(role="assistant", tool_calls=[ChatMessageToolCall(...)])` per scripted step.
- [ ] **Step 4:** `pytest tests/test_agent.py -v`. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat: smolagents tool-calling agent with citations`, push.

---

### Task 5: Built-in engine (download, verify, rename, run)

**Files:**
- Modify: `app.py` (ENGINE)
- Create: `tests/fake_ollama.py`: a stdlib `http.server` script, `python fake_ollama.py <port>`, implementing:
  - `/api/version` → `{"version":"0.0.0-fake"}`
  - `/api/tags`
  - `/api/show` (capabilities from an in-memory dict)
  - `/api/pull` (NDJSON stream of 3 progress lines then `{"status":"success"}`; name `"notools:1b"` registers without `tools`)
  - `DELETE /api/delete`
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: `data_dir`, `Settings`.
- Produces:
  - `ENGINE_PINNED: str` (tested Ollama tag, currently `"v0.40.9"`)
  - `ENGINE_EXE = "smolagent-engine.exe"`
  - `class EngineError(Exception)`
  - `has_amd_gpu() -> bool`: Windows only. `powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name"` contains AMD or Radeon. False elsewhere or on error.
  - `class Engine(home: Path, settings: Settings, base_url: str = "https://github.com/ollama/ollama/releases/download")`:
    - `installed_version() -> str | None`: reads `home/engine/current.json` (`{"version","exe"}`).
    - `latest_version() -> str`: HEAD `https://github.com/ollama/ollama/releases/latest` with redirects; the tag is the last path segment of the final URL.
    - `install(version: str = ENGINE_PINNED, progress: Callable[[str, int, int], None] | None = None) -> str`:
      1. Download assets to `engine/_dl/<asset>.part` with HTTP Range resume, then rename to the final name.
      2. Verify the sha256 against `<base_url>/<version>/sha256sum.txt`.
      3. Extract to `engine/<version>/` and rename `ollama.exe` → `smolagent-engine.exe`.
      4. Atomically write `current.json`.
      5. Delete other version dirs and `_dl`.
      - On a mismatch, delete the `.part` and final file and raise `EngineError("Checksum mismatch for <asset>")`.
    - `command() -> list[str]`: `[<exe>, "serve"]`. Tests monkeypatch this.
    - `env(port: int) -> dict[str, str]`: `os.environ` + `OLLAMA_HOST=127.0.0.1:<port>`, `OLLAMA_MODELS=<models dir>`, `OLLAMA_CONTEXT_LENGTH=str(settings.num_ctx)`, `OLLAMA_KEEP_ALIVE=10m`.
    - `pick_port() -> int`: `settings.engine_port` if it's bindable on 127.0.0.1, else the first bindable in 11436–11460, else `EngineError`. Never 11434.
    - `start(timeout: float = 60) -> str`:
      - Popen with `creationflags=CREATE_NO_WINDOW` on Windows, stdout/stderr appended to `logs/engine.log`.
      - Assigned to a kill-on-close Job Object via `ctypes` on Windows.
      - Polls `GET /api/version` and returns `http://127.0.0.1:<port>`.
      - On timeout or early exit, raises `EngineError` with the last 20 log lines.
    - `stop() -> None`: terminate, wait 5 s, kill.
    - `running() -> bool`, `url: str | None`

- [ ] **Step 1: Write failing tests** (fixture `release_server`: a local `http.server` serving `<ver>/ollama-windows-amd64.zip`, which contains `ollama.exe` + `lib/x.txt`, and `<ver>/sha256sum.txt`)

```python
def test_install_verifies_renames_and_records(tmp_home, release_server):
    eng = Engine(data_dir(), Settings(), base_url=release_server.url)
    assert eng.install("v9.9.9") == "v9.9.9" and eng.installed_version() == "v9.9.9"
    assert (data_dir() / "engine" / "v9.9.9" / "smolagent-engine.exe").exists()
    assert not (data_dir() / "engine" / "v9.9.9" / "ollama.exe").exists()

def test_checksum_mismatch_cleans_up(tmp_home, release_server):
    release_server.corrupt_checksum()
    with pytest.raises(EngineError, match="Checksum mismatch"):
        Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert Engine(data_dir(), Settings()).installed_version() is None
    assert not any((data_dir() / "engine").rglob("*.zip*"))

def test_download_resumes_from_part_file(tmp_home, release_server):
    # pre-write the first half of the zip to engine/_dl/ollama-windows-amd64.zip.part
    Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert release_server.last_range_header.startswith("bytes=")

def test_port_fallback_when_busy(tmp_home):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 11435)); s.listen()
        assert Engine(data_dir(), Settings()).pick_port() == 11436

def test_start_stop_with_fake_server(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, str(FAKE_OLLAMA), "{port}"])  # start() formats {port}
    url = eng.start(timeout=15)
    assert url.startswith("http://127.0.0.1:1143") and requests.get(url + "/api/version").ok
    eng.stop(); assert not eng.running()

def test_env_points_at_own_models_dir_and_port(tmp_home):
    e = Engine(data_dir(), Settings()).env(11435)
    assert e["OLLAMA_HOST"] == "127.0.0.1:11435" and e["OLLAMA_MODELS"].endswith("models")
```

- [ ] **Step 2:** `pytest tests/test_engine.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement ENGINE. `start()` formats a `{port}` placeholder in `command()` args (used only by the fake). For the Job Object use `ctypes.windll.kernel32` `CreateJobObjectW` / `SetInformationJobObject(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)` / `AssignProcessToJobObject`, keeping the handle on the instance.
- [ ] **Step 4:** `pytest tests/test_engine.py -v`. Expected: 6 passed.
- [ ] **Step 5:** Commit `feat: built-in headless engine (smolagent-engine.exe)`, push.

---

### Task 6: Model manager (installed, search, pull, delete, tools check)

**Files:**
- Modify: `app.py` (MODELS)
- Create: `tests/fixtures/ollama_search_qwen.html`: save a real copy of `https://ollama.com/search?q=qwen&c=tools` at build time.
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: an Ollama-compatible base URL (engine or external).
- Produces:
  - `@dataclass ModelInfo(name: str, size_bytes: int, tools: bool | None)`
  - `@dataclass LibraryModel(name: str, description: str, capabilities: list[str], sizes: list[str])`
  - `@dataclass PullProgress(status: str, completed: int, total: int)`
  - `parse_library_search(html: str) -> list[LibraryModel]`: pure function, returns `[]` on unrecognised markup.
  - `class Models(base_url: str)`:
    - `installed() -> list[ModelInfo]`: `/api/tags` + `/api/show` capabilities.
    - `capabilities(name) -> list[str]`
    - `pull(name: str, cancel: threading.Event | None = None) -> Iterator[PullProgress]`
    - `delete(name) -> None`
    - `search_library(query: str, timeout: float = 10) -> list[LibraryModel]`: GET the search URL then `parse_library_search`. Any network or parse error gives `[]`.
  - `NO_TOOLS_WARNING = "This model can't call tools, so SmolAgent can't search with it."`
  - `SEARCH_FALLBACK = "Search isn't available right now. Type a model name below."`

- [ ] **Step 1: Write failing tests** (fixture `fake_ollama_url` starts `tests/fake_ollama.py`)

```python
def test_parse_real_search_page():
    ms = parse_library_search(FIXTURE.read_text(encoding="utf-8"))
    names = [m.name for m in ms]
    assert "qwen3" in names and all("tools" in m.capabilities for m in ms)
    assert "8b" in next(m for m in ms if m.name == "qwen3").sizes

def test_parse_garbage_returns_empty():
    assert parse_library_search("<html><body>nothing</body></html>") == []

def test_pull_streams_progress_then_installed(fake_ollama_url):
    m = Models(fake_ollama_url)
    steps = list(m.pull("qwen3:8b"))
    assert steps[-1].status == "success" and any(s.total > 0 for s in steps)
    assert [i.name for i in m.installed()] == ["qwen3:8b"] and m.installed()[0].tools is True

def test_model_without_tools_flagged(fake_ollama_url):
    m = Models(fake_ollama_url); list(m.pull("notools:1b"))
    assert next(i for i in m.installed() if i.name == "notools:1b").tools is False

def test_delete_removes(fake_ollama_url):
    m = Models(fake_ollama_url); list(m.pull("qwen3:8b")); m.delete("qwen3:8b")
    assert m.installed() == []

def test_search_network_failure_is_empty(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    assert Models("http://x").search_library("qwen") == []
```

- [ ] **Step 2:** `pytest tests/test_models.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement MODELS. Write the parser with `html.parser` against the saved fixture. Model names come from the result link paths `/library/<name>`. Capabilities and sizes come from each card's tag/size elements, identified from the fixture.
- [ ] **Step 4:** `pytest tests/test_models.py -v`. Expected: 6 passed.
- [ ] **Step 5:** Commit `feat: model manager with ollama.com search and pull`, push.

---

### Task 7: Core API + page rendering

**Files:**
- Modify: `app.py` (CORE)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `render_page(library: Library, file: str, page: int) -> Path`: zoom 1.5, cached as `data_dir()/page_cache/<sha256(file)[:12]>_<page>.png`.
  - `@dataclass Event(kind: str, text: str, pages: list[tuple[str, int, Path]] = field(default_factory=list))`. `kind` is `"step"`, `"answer"` or `"error"`.
  - `@dataclass Status(ok: bool, text: str)`
  - `class ChatSession` (holds one agent)
  - `class Core(home: Path | None = None, model: Model | None = None, engine: Engine | None = None)`:
    - `.library`, `.settings`, `.engine`
    - `models() -> Models` for the active provider's base URL
    - `new_session() -> ChatSession`
    - `ask(question: str, session: ChatSession) -> Iterator[Event]`
    - `index_folder(folder: str, progress=None) -> IndexReport`
    - `library_stats() -> dict`
    - `get_settings() -> Settings`
    - `set_settings(s: Settings) -> None`: saves the settings, then rebuilds the model and restarts the engine if the port or models dir changed.
    - `status() -> Status`
    - `install_engine(progress=None) -> None`
    - `update_engine(progress=None) -> str`: `engine.latest_version()` → if newer than installed, stop, install, start. Returns the version now running.
    - `start_engine() -> None`
    - `shutdown() -> None`: stops the engine.
- `status()` texts (exact):
  - not installed: `Downloading the engine… (<pct>%)` while installing, else `Engine isn't installed. Click Install engine in Settings.`
  - not running: `Engine isn't running. Click Start engine in Settings.`
  - no model: `No model installed yet. Click Pull recommended model.`
  - model lacks tools: `NO_TOOLS_WARNING`
  - external unreachable: `Can't reach Ollama at <url>. Start it, or switch to Built-in engine.`
  - cloud without key: `Add your API key in Settings.`
  - ok: `Engine ready · <model> · <url>` (or `Ollama · <model> · <url>`, or `Cloud · <model>`)
- `ask` behaviour:
  - Empty library: yields `Event("error", "No manuals indexed yet. Add your PDF folder in the Library tab.")`.
  - Otherwise streams the agent run:
    - `search_manuals` tool call: `step` event `searched "<query>"`
    - `read_page` tool call: `step` event `read <file> p.<page>`
  - Final answer: `answer` event with pages = citations → diagram pages first → first 6 → rendered.
  - Any exception: `Event("error", "Couldn't get an answer from the model: <one-line reason>. Check Settings → Test connection.")`.

- [ ] **Step 1: Write failing tests**

```python
def test_render_page_cached(core_with_sample):
    p1 = render_page(core_with_sample.library, "sample.pdf", 2); m = p1.stat().st_mtime_ns
    assert render_page(core_with_sample.library, "sample.pdf", 2) == p1 and p1.stat().st_mtime_ns == m

def test_ask_yields_steps_then_answer_with_pages(core_with_sample):  # ScriptedModel cites p.1 and p.2
    evs = list(core_with_sample.ask("caliper?", core_with_sample.new_session()))
    assert evs[-1].kind == "answer" and any(e.kind == "step" for e in evs)
    assert [(f, p) for f, p, _ in evs[-1].pages] == [("sample.pdf", 2), ("sample.pdf", 1)]

def test_ask_empty_library(tmp_home):
    core = Core(model=ScriptedModel()); evs = list(core.ask("x", core.new_session()))
    assert evs == [Event("error", "No manuals indexed yet. Add your PDF folder in the Library tab.")]

def test_ask_model_failure_is_clean_error(sample_home):
    core = Core(home=sample_home, model=RaisingModel(ConnectionError("refused")))
    e = list(core.ask("x", core.new_session()))[-1]
    assert e.kind == "error" and "Test connection" in e.text and "Traceback" not in e.text

def test_status_engine_not_installed(tmp_home):
    assert Core(model=ScriptedModel()).status().text == "Engine isn't installed. Click Install engine in Settings."

def test_status_external_unreachable(tmp_home):
    core = Core(model=ScriptedModel()); s = core.get_settings()
    s.provider, s.ollama_url = "ollama", "http://127.0.0.1:9"; core.set_settings(s)
    assert core.status().text.startswith("Can't reach Ollama at http://127.0.0.1:9")
```

- [ ] **Step 2:** `pytest tests/test_core.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement CORE.
- [ ] **Step 4:** `pytest -v` (all). Expected: all pass.
- [ ] **Step 5:** Commit `feat: core API, engine lifecycle, page rendering`, push.

---

### Task 8: Gradio UI, window launcher, selftests

**Files:**
- Modify: `app.py` (UI, ENTRY)
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: `Core`, `Event`, `Status`, `Models`, `LibraryModel`, `ModelInfo`, `make_sample_pdf`, `NO_TOOLS_WARNING`, `SEARCH_FALLBACK`.
- Produces:
  - `THEMES`: 4 built-in gradio themes keyed `"Soft"`, `"Default"`, `"Ocean"`, `"Monochrome"` (substitute if the pin lacks one).
  - `build_ui(core: Core) -> gr.Blocks`, tabs **Chat / Library / Settings**:
    - **Chat:**
      - A status line from `core.status()`, refreshed every 3 s while the engine installs or a pull runs. When no model is installed, it shows a **Pull recommended model** button.
      - `gr.Chatbot(type="messages")`. Steps go into one collapsible assistant message (`metadata={"title": "searched N times · read M pages"}`), then the answer markdown, then an assistant message whose content is `gr.Gallery(paths, columns=6)`.
      - Placeholder `Ask about a fault or a job…`, plus Send and New chat.
    - **Library:** folder textbox, Index now (streams `Indexing <file> (n/total)`), stats, log.
    - **Settings:**
      - Provider radio (`Built-in engine` / `External Ollama` / `Cloud`).
      - **Engine** group: version, status, URL, port, models folder, Install engine / Start engine / Update engine.
      - **Models** group:
        - Installed table (name, size GB, tools ✓/✗) with Use / Delete.
        - Search box + results table (name, sizes, description) + size dropdown + Pull.
        - Pull-by-name box + Pull.
        - Progress bar + Cancel.
        - Shows `NO_TOOLS_WARNING` / `SEARCH_FALLBACK` where applicable.
        - Note: `Both engines share your GPU. Large models in both at once can slow each other down.`
      - **External Ollama** URL/model.
      - **Cloud** model id + API key (password box, keyring only).
      - Theme dropdown (`applies on restart`), Save, Test connection.
  - `main(argv: list[str] | None = None) -> int`:
    - When `sys.stdout is None`, redirect stdout/stderr to `data_dir()/logs/app.log`.
    - `--selftest`: temp home, sample PDF, index, assert both sample searches, log `selftest OK`, return 0 (1 on failure).
    - `--engine-selftest [--model <tiny>]`:
      1. Install `ENGINE_PINNED`, start it, and pull the tiny tool model (default chosen at build time, ≤1 GB).
      2. Ask `How do I remove the brake caliper?` against the sample library.
      3. Assert the answer contains `caliper` and a citation.
      4. Stop the engine and assert the process is gone, then return 0/1.
    - `--no-window`: Gradio in a browser tab.
    - Default:
      1. Gradio on `127.0.0.1:<free port>` with `prevent_thread_lock=True` and `theme=THEMES[s.theme]()`.
      2. Background thread A: if the engine isn't installed, run `install_engine`; then `start_engine`.
      3. Background thread B: if `pdf_folder` is set and the library is empty, run `index_folder`.
      4. Open `webview.create_window("SmolAgent", url, width=1200, height=850)` and `webview.start()`.
      5. On close: `core.shutdown()`, `demo.close()`.

- [ ] **Step 1: Write failing tests**

```python
def test_build_ui_has_three_tabs(core_with_sample):
    labels = [b.label for b in build_ui(core_with_sample).blocks.values() if isinstance(b, gr.Tab)]
    assert labels == ["Chat", "Library", "Settings"]

def test_selftest_returns_zero(tmp_home):
    assert main(["--selftest"]) == 0

def test_selftest_survives_no_stdout(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "stdout", None); monkeypatch.setattr(sys, "stderr", None)
    assert main(["--selftest"]) == 0
```

- [ ] **Step 2:** `pytest tests/test_ui.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement UI and ENTRY.
- [ ] **Step 4:** `pytest -v`. Expected: all pass.
- [ ] **Step 5: Manual check:** run `python app.py --no-window` here against `tests/fake_ollama.py` (provider External Ollama pointed at it). Screenshot Chat, Library and Settings (model manager with search results from a live ollama.com query, if reachable from here). Send them to Warwick.
- [ ] **Step 6:** Commit `feat: Gradio UI with model manager in pywebview window`, push.

---

### Task 9: Packaging + GitHub Actions installer build + engine smoke

**Files:**
- Create: `packaging/fetch_model.py`: `python packaging/fetch_model.py <dir>` caches `BAAI/bge-small-en-v1.5` via fastembed with `cache_dir=<dir>`.
- Create: `packaging/smolagent.spec`:
  - onedir, `console=False`, `name="SmolAgent"`, icon.
  - `collect_data_files` for `gradio`, `gradio_client`, `safehttpx`, `groovy`, `litellm` and `rapidocr_onnxruntime`.
  - `("packaging/models","models")`, `("THIRD_PARTY_NOTICES.txt",".")`.
  - `module_collection_mode={"gradio": "py"}`.
  - `hiddenimports` as CI demands.
- Create: `packaging/icon.ico`: Pillow-generated wrench glyph, 256/48/32/16.
- Create: `THIRD_PARTY_NOTICES.txt`: Ollama (MIT, downloaded at runtime, renamed `smolagent-engine.exe`), plus the licenses of the bundled Python packages.
- Create: `packaging/installer.iss`:
  - `AppName=SmolAgent`, `AppVersion={#MyAppVersion}`, `DefaultDirName={localappdata}\Programs\SmolAgent`, `PrivilegesRequired=lowest`, `OutputBaseFilename=SmolAgent-Setup-{#MyAppVersion}`.
  - Start-menu icon, optional desktop icon.
  - `CreateInputDirPage` "Choose your PDF folder". On `ssPostInstall`, if `{localappdata}\SmolAgent\config.json` doesn't exist, write `{"pdf_folder": "<escaped path>"}`.
  - `[Run]` launches with `postinstall`.
  - Uninstall leaves `%LOCALAPPDATA%\SmolAgent` (index, engine, models) in place.
- Create: `.github/workflows/build-windows.yml`:
  - Triggers: `push: tags: ["v*"]` and `workflow_dispatch` (input `engine_smoke: boolean`).
  - **Job `build`** on `windows-latest`:
    1. checkout
    2. setup-python 3.12
    3. `pip install -r requirements.txt -r requirements-dev.txt pyinstaller`
    4. `python packaging/fetch_model.py packaging/models`
    5. `pytest -q` with `SMOLAGENT_MODEL_DIR=packaging/models`
    6. `pyinstaller packaging/smolagent.spec --noconfirm`
    7. Selftest: `$p = Start-Process dist/SmolAgent/SmolAgent.exe -ArgumentList --selftest -Wait -PassThru; if ($p.ExitCode -ne 0) { exit 1 }`
    8. Install Inno Setup via choco if `iscc` is missing.
    9. `iscc /DMyAppVersion=<tag sans v or 0.0.0-dev>`
    10. Upload `dist/` (as `app-dist`) and the installer as artifacts.
    11. On tags, `softprops/action-gh-release@v2` with the installer.
  - **Job `engine-smoke`** on `windows-latest` (needs `build`; runs on tags or `engine_smoke`): download the `app-dist` artifact, run `SmolAgent.exe --engine-selftest` via `Start-Process -Wait -PassThru`, check the exit code, and upload `logs/engine.log` always.
- Modify: `README.md`: install from Releases (signed in), the SmartScreen step, what first launch downloads (~1.5 GB engine) and the recommended model pull, running alongside a normal Ollama (port 11435), and running from source.

- [ ] **Step 1:** Push and trigger `workflow_dispatch` with `engine_smoke: true`. Watch the run.
- [ ] **Step 2:** Fix PyInstaller collection errors from the logs until `build` is green.
- [ ] **Step 3: Verify:**
  - The `build` selftest passes.
  - `SmolAgent-Setup-0.0.0-dev.exe` exists and is < 600 MB (record the size).
  - `engine-smoke` passes, which proves the renamed `smolagent-engine.exe` serves and runs a model.
  - If engine-smoke fails because of the rename, switch to the spec §7.6 fallback (keep `ollama.exe` inside SmolAgent's engine folder), re-run, and report this to Warwick.
- [ ] **Step 4:** Commit `build: Windows installer via Actions + engine smoke test`, push.
- [ ] **Step 5:** Tag `v0.1.0` and push it. Verify the Release has `SmolAgent-Setup-0.1.0.exe`.

---

### Task 10: Acceptance on Warwick's PC

- [ ] **Step 1:** Install `SmolAgent-Setup-0.1.0.exe` and pick the PDF folder. The app opens, indexing runs, and the engine downloads. Record the index time, Library stats and engine download time.
- [ ] **Step 2:** Click **Pull recommended model**. Then use search to find and pull one more tool model, switch to it, and switch back.
- [ ] **Step 3: Side by side:**
  - With normal Ollama running on 11434, SmolAgent's status shows `127.0.0.1:11435`.
  - Task Manager shows `smolagent-engine.exe`.
  - `ollama list` (normal) and SmolAgent's installed list are independent.
  - Closing SmolAgent ends `smolagent-engine.exe` and leaves normal Ollama running.
- [ ] **Step 4:** Ask 5 real questions (2 diagnosis, 2 how-to, 1 diagram lookup). Pass means each answer is sensible, cites pages, and shows the correct thumbnails.
- [ ] **Step 5:** Clone the repo to `D:\GitHub\smolagent`.
- [ ] **Step 6:** Log issues as GitHub issues for v0.1.x. Roadmap: HTML window, Hugging Face search tab.

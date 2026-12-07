# SmolAgent v0.2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fast, accurate answers on multi-GPU PCs (and sensible behaviour on single-GPU ones). v0.2 adds:
- GPU selection
- Thorough/Quick model roles with an Auto/Quick/Thorough chat switch
- presets A/B/C
- a model-swapping switch
- cloud roles (Anthropic, OpenAI, Gemini) with live model lists
- three-layer help on every setting

**Architecture:** Everything stays in the single `app.py` and its existing sections (CONFIG → INGEST → INDEX → AGENT → ENGINE → MODELS → CORE → UI → ENTRY). The UI still only calls `Core`.

New logic goes in the section that owns it:
- **CONFIG:** settings v2, migration, presets, routing.
- **ENGINE:** GPU detection/selection and the engine environment.
- **AGENT:** per-role model building and cloud providers.
- **MODELS:** load/unload/ps and the `RoleSlots` swap logic.
- **CORE:** role-aware ask, preload and status.
- **UI:** Settings, chat switch and help.

**Tech Stack:** unchanged from v0.1. Python 3.12, smolagents 1.26 + LiteLLM, Gradio 6, pywebview, keyring, requests, pytest; built-in Ollama v0.40.9.

**Spec:** `docs/superpowers/specs/2026-11-29-smolagent-v0.2-design.md` (builds on `2026-11-27-smolagent-design.md`).

## Global Constraints

All v0.1 constraints still hold (`2026-11-27-smolagent-v0.1.md` → Global Constraints), except where a line below replaces one.

- **Config:**
  - `Settings.config_version = 2`.
  - A config file without `config_version` (or with 1) is v1 and is migrated once on load, then saved.
- **Presets:**
  - **A** = Thorough `qwen3.8:27b-q8_0`, Quick `qwen3:8b`.
  - **B** = Thorough `qwen3.8:27b-q8_0`, Quick `qwen3.8:27b-q4_K_M`.
  - **C** = both roles `qwen3.8:27b-q8_0`.
  - Every preset sets both role providers to `local`, `thorough_think=True`, `quick_think=False`.
- **First-run role defaults** (ruling R1), by the total VRAM of the GPUs the engine may use:
  - ≥ 44 GB → A
  - ≥ 22 GB → both roles `qwen3.8:27b-q4_K_M`
  - otherwise (incl. CPU only / no NVIDIA) → both roles `qwen3:8b`
  - Applied once, when `roles_set` is False, then `roles_set=True`.
- **Context:**
  - `num_ctx` default **32768**. Migration turns a v1 `16384` into `32768`; any other value is kept.
- **Role requests to Ollama** (chat via LiteLLM, and preloads):
  - Always carry `keep_alive=-1`.
  - A preload is `POST /api/generate {"model", "keep_alive": -1, "options": {"num_ctx": <Settings.num_ctx>}}`.
  - An unload is `POST /api/generate {"model", "keep_alive": 0}`.
  - Loaded models: `GET /api/ps`. A model is fully on the GPUs when `size_vram >= size`.
- **Thinking:**
  - Local role → LiteLLM kwarg `reasoning_effort="high"` (on) or `"none"` (off), sent only when the model's `/api/show` capabilities include `"thinking"`.
  - Cloud roles send no `reasoning_effort` (ruling R2).
- **Swap hint:** shown when swapping is on and any role load took **> 20 s**.
- **GPU detection:**
  - Command: `nvidia-smi --query-gpu=uuid,name,memory.total,pcie.link.gen.max,pcie.link.width.current,display_active --format=csv,noheader,nounits`, timeout 10 s, `CREATE_NO_WINDOW` on Windows.
  - Missing binary or non-zero exit → no GPUs.
- **Engine GPU environment:**
  - Selected GPUs → `CUDA_VISIBLE_DEVICES=<UUIDs comma-joined, in nvidia-smi order>`.
  - CPU only → `CUDA_VISIBLE_DEVICES=-1` and `HIP_VISIBLE_DEVICES=-1`.
  - No NVIDIA GPU detected → set neither.
- **KV cache:**
  - `kv_cache="q8_0"` → `OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_FLASH_ATTENTION=1`.
  - `"f16"` (default) → neither.
- **Cloud providers:**

  | id | label | LiteLLM prefix | keyring user | list-models request |
  |---|---|---|---|---|
  | `anthropic` | Anthropic (Claude) | `anthropic/` | `anthropic_api_key` | `GET https://api.anthropic.com/v1/models?limit=1000`, headers `x-api-key`, `anthropic-version: 2023-06-01` |
  | `openai` | OpenAI | `openai/` | `openai_api_key` | `GET https://api.openai.com/v1/models`, header `Authorization: Bearer <key>` |
  | `gemini` | Google Gemini | `gemini/` | `gemini_api_key` | `GET https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000`, header `x-goog-api-key` |

  - Keyring service stays `SmolAgent`.
  - The v1 user `cloud_api_key` is moved to the provider's user during migration.
- **Auto routing:**
  - Mode `auto|quick|thorough`; the chat default is `auto`.
  - Thorough if an OBD code matches `\b[PBCU][0-9A-F]{4}\b` (case-insensitive) or any THOROUGH word appears.
  - Otherwise Quick if any QUICK word appears; otherwise Thorough.
  - Case-insensitive substring match:
    - **THOROUGH:** `why`, `diagnos`, `intermittent`, `noise`, `won't start`, `wont start`, `no start`, `misfir`, `stall`, `leak`, `smell`, `vibrat`, `warning light`, `check engine`, `fault`, `symptom`, `code`
    - **QUICK:** `where is`, `where's`, `torque`, `capacity`, `spec`, `part number`, `fuse`, `how much`, `what size`, `location`, `gap`, `pressure`, `interval`
- **Help:**
  - `HELP[key] = (short, hover, full)` for every Settings control.
  - `short` ≤ 90 chars; `hover` ≤ 300 chars; `full` is Markdown with the headings `**What it does**`, `**When to change it**`, `**Trade-offs**`.
- **Unchanged:**
  - Never pull a model without a click; never use port 11434.
  - Commits end with the two attribution lines in use (`Co-Authored-By: Claude Opus 5.5 …`, `Claude-Session: …`).

## Review Focus

1. **Preload vs chat context mismatch.** If the preload's `num_ctx` differs from chat's, Ollama reloads the model on the first question, which looks like a 30 s hang. Pinned by Task 4 `test_preload_sends_num_ctx` and Task 3 `test_local_role_model_kwargs`.
2. **Swapping off, roles that don't fit.** Nothing may load mid-chat: the answer comes from the resident role and the header says so. Pinned by Task 4 `test_ensure_no_swap_falls_back` and Task 5 `test_ask_fallback_header`.
3. **Saved GPU UUIDs absent** (hardware changed, app copied). Never pass absent UUIDs: Ollama would silently run on CPU. Pinned by Task 2 `test_resolve_saved_gpus_gone`.
4. **Cloud role with a missing or rejected key.** Expect a one-line chat error and a status that names the provider; the other (local) role keeps working. Pinned by Task 5 `test_ask_cloud_role_without_key`.
5. **Upgrading a real v0.1 config** (cloud user, custom model, `num_ctx` 16384). Nothing is lost, the key is moved, and the app starts. Pinned by Task 1 migration tests and Task 5 `test_core_starts_from_v1_config`.

---

### Task 1: Settings v2, migration, presets, routing (CONFIG)

**Files:** Modify `app.py` (CONFIG section). Create `tests/test_config.py`. Update existing tests that construct `Settings(engine_model=…/ollama_model=…/cloud_model=…)`: grep `tests/`.

**Interfaces:**
- Produces:
  - `CONFIG_VERSION = 2`
  - `ROLES = ("thorough", "quick")`
  - `CLOUD_IDS = ("anthropic", "openai", "gemini")`
  - `PRESETS: dict[str, tuple[str, str]]`
  - `Settings` fields (v1 fields `engine_model`, `ollama_model`, `cloud_model` removed):
    - `config_version: int = 2`
    - `pdf_folder: str = ""`
    - `provider: str = "engine"` (local backend: `engine|ollama`)
    - `engine_port: int = 11435`
    - `engine_models_dir: str = ""`
    - `ollama_url: str = "http://localhost:11434"`
    - `num_ctx: int = 32768`
    - `thorough_provider: str = "local"`, `thorough_model: str = "qwen3:8b"`, `thorough_think: bool = True`
    - `quick_provider: str = "local"`, `quick_model: str = "qwen3:8b"`, `quick_think: bool = False`
    - `roles_set: bool = False`
    - `swapping: bool = True`
    - `kv_cache: str = "f16"`
    - `gpus: list[str] | None = None`, `gpus_known: list[str] = []` (`field(default_factory=list)`), `cpu_only: bool = False`
    - `theme: str = "Soft"`, `k: int = 8`
  - `role(s: Settings, name: str) -> tuple[str, str, bool]` → `(provider, model, think)`
  - `apply_preset(s: Settings, name: str) -> Settings` (returns a copy)
  - `default_roles(total_vram_gb: float) -> tuple[str, str]`
  - `migrate_v1(raw: dict) -> tuple[dict, str | None]` → `(v2 raw dict, cloud provider id whose key must move or None)`
  - `route(question: str, mode: str) -> str` → `"thorough"` or `"quick"`
- `load_settings()` migrates v1:
  - moves the keyring key (`cloud_api_key` → `<provider>_api_key`), best effort;
  - saves the v2 file;
  - returns v2 `Settings`.

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`:
  - `test_defaults`: `Settings().num_ctx == 32768`, `.config_version == 2`, `.gpus is None`, `.swapping is True`.
  - `test_presets`: for `"A"`, `"B"`, `"C"`, `role(apply_preset(Settings(), n), "thorough")` and `role(…, "quick")` equal the Global Constraints values, with think `True`/`False`. The result has `roles_set is True`, and the input is not mutated.
  - `test_default_roles`:
    - `default_roles(48)` == A's pair
    - `default_roles(44)` == A's pair
    - `default_roles(24)` == `("qwen3.8:27b-q4_K_M",)*2`
    - `default_roles(22)` == the same pair
    - `default_roles(12)` == `("qwen3:8b",)*2`
    - `default_roles(0)` == `("qwen3:8b",)*2`
  - `test_migrate_engine_default_model`: `{"provider": "engine", "engine_model": "qwen3:8b", "num_ctx": 16384}` → `num_ctx == 32768`, `roles_set is False`, no `engine_model` key, `config_version == 2`; key-move result `None`.
  - `test_migrate_custom_engine_model`: `engine_model: "llama3.1:70b"` → both role models `llama3.1:70b`, `roles_set True`.
  - `test_migrate_ollama_provider`: `{"provider": "ollama", "ollama_model": "mistral:7b", "num_ctx": 8192}` → provider stays `ollama`, both roles `mistral:7b`, `num_ctx == 8192`.
  - `test_migrate_cloud`, parametrized:
    - `"anthropic/claude-x"` → (`anthropic`, `claude-x`)
    - `"gemini/gemini-2.5-pro"` → (`gemini`, `gemini-2.5-pro`)
    - `"openai/gpt-x"` → (`openai`, `gpt-x`)
    - `"gpt-x"` → (`openai`, `gpt-x`)

    In each case both role providers and models get the pair, `provider == "engine"`, and the key-move result is the provider id.
  - `test_migrate_unknown_cloud_prefix`: `"groq/llama"` → roles local, `roles_set False`, key-move `None`.
  - `test_load_settings_migrates_and_moves_key(tmp_home, monkeypatch)`:
    - Write a v1 cloud config to `tmp_home/"config.json"` and fake keyring get/set/delete into a dict holding `("SmolAgent","cloud_api_key"): "sk"`.
    - After `load_settings()`: the store has `("SmolAgent","anthropic_api_key"): "sk"`, and the file on disk has `config_version: 2`.
    - A keyring that raises on set still returns migrated settings.
  - `test_route`, parametrized `(question, mode, expected)`:
    - `("P0301 on cylinder 1", "auto", "thorough")`
    - `("why does the fan run after shutdown", "auto", "thorough")`
    - `("torque for caliper bolts", "auto", "quick")`
    - `("where is fuse 23", "auto", "quick")`
    - `("replace the timing belt", "auto", "thorough")`
    - `("torque spec, car is misfiring", "auto", "thorough")`
    - `("p0420", "auto", "thorough")`
    - `("torque for caliper bolts", "thorough", "thorough")`
    - `("why noise", "quick", "quick")`
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_config.py -q`. Expected: FAIL (names not defined).
- [ ] **Step 3: Implement** in CONFIG:
  - Constants, `Settings` v2, `role`, `apply_preset` (`dataclasses.replace`), `default_roles`, `migrate_v1`, `route`.
  - `route` uses module constants `THOROUGH_WORDS`, `QUICK_WORDS` and `OBD_CODE = re.compile(r"\b[PBCU][0-9A-F]{4}\b", re.I)`.
  - `load_settings` drops unknown keys (as v1 did) after migration.
  - Fix every existing caller of the removed fields so the whole suite still imports. Later tasks give them their real v2 behaviour; here, `build_model` and `Core` read `role(s, "thorough")`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: `test_config.py` passes; the rest of the suite passes or fails only where a test asserts v1 field names. Update those tests to v2 names (same assertions).
- [ ] **Step 5: Commit** `feat(config): settings v2 with migration, presets, role defaults and auto routing`.

### Task 2: GPU detection and selection, engine environment (ENGINE + Core hook)

**Files:** Modify `app.py` (ENGINE section; `Core.start_engine`, `Core.set_settings`, new `Core._apply_gpus`). Tests: `tests/test_engine.py`, `tests/test_core.py`.

**Interfaces:**
- Consumes: Task 1 `Settings`, `default_roles`.
- Produces:
  - `@dataclass(frozen=True) GpuInfo(uuid: str, name: str, vram_mb: int, pcie_gen: str, pcie_width: str, display: bool)`
  - `detect_gpus(run: Callable = subprocess.run) -> list[GpuInfo]`
  - `@dataclass GpuChoice(visible: str | None, settings: Settings, notices: list[str])`
  - `resolve_gpus(s: Settings, detected: list[GpuInfo]) -> GpuChoice` (pure; never mutates `s`)
  - `Engine.gpu_visible: str | None` (default `None`), read by `Engine.env()`
  - `Core.gpus() -> list[GpuInfo]` (last detection)
  - `Core.notices: list[str]`
  - `Core.__init__(…, detect: Callable[[], list[GpuInfo]] = detect_gpus)` (test seam)

- [ ] **Step 1: Write the failing tests:**
  - `test_detect_gpus_parses_csv`: a fake `run` returns stdout containing these two lines:

    ```
    GPU-aaa, NVIDIA GeForce Compute GPU, 24576, 4, 8, Disabled
    GPU-ccc, NVIDIA GeForce Display GPU, 12282, 4, 1, Enabled
    ```

    The result is two `GpuInfo`: the first is `vram_mb=24576, pcie_gen="4", pcie_width="8", display=False`; the second has `display=True`. Assert the argv equals the Global Constraints command.
  - `test_detect_gpus_missing_binary`: `run` raises `FileNotFoundError` → `[]`; non-zero returncode → `[]`; `[N/A]` fields parse without raising (`pcie_gen="?"`).
  - `test_resolve_first_run`: `gpus=None` with 3 detected → `visible == "GPU-aaa,GPU-bbb,GPU-ccc"`. Settings `gpus` and `gpus_known` hold all three. One notice, starting `"Using all 3 GPUs:"`.
  - `test_resolve_user_choice_sticks`: `gpus=["GPU-aaa","GPU-bbb"]`, known all 3 → `visible == "GPU-aaa,GPU-bbb"`, no notices.
  - `test_resolve_new_gpu`: known `[aaa, bbb]`, gpus `[aaa]`, detected aaa, bbb, ddd → `ddd` is appended to `gpus` and `gpus_known`; `visible == "GPU-aaa,GPU-ddd"`. Exactly one notice: `"New GPU found: <name>. In use. Change in Settings → GPUs."`
  - `test_resolve_saved_gpus_gone`: gpus `["GPU-old"]`, detected aaa, bbb → `visible == "GPU-aaa,GPU-bbb"`; settings gpus now `[aaa, bbb]`; the notice starts `"Your saved GPUs aren't in this PC."`.
  - `test_resolve_cpu_only`: `cpu_only=True` → `visible == "-1"`. Also, `gpus == []` with GPUs present → `visible == "-1"`, and there is no "saved GPUs gone" notice.
  - `test_resolve_no_nvidia`: `detected == []` → `visible is None`, settings unchanged, no notices.
  - `test_env_gpu_and_kv`:
    - `engine.gpu_visible = "GPU-aaa"` → `env["CUDA_VISIBLE_DEVICES"] == "GPU-aaa"` and no `HIP_VISIBLE_DEVICES` key set by us.
    - `"-1"` → both CUDA and HIP are `"-1"`.
    - `kv_cache="q8_0"` → `OLLAMA_KV_CACHE_TYPE == "q8_0"` and `OLLAMA_FLASH_ATTENTION == "1"`.
    - `"f16"` → neither key added.
  - `test_core_applies_gpus_and_default_roles(tmp_home)`:
    - Build `Core(home=tmp_home, detect=lambda: [two 24 GB GPUs])` with a fake engine whose `start()` records `gpu_visible`.
    - Start the engine. The engine saw both UUIDs.
    - `role(core.get_settings(), "thorough")[1] == "qwen3.8:27b-q8_0"`, `roles_set` is True, and it was saved to disk.
    - A second start with the display GPU added appends a notice.
    - Use the existing fake-engine pattern in `tests/test_core.py`.
  - `test_set_settings_restarts_on_gpu_change`: a running fake engine restarts when `gpus`, `cpu_only` or `kv_cache` change, and does not restart for a `theme` change.
- [ ] **Step 2: Run** `pytest tests/test_engine.py tests/test_core.py -q -k "gpu or kv or detect or resolve"`. Expected: FAIL.
- [ ] **Step 3: Implement:**
  - `detect_gpus`, `resolve_gpus`, the `Engine.env` additions.
  - `Core._apply_gpus()`: detect, resolve, save if changed, apply `default_roles` once (when `roles_set` is False) using the sum of `vram_mb` over the visible GPUs / 1024, set `engine.gpu_visible`, extend `self.notices`.
  - Call `Core._apply_gpus()` at the top of `Core.start_engine()`, inside the single-flight guard.
  - Extend the `set_settings` restart tuple with `gpus`, `cpu_only` and `kv_cache`.
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat(engine): GPU detection and selection by UUID, CPU only, KV cache type`.

### Task 3: Per-role models and cloud providers (AGENT)

**Files:** Modify `app.py` (AGENT section). Tests: `tests/test_agent.py`.

**Interfaces:**
- Consumes: Task 1 `role`, `Settings`.
- Produces:
  - `@dataclass(frozen=True) CloudProvider(label: str, prefix: str, key_user: str, models_url: str)`
  - `CLOUD_PROVIDERS: dict[str, CloudProvider]` (the Global Constraints table)
  - `class CloudError(Exception)`
  - `cloud_key(provider: str) -> str | None` (keyring errors → `None`)
  - `set_cloud_key(provider: str, key: str) -> None`
  - `list_cloud_models(provider: str, key: str, get: Callable = requests.get, timeout: float = 10) -> list[str]`: sorted and de-duplicated. On HTTP 401/403 it raises `CloudError("<label> rejected the API key.")`; on any other failure, `CloudError("Couldn't reach <label>: <one line>")`.
  - `build_model(s: Settings, role_name: str, engine_url: str | None = None, can_think: bool = True) -> Model`. This replaces the v1 signature; `_point_litellm_at` behaviour is kept.

- [ ] **Step 1: Write the failing tests:**
  - `test_local_role_model_kwargs`, for engine and for ollama providers:
    - `build_model(s, "thorough", "http://127.0.0.1:11435")` gives `model_id == "ollama_chat/<thorough_model>"`.
    - Its kwargs include `num_ctx == s.num_ctx`, `keep_alive == -1` and `reasoning_effort == "high"`.
    - The `"quick"` role (think False) has `reasoning_effort == "none"`.
    - `can_think=False` → no `reasoning_effort` key.
    - Read kwargs from the smolagents model's stored kwargs, the same way existing `test_agent.py` model tests do.
  - `test_cloud_role_model`: thorough provider `anthropic`, model `claude-x`, keyring user `anthropic_api_key` holding `sk` → `model_id == "anthropic/claude-x"`, `api_key == "sk"`, no `reasoning_effort`, no `num_ctx`. With no key → `CloudError` whose message contains `Anthropic (Claude)` and `API key`.
  - `test_list_cloud_models`, with a fake `get` recording url, headers and params:
    - **anthropic:** `{"data": [{"id": "b"}, {"id": "a"}]}` → `["a", "b"]`; headers carry `x-api-key` and `anthropic-version: 2023-06-01`.
    - **openai:** ids `["gpt-x", "text-embedding-3-small", "tts-1", "whisper-1", "dall-e-3", "omni-moderation-latest", "gpt-x-realtime", "gpt-x-transcribe", "o4"]` → `["gpt-x", "o4"]`. The denylist substrings are `embedding`, `tts`, `whisper`, `dall-e`, `moderation`, `realtime`, `transcribe`, `audio`, `image`, `search`. Header `Authorization: Bearer sk`.
    - **gemini:** `{"models": [{"name": "models/gemini-x", "supportedGenerationMethods": ["generateContent"]}, {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]}` → `["gemini-x"]`. Header `x-goog-api-key`.
  - `test_list_cloud_models_errors`: status 401 → `CloudError` with "rejected"; a `requests.ConnectionError` → `CloudError` with "Couldn't reach".
  - Update the existing `build_model` tests in `tests/test_agent.py` to the new signature.
- [ ] **Step 2: Run** `pytest tests/test_agent.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the interfaces above. LiteLLM gets cloud keys via `api_key=`; never write keys to `config.json` or logs.
- [ ] **Step 4: Run** the full suite, including `_agent_roundtrip`, which calls `build_model`: update that call to `build_model(Settings(provider="ollama", ollama_url=url, thorough_model="selftest"), "thorough")`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(agent): per-role models with thinking control; Anthropic, OpenAI, Gemini providers`.

### Task 4: Load, unload and swap logic (MODELS)

**Files:** Modify `app.py` (MODELS section). Modify `tests/fake_ollama.py`. Tests: `tests/test_models.py`.

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Loaded(name: str, size: int, size_vram: int)`
  - `Models.load(name: str, num_ctx: int) -> float`: seconds from the response's `load_duration` (ns); timeout `(10, 600)`; raises `ModelError` on an `error` field.
  - `Models.unload(name: str) -> None`
  - `Models.loaded() -> list[Loaded]`
  - `@dataclass SlotReport(load_s: dict[str, float], both_fit: bool, resident: list[str], notices: list[str])`
  - `@dataclass Ensure(model: str, load_s: float | None, fallback: bool)`
  - `class RoleSlots`:
    - `__init__(self, models: Models, num_ctx: int, gpu: bool)`
    - `preload(self, thorough: str | None, quick: str | None, swapping: bool) -> SlotReport`
    - `ensure(self, want: str, other: str | None, swapping: bool, both_fit: bool) -> Ensure`
  - `None` means "that role is a cloud role". `gpu=False` (CPU only / no NVIDIA) means "fits" = "present in /api/ps".
- **Fake Ollama:**
  - `POST /api/generate`: `keep_alive` -1 loads the model; 0 unloads it.
  - `load_duration` comes from `MODELS[name].get("load_ns", 1_000_000_000)`.
  - Loading honours a VRAM budget (bytes) set by `POST /_config {"vram": N}` (default unlimited). Per model, `size_vram = min(size, budget left)`. Loading evicts nothing.
  - `GET /api/ps` lists loaded models.
  - The last body of each path is kept for `GET /_last?path=/api/generate`.

- [ ] **Step 1: Write the failing tests** (they use `fake_ollama_url`; seed models with the fake's existing pull):
  - `test_preload_sends_num_ctx`: after `Models(url).load("a:1", 32768)`, the last `/api/generate` body is `{"model": "a:1", "keep_alive": -1, "options": {"num_ctx": 32768}}`; the return value is `1.0`.
  - `test_unload_and_loaded`: load, then `loaded()` lists it; unload, then it's gone.
  - `test_preload_both_fit`: budget unlimited; `preload("big", "small", swapping=True)` → `both_fit True`, resident `["big", "small"]`, `load_s` keys `{"big", "small"}`, no notices.
  - `test_preload_same_model`: `preload("big", "big", …)` loads once and `both_fit` is True.
  - `test_preload_swap_when_not_fit`: budget smaller than big+small; swapping on → `both_fit False`, resident `["big"]`, small is unloaded, and big is fully on the GPU (`size_vram == size`).
  - `test_preload_no_swap_notice`: same budget, swapping off → resident `["big"]`, and one notice containing `"swapping is off"` and `"preset A or C"`.
  - `test_preload_slow_load_hint`: `load_ns` 25 s and swapping on → a notice containing `"slow drive"` and `"Model swapping"`. With swapping off, no hint.
  - `test_preload_cloud_role`: `preload("big", None, True)` loads only big; `both_fit` True.
  - `test_ensure_swaps`: both_fit False, swapping on, big resident → `ensure("small", "big", True, False)` unloads big, loads small, and returns `Ensure("small", 1.0, False)`.
  - `test_ensure_no_swap_falls_back`: swapping off, only big resident → `ensure("small", "big", False, False) == Ensure("big", None, True)`, and nothing is loaded or unloaded (check `/_requests`).
  - `test_ensure_resident_or_empty`: a resident `want` → `Ensure(want, None, False)` with no requests. Nothing resident, swapping off → `Ensure(want, None, False)` (Ollama will load; ruling R3).
  - `test_ensure_cpu_mode`: `gpu=False` with `size_vram` 0 still counts as resident.
- [ ] **Step 2: Run** `pytest tests/test_models.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the Models methods, `RoleSlots` and the fake endpoints. Notice texts:
  - `"Thorough and Quick don't both fit in VRAM and swapping is off. Pick preset A or C in Settings, or turn swapping on."`
  - `"Loading took {s:.0f} s. If your models are on a slow drive, turn Model swapping off in Settings."`
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat(models): preload, unload, VRAM fit check and role swapping`.

### Task 5: Role-aware Core (ask, preload, status, notices, shutdown, selftests)

**Files:** Modify `app.py` (CORE, `_background_startup`, `_engine_selftest_body`, `_agent_roundtrip`). Tests: `tests/test_core.py`, `tests/test_ui.py` (selftest tests).

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - `Event` gains `header: str = ""`.
  - `Core.ask(question: str, session: ChatSession, mode: str = "auto") -> Iterator[Event]`. The `"answer"` event's `header` is `"<Role> · <model> · thinking on|off"`. On fallback the header is `"Quick model isn't loaded; answered with Thorough (<model>)."` (or the reverse).
  - `Core.preload_roles() -> SlotReport | None`: no-op (None) for an unreachable backend; it extends `notices`.
  - `Core.load_times: dict[str, float]` (keyed by role), `Core.both_fit: bool`.
  - `Core.missing_role_models() -> list[str]`: local role models not installed, in role order, de-duplicated.
  - `Core.loading_text: str | None`: e.g. `"Loading Thorough (qwen3.8:27b-q8_0)…"` while a preload or swap runs.
  - `Core.status()` texts:
    - ok: `"<backend label> · Thorough <m> · Quick <m>"`
    - missing models: `"Not installed: <m1>, <m2>. Click Pull role models."`
    - no tools: `NO_TOOLS_WARNING` with the model name
    - cloud role without key: `"Add your <label> API key in Settings."`
    - `loading_text` while set
  - The model cache is keyed by `(role, provider, backend url, model, think, can_think)`. `can_think` comes from `/api/show` and is cached per model name.

- [ ] **Step 1: Write the failing tests:**
  - `test_ask_routes_by_mode(core_with_sample)`: inject one scripted model per role through a `Core` test seam `models_by_role={"thorough": m1, "quick": m2}`, which replaces v1 `model=`. Keep `model=` working as "both roles". `mode="quick"` hits m2; `"auto"` with `"P0301"` hits m1; and `header` starts with `"Quick · "` / `"Thorough · "`.
  - `test_ask_fallback_header`: stub `RoleSlots.ensure` to return `Ensure("big", None, True)` → the answer header says `"isn't loaded; answered with"`.
  - `test_ask_cloud_role_without_key`: thorough provider `anthropic`, no key → a single error event containing `"Anthropic (Claude) API key"`. A quick question in the same session still answers via the local scripted model.
  - `test_missing_role_models`, using `fake_ollama_url` and the ollama provider: thorough `a:1` installed, quick `b:1` missing → `["b:1"]`. Status text is `"Not installed: b:1. Click Pull role models."`.
  - `test_status_ok_lists_roles`: both installed with tools → the text contains `"Thorough a:1"` and `"Quick b:1"`.
  - `test_preload_roles_records_times_and_notices`, with the fake and a small budget: `load_times` has both roles when they fit; when they don't fit with swapping off, `notices` gains the swapping notice.
  - `test_shutdown_unloads_on_external_ollama`: provider `ollama` → after `shutdown()`, the fake got `/api/generate` with `keep_alive` 0 for each loaded role model. With provider `engine` there are no unload calls (the engine is stopped instead).
  - `test_core_starts_from_v1_config(tmp_home)`: write the v1 cloud config from Task 1 → `Core(home=tmp_home)` constructs, `status()` doesn't raise, and `role(core.get_settings(), "thorough")[0] == "anthropic"`.
  - `test_selftest_logs_agent_roundtrip_step` (existing) still passes.
  - `test_engine_selftest_sets_both_roles`: monkeypatch the Core engine calls (as the existing engine-selftest tests do) → the settings passed to `set_settings` have `thorough_model == quick_model == <model>` and `roles_set True`.
- [ ] **Step 2: Run** `pytest tests/test_core.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement:**
  - `ask`: route; ensure via `RoleSlots` (skipped for cloud roles and injected models); get the model for the role; reuse the session agent (swap `agent.model`, as v1 does); attach the header.
  - Preload: `_background_startup` calls `core.preload_roles()` after `start_engine()` for the engine provider, and directly for the ollama provider. It is skipped when `missing_role_models()` is non-empty.
  - Shutdown: best-effort unloads with timeout 2 s, only for the ollama provider.
  - Update `_agent_roundtrip` and `_engine_selftest_body` to the v2 settings (`mode="thorough"` for the engine selftest).
- [ ] **Step 4: Run** the full suite, plus `.venv/bin/python app.py --selftest`. Expected: PASS, and the log has `selftest step agent-roundtrip OK`.
- [ ] **Step 5: Commit** `feat(core): role-aware chat with routing, preload, swap fallback and role status`.

### Task 6: Settings and chat UI (GPUs, roles, presets, swapping, cloud, HF names)

**Files:** Modify `app.py` (UI section: handlers + `build_ui`). Tests: `tests/test_ui.py`.

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces (handlers are plain functions, called directly by tests):
  - `gpu_choices(core) -> list[tuple[str, str]]`: `(label, uuid)` with label `"<name> · <GB> GB · PCIe <gen>.0 x<width>"`, plus `" · 🖥"` when `display`.
  - `save_ui_settings(core, v: dict) -> str`. This replaces the positional v1 form. Keys:
    - local backend: `backend`, `port`, `models_dir`, `ollama_url`, `num_ctx`, `kv_cache`
    - GPUs: `gpus` (list of uuid), `cpu_only`
    - roles: `thorough_provider`, `thorough_model`, `thorough_think`, `quick_provider`, `quick_model`, `quick_think`
    - `swapping`, `theme`
    - keys: `anthropic_key`, `openai_key`, `gemini_key` (blank = keep the stored key)

    Rules:
    - No GPUs ticked while GPUs exist and `cpu_only` is False → save `cpu_only=True` and append `"No GPU ticked, so CPU only is on."`.
    - If roles/ctx/swapping/GPUs changed, it starts `core.preload_roles()` on a daemon thread.
  - `preset_values(name: str) -> dict`: role fields for `save_ui_settings`.
  - `preset_b_interactive(swapping: bool) -> bool`.
  - `load_times_md(core) -> str`: per role `"Thorough: 7.8 s"`, plus the > 20 s hint line when it applies.
  - `role_model_choices(core, provider: str) -> list[str]`: installed local models for `local`; `list_cloud_models` for cloud using the stored key, or `[]` with no key.
  - `cloud_test(core, provider: str, key: str) -> tuple[str, list[str]]`: stores a non-blank key, lists models, returns `("Connected · N models", models)` or the `CloudError` text and `[]`.
  - `installed_rows`: names starting `hf.co/` whose tools mark isn't `✓` get the suffix `" (experimental)"`.
  - `use_model(core, name: str, role_name: str) -> str`: replaces v1 `use_model`. It sets that role to provider `local` + `name` and returns `"Thorough now uses <name>."`. The installed table gets two buttons, `Use for Thorough` and `Use for Quick`, in place of `Use`.
  - `chat_send(core, question, chat, mode="auto")`: shows `ev.header` as an italic first line of the answer message.
- **Controls:**
  - Settings tab, top to bottom:
    - **Local backend:** Radio Built-in engine / External Ollama.
    - **GPUs:** CheckboxGroup from `gpu_choices`; CPU only Checkbox.
    - **Models:**
      - Preset buttons A / B / C (B uses `preset_b_interactive`).
      - Thorough: provider Dropdown, model Dropdown (`allow_custom_value=True`), Thinking Checkbox (hidden for cloud).
      - Quick: the same three controls.
      - Model swapping Checkbox; `load_times_md`.
      - Context Number; KV cache Radio.
      - Existing installed/search/pull block, with the pull-by-name placeholder `qwen3:8b or hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0`.
    - **Cloud:** per provider, a key box (password) + Test.
    - **Engine:** existing install/start/update + port + models folder.
    - **External Ollama:** URL.
    - Theme; Save.
  - Chat: a Radio `Auto | Quick | Thorough` (value `Auto`) beside Send.
  - The status-banner button becomes `Pull role models` and pulls the first of `core.missing_role_models()`.
  - The status line appends each of `core.notices` as `ℹ <notice>`.

- [ ] **Step 1: Write the failing tests:**
  - `test_gpu_choices_labels`: the fake detect gives two GPUs → labels `"NVIDIA GeForce Compute GPU · 24 GB · PCIe 4.0 x8"` and the display GPU label ends with `" · 🖥"`.
  - `test_save_no_gpu_ticked_means_cpu_only`.
  - `test_save_roles_and_preload_started`: monkeypatch `core.preload_roles` to record calls → a changed `quick_model` saves and triggers one call; a theme-only change triggers none.
  - `test_save_cloud_key_goes_to_keyring_not_config`: `anthropic_key="sk"` → keyring user `anthropic_api_key` set; `config.json` doesn't contain `sk`; blank keeps the existing key.
  - `test_preset_values_and_b_interactive`: `preset_values("B")["quick_model"] == "qwen3.8:27b-q4_K_M"`; `preset_b_interactive(False) is False`.
  - `test_load_times_md_hint`: load times 25 s with swapping on → contains `"slow drive"`.
  - `test_cloud_test_messages`: fake `list_cloud_models` → `"Connected · 2 models"`; `CloudError` → its text.
  - `test_installed_rows_marks_hf_experimental`.
  - `test_use_model_per_role`: `use_model(core, "a:1", "quick")` → quick is `("local", "a:1", False)`, and thorough is unchanged.
  - `test_chat_send_shows_header_and_mode`: scripted model; `mode="quick"` → the answer message content starts with `"*Quick · "`.
  - `test_status_view_shows_notices`.
  - Update the existing settings/chat UI tests to the new handler signatures (same assertions).
  - `--gui-selftest` still passes. It builds the UI, so a broken `build_ui` fails here.
- [ ] **Step 2: Run** `pytest tests/test_ui.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the handlers and the `build_ui` layout. All component wiring passes a dict to `save_ui_settings` (`dict(zip(KEYS, values))`).
- [ ] **Step 4: Run** the full suite, plus `.venv/bin/python app.py --gui-selftest`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(ui): GPU picker, Thorough/Quick roles, presets, swapping, cloud keys, chat mode switch`.

### Task 7: Settings help (one-liner, hover, ⓘ panel) and README

**Files:** Modify `app.py` (UI: `HELP`, `help_md`, `build_ui`, `launch(head=…)`), `README.md`. Tests: `tests/test_ui.py`.

**Interfaces:**
- Consumes: Task 6 control keys.
- Produces:
  - `SETTINGS_KEYS: tuple[str, ...]`: every Settings control, using Task 6's dict keys plus `presets`, `pull`, `engine_actions`.
  - `HELP: dict[str, tuple[str, str, str]]`
  - `help_md(core, key) -> str`: `full`, plus an `**On this PC:**` line for `gpus` (the detected GPU labels), `presets` (the preset `default_roles` picks for the visible VRAM, as A, "27B Q4 one model" or "8B one model") and `num_ctx` (`32768`; "lower it if answers are slow on CPU").
  - `help_head() -> str`: a `<script>` that sets each control's `title` from the hover texts. Every control and its ⓘ button carry `elem_id=f"set-{key}"` / `f"help-{key}"`.
  - **UI:**
    - Each control's `info=HELP[key][0]`.
    - A small `ⓘ` button per control.
    - A right-side `gr.Column(visible=False)` help panel (Markdown + Close). Clicking ⓘ shows `help_md(core, key)` in it.
    - `main()` passes `head=help_head()` to `demo.launch`. If Gradio 6 takes `head` on `gr.Blocks` instead, put it there and record the ruling.

- [ ] **Step 1: Write the failing tests:**
  - `test_help_covers_every_setting`: `set(HELP) == set(SETTINGS_KEYS)`; each `short` ≤ 90, `hover` ≤ 300; each `full` contains the three headings.
  - `test_help_md_this_pc`: with a fake detect of two 24 GB GPUs, `help_md(core, "presets")` contains `"**On this PC:**"` and `"A"`; `help_md(core, "gpus")` lists both labels.
  - `test_help_head_has_every_hover`: `help_head()` contains every `json.dumps(hover)` and every `help-<key>` id.
  - `test_build_ui_has_help_buttons`: `build_ui(core)` returns Blocks whose components include an elem_id `help-<key>` for every key. Walk `demo.blocks.values()`.
- [ ] **Step 2: Run** `pytest tests/test_ui.py -q -k help`. Expected: FAIL.
- [ ] **Step 3: Implement** the HELP texts. Write them for a mechanic who isn't an ML person: plain words, units in GB/seconds, a recommended value. Then the panel wiring and the head script.
- [ ] **Step 4: Update `README.md`:** a "What's new in v0.2" section, plus the GPU, roles/presets/swapping, cloud and help sections. Remove v0.1 statements made untrue by v0.2: the single-model engine, `num_ctx` 16384, the cloud provider radio.
- [ ] **Step 5: Run** the full suite, `--selftest` and `--gui-selftest`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(ui): three-layer help for every setting; README for v0.2`.

### Task 8: Windows CI and acceptance on the dev PC

**Files:** none unless a defect is found.

- [ ] **Step 1:** Push `main`. Run `gh workflow run build-windows.yml -R walladanger/SmolAgent --ref main -f engine_smoke=true`. Expected: `build` and `engine-smoke` both succeed, and the engine log shows an answer with a citation.
- [ ] **Step 2:** The owner installs the CI installer over v0.1. Expected:
  - The v0.1 config migrates: PDF folder kept, `num_ctx` 32768.
  - The first-run notice lists 3 GPUs.
  - He unticks the display GPU and saves.
  - `nvidia-smi` shows `smolagent-engine.exe` only on the compute GPUs once a model is loaded.
- [ ] **Step 3:**
  - Preset A, then Pull role models (Thorough 30 GB, Quick ~5 GB).
  - After preload, Settings shows both load times.
  - `Auto` sends "P0301 misfire" to Thorough and "torque for caliper bolts" to Quick, with no load between them.
- [ ] **Step 4:**
  - Preset B with swapping on: switching roles reloads in under ~15 s from NVMe.
  - Swapping off: B is greyed out, and a Quick question with B's models answers from Thorough with the fallback header.
- [ ] **Step 5:** Cloud: add an Anthropic key, Test shows models, set Thorough = Claude, and a question answers with citations.
- [ ] **Step 6:** Help: hover shows tooltips; ⓘ opens the panel with "On this PC".
- [ ] **Step 7:** Pull `hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0` (optional) and Inkling-2-Mini via `hf.co/…`. They appear as `(experimental)` until their tools check passes. Record the results in the ledger.
- [ ] **Step 8 (optional benchmark):** Thorough `qwen3.8:27b-q8_0` vs `qwen3.8:27b-mtp-q8_0`. Ask the same 3 questions and note tokens/s from `ollama ps` / the engine log, plus answer quality. If MTP is faster with equal answers, propose changing presets A/B/C to it (a one-line `PRESETS` change).

---

## Rulings (made while planning, open to the owner's veto)

- **R1 — First-run role defaults by VRAM** (44/22 GB thresholds). The spec's preset-A default would put a 30 GB model on a single-GPU PC. Cost if wrong: a different first-run model, changeable in one click.
- **R2 — Cloud roles send no `reasoning_effort`.** Thinking parameters differ per provider and per model, and a wrong one errors. The Thinking switch is hidden for cloud roles. Cost if wrong: cloud answers without extended thinking.
- **R3 — Nothing resident, swapping off: the question still runs**, and Ollama loads the model. The alternative is no answer. Cost if wrong: one load mid-chat on a slow drive.
- **R4 — External Ollama:** SmolAgent pins role models (`keep_alive=-1`) while running and unloads them on exit, so your own Ollama isn't left holding VRAM.
- **R5 — v1 cloud configs with providers other than Anthropic/OpenAI/Gemini** fall back to local roles.
- **R6 — A custom v0.1 model becomes both roles, not just Thorough** (the spec says "becomes the Thorough model"). This keeps an upgraded install working without forcing a second download. Cost if wrong: Quick needs one click to change.

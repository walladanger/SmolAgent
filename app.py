"""SmolAgent: agentic search over car-repair PDFs (single-file app)."""
from __future__ import annotations

import contextlib
import functools
import gzip
import hashlib
import inspect
import io
import json
import os
import queue
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

_T0 = time.perf_counter()  # module import start: startup timings in app.log are measured from here

import numpy as np  # noqa: E402

# ===== CONFIG =====

# Tool-capable on the Ollama library; 8B at default quantisation fits 8-12 GB VRAM.
DEFAULT_ENGINE_MODEL = "qwen3:8b"


def data_dir() -> Path:
    """Per-user data dir: $SMOLAGENT_HOME, else %LOCALAPPDATA%\\SmolAgent, else ~/.smolagent."""
    env = os.environ.get("SMOLAGENT_HOME")
    if env:
        p = Path(env)
    elif sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        p = Path(os.environ["LOCALAPPDATA"]) / "SmolAgent"
    else:
        p = Path.home() / ".smolagent"
    p.mkdir(parents=True, exist_ok=True)
    return p


CONFIG_VERSION = 3
ROLES = ("thorough", "quick")
CLOUD_IDS = ("anthropic", "openai", "gemini")
_Q8, _Q4 = "qwen3.8:27b-q8_0", "qwen3.8:27b-q4_K_M"
PRESETS: dict[str, tuple[str, str]] = {  # name -> (thorough model, quick model)
    "A": (_Q8, DEFAULT_ENGINE_MODEL),
    "B": (_Q8, _Q4),
    "C": (_Q8, _Q8),
}


MONITOR_ITEMS = ("gpu", "vram", "cpu", "ram")  # the monitor pill's donuts: GPU load and VRAM per ticked GPU, CPU, RAM
MONITOR_DEFAULT = ("cpu", "ram", "gpu", "vram")  # owner, 2026-12-04: CPU, RAM, then load + VRAM per GPU


@dataclass
class Settings:
    config_version: int = CONFIG_VERSION
    pdf_folder: str = ""
    provider: str = "engine"  # local backend: engine | ollama
    engine_port: int = 11435
    engine_models_dir: str = ""  # "" means data_dir()/models
    model_folder: str = ""  # the user's own folder of GGUF files, listed under "On this PC"; "" = none picked
    ollama_url: str = "http://localhost:11434"
    num_ctx: int = 32768
    thorough_provider: str = "local"  # local | anthropic | openai | gemini
    thorough_model: str = DEFAULT_ENGINE_MODEL
    thorough_think: bool = True
    quick_provider: str = "local"
    quick_model: str = DEFAULT_ENGINE_MODEL
    quick_think: bool = False
    roles_set: bool = False
    swapping: bool = True
    kv_cache: str = "f16"  # f16 | q8_0
    gpus: list[str] | None = None  # None = all detected GPUs
    gpus_known: list[str] = field(default_factory=list)
    cpu_only: bool = False
    theme: str = "Soft"
    k: int = 8
    preset: str = ""  # an HTML_PRESETS id, or "" = Custom setup (roadmap Decision 8)
    check_mode: str = "off"  # off | review | consensus (Two-model check)
    harness: str = "own"  # agent loop: own | strands | strands-app (Stage 2 bake-off; AGENT_LOOPS)
    check_model: str = "inkling-2-mini"
    web_tips: bool = False  # Web extras: both off = SmolAgent never goes online (ruling R13)
    web_exp: bool = False
    web_car: str = ""  # the car for web searches; "" = read from the manual's page header
    setup_done: bool = False  # the first-run wizard was finished (roadmap Stage 13)
    ui_glass: bool = True  # Display
    ui_fade: bool = True
    perf_temp_limit: int = 85  # Settings → Performance: any GPU at this °C stops a stress test
    perf_cloud_cap: int = 200_000  # cloud tokens (in + out) one stress test may use
    perf_soak_minutes: int = 5
    log_level_app: str = "normal"  # Settings → Logs: off | errors | normal | detailed | everything
    log_level_models: str = "normal"
    logs_folder: str = ""  # "" = data_dir()/logs; changed only through /api/logs/location, which moves the logs
    logs_keep_sessions: int = 30  # keep the last N app runs …
    logs_keep_mb: int = 500  # … and at most this many MB of logs in all
    library_folder: str = ""  # the knowledge store (carlib.db + media); "" = data_dir()/library. Changed by Move.
    video_folder: str = ""  # video originals (may be on the NAS); "" = the library's media folder
    clip_lead_in_s: float = 3.0  # a video clip opens this many seconds before the moment it shows (owner: >= 3)
    pack_source_kind: str = ""  # the diagnostic pack's live link: "" (none) | folder | address | github
    pack_source: str = ""  # the decode repo's out\packs folder, an index.json URL, or owner/repo (release "latest")
    # Settings → Chat (owner, 2026-12-04)
    chat_mode_default: str = "auto"  # the answer mode a new chat starts in: auto | quick | thorough
    chat_max_tools: int = 0  # max tool calls per answer: 0 = the model's default (25 local, 50 cloud), 101 = no limit
    chat_max_minutes: int = 0  # max time per answer in minutes; 0 = no limit
    chat_image_budget: int = 4  # Stage 5: images a vision model keeps in view per answer (1-12)
    chat_auto_open: bool = True  # open the first page an answer cites in the diagram viewer
    chat_cards: str = "auto"  # step cards: auto (jobs and diagnoses) | always | ask (Make step cards button)
    chat_thinking_view: str = "compact"  # the live Thinking panel: compact | expanded | hidden
    chat_activity_view: str = "compact"  # the live tool activity: compact | expanded | hidden
    chat_footer: bool = True  # the numbers under each answer
    chats_folder: str = ""  # "" = data_dir()/chats; changed only through /api/chats/location, which moves the chats
    chat_keep_days: int = 0  # delete chats not opened for this many days (pinned ones are kept); 0 = keep all
    chat_text_size: str = "normal"  # small | normal | large
    chat_density: str = "roomy"  # roomy | compact
    chat_notify: bool = True  # when an answer took long and the app isn't in front: flash the taskbar
    chat_notify_sound: bool = True  # … and play a short chime
    chat_notify_after_s: int = 30
    monitor_items: list[str] = field(default_factory=lambda: list(MONITOR_DEFAULT))  # donuts in the monitor pill
    # Settings → Library → PDF parser (Docling): auto | vlm_2b | standard | legacy (PARSER_MODES)
    parser_mode: str = "auto"  # auto = Granite-Docling-v2-2B on a CUDA GPU, Docling Standard on CPU
    docling_ocr: str = "auto"  # Standard pipeline OCR: auto (scanned pages only) | on | off
    docling_model_status: str = ""  # "" (not tried) | ready | failed | unavailable: the 2B download at setup
    docling_model_error: str = ""


# v0.3 presets (roadmap Decision 7). need_gb: VRAM the preset needs across the ticked GPUs.
HTML_PRESETS = [
    {"id": "both", "name": "Large + small model, two GPUs", "consensus": False, "need_gb": 27,
     "desc": "Each card runs its own model, nothing is split, so both run at full speed.",
     "thorough": _Q4, "quick": "qwen3:8b-q8_0", "ctx": 32768, "kv": "f16", "swap": False,
     "gpus": "27B Q4 (18 GB) on card 1, 8B Q8 (9 GB) on card 2"},
    {"id": "swap", "name": "Swap models, two GPUs", "consensus": False, "need_gb": 34,
     "desc": "Only one model is in memory at a time. A diagnosis question loads the big 27B Q8. A quick "
             "lookup unloads it and loads the 27B Q4 instead. Each switch takes a few seconds, longer on "
             "a SATA drive.",
     "thorough": _Q8, "quick": _Q4, "ctx": 32768, "kv": "f16", "swap": True,
     "gpus": "Split over both cards, one model at a time"},
    {"id": "long", "name": "Long context, two GPUs", "consensus": False, "need_gb": 46,
     "desc": "Same 27B Q8 model, no small model. The freed memory lets it read about 4× more manual pages "
             "at once.",
     "thorough": _Q8, "quick": _Q8, "ctx": 131072, "kv": "q8_0", "swap": False,
     "gpus": "27B Q8 (30 GB) + 128k context, over both cards"},
    {"id": "card", "name": "One model, one GPU", "consensus": False, "need_gb": 22,
     "desc": "Smaller 27B for a single large GPU.",
     "thorough": _Q4, "quick": _Q4, "ctx": 32768, "kv": "f16", "swap": False, "gpus": "One card"},
    {"id": "xchk", "name": "Dual model consensus, two GPUs", "consensus": True, "need_gb": 40,
     "desc": "Two different models, one per card. Both research and answer, then debate any difference "
             "until they agree.",
     "thorough": _Q4, "quick": _Q4, "partner": "inkling-2-mini", "ctx": 32768, "kv": "f16", "swap": False,
     "gpus": "Qwen 27B Q4 (18 GB) on card 1, Inkling (16 GB) on card 2"},
]

PRESET_IDS = tuple(p["id"] for p in HTML_PRESETS)
PRESET_FIELDS = ("thorough_provider", "thorough_model", "thorough_think", "quick_provider", "quick_model",
                 "quick_think", "num_ctx", "kv_cache", "swapping", "check_mode", "check_model")
V2_PRESET_MAP = {"A": "both", "B": "swap", "C": "long"}  # v0.2 presets -> v0.3 preset cards (roadmap Stage 8)


def apply_html_preset(s: Settings, pid: str) -> Settings:
    """A v0.3 preset card: roles, context, KV cache, swapping and the two-model check, all at once.
    Swapping is only ever turned on by a preset (the user may need it off for a SATA drive)."""
    p = next((x for x in HTML_PRESETS if x["id"] == pid), None)
    if p is None:
        raise ValueError(f"unknown preset: {pid}")
    return replace(s, thorough_provider="local", thorough_model=p["thorough"], thorough_think=True,
                   quick_provider="local", quick_model=p["quick"], quick_think=False, num_ctx=p["ctx"],
                   kv_cache=p["kv"], swapping=s.swapping or p["swap"],
                   check_mode="consensus" if p["consensus"] else "off",
                   check_model=p.get("partner", s.check_model), preset=pid, roles_set=True)


def migrate_v2(raw: dict) -> dict:
    """v2 config dict -> v3: a v0.2 preset (A/B/C, recognised by its exact local roles) becomes the matching
    v0.3 preset card; anything else stays as it is and is shown as Custom."""
    out = dict(raw)
    out["config_version"] = 3
    roles = (out.get("thorough_provider", "local"), out.get("thorough_model"), out.get("quick_provider", "local"),
             out.get("quick_model"))
    for old, new in V2_PRESET_MAP.items():
        if out.get("roles_set") and roles == ("local", PRESETS[old][0], "local", PRESETS[old][1]):
            known = {f.name for f in fields(Settings)}
            v3 = apply_html_preset(Settings(**{k: v for k, v in out.items() if k in known}), new)
            out.update(asdict(v3))
            break
    else:
        out.setdefault("preset", "")
    return out


def role(s: Settings, name: str) -> tuple[str, str, bool]:
    """(provider, model, think) for a role name in ROLES."""
    return getattr(s, f"{name}_provider"), getattr(s, f"{name}_model"), getattr(s, f"{name}_think")


def apply_preset(s: Settings, name: str) -> Settings:
    thorough, quick = PRESETS[name]
    return replace(s, thorough_provider="local", thorough_model=thorough, thorough_think=True,
                   quick_provider="local", quick_model=quick, quick_think=False, roles_set=True)


def default_preset(total_vram_gb: float) -> str | None:
    """First-run preset card by total VRAM of the GPUs the engine may use (None: too small for any)."""
    if total_vram_gb >= 44:
        return "both"
    if total_vram_gb >= 22:
        return "card"
    return None


def default_roles(total_vram_gb: float) -> tuple[str, str]:
    """First-run (thorough, quick) models by total VRAM of the GPUs the engine may use."""
    pid = default_preset(total_vram_gb)
    if pid is None:
        return (DEFAULT_ENGINE_MODEL, DEFAULT_ENGINE_MODEL)
    p = next(x for x in HTML_PRESETS if x["id"] == pid)
    return (p["thorough"], p["quick"])


def migrate_v1(raw: dict) -> tuple[dict, str | None]:
    """v1 config dict -> (v2 dict, cloud provider id whose keyring key must move, or None)."""
    out = {k: v for k, v in raw.items() if k not in ("engine_model", "ollama_model", "cloud_model")}
    out["config_version"] = 2
    if out.get("num_ctx", 16384) == 16384:
        out["num_ctx"] = 32768
    provider = out.get("provider", "engine")
    move_key = None
    roles_provider, model = "local", ""
    if provider == "cloud":
        out["provider"] = "engine"
        cloud = str(raw.get("cloud_model") or "").strip()
        prefix, sep, rest = cloud.partition("/")
        if sep and prefix in CLOUD_IDS and rest:
            roles_provider, model, move_key = prefix, rest, prefix
        elif cloud and not sep:
            roles_provider, model, move_key = "openai", cloud, "openai"
    else:
        model = str(raw.get("ollama_model" if provider == "ollama" else "engine_model") or "")
        if model == DEFAULT_ENGINE_MODEL:
            model = ""
    if model:
        out.update(thorough_provider=roles_provider, thorough_model=model,
                   quick_provider=roles_provider, quick_model=model, roles_set=True)
    else:
        out.update(thorough_provider="local", quick_provider="local", roles_set=False)
    return out, move_key


THOROUGH_WORDS = ("why", "diagnos", "intermittent", "nois", "won't start", "wont start", "no start",
                  "misfir", "stall", "leak", "smell", "vibrat", "warning light", "check engine",
                  "fault", "symptom", "code", "light on", "lights on")
QUICK_WORDS = ("where is", "where's", "torque", "capacity", "spec", "part number", "fuse",
               "how much", "what size", "location", "gap", "pressure", "interval")
# Stems keep only a left boundary, so any ending matches (R23): diagnose, misfiring, vibration, stalling,
# leaking, smelly, noise/noisy/noises, intermittently, faulty.
ROUTE_STEMS = ("diagnos", "misfir", "vibrat", "stall", "leak", "smell", "nois", "intermittent", "fault")
OBD_CODE = re.compile(r"\b[PBCU][0-9A-F]{4}\b", re.I)


def _words_re(words: tuple[str, ...]) -> re.Pattern:
    """Whole words or phrases (ruling R18), each also matching its plural "s" ("specs", "codes"); a stem
    in ROUTE_STEMS needs only a word start. So "spec" isn't found in "inspect", nor "code" in "decoder"."""
    alts = "|".join(re.escape(w) + ("" if w in ROUTE_STEMS else r"s?\b") for w in words)
    return re.compile(rf"\b(?:{alts})", re.I)


THOROUGH_RE, QUICK_RE = _words_re(THOROUGH_WORDS), _words_re(QUICK_WORDS)


def route(question: str, mode: str) -> str:
    """Pick a role: explicit mode wins; auto = Thorough for fault codes/symptoms, Quick for lookups."""
    if mode in ROLES:
        return mode
    if OBD_CODE.search(question) or THOROUGH_RE.search(question):
        return "thorough"
    return "quick" if QUICK_RE.search(question) else "thorough"


def _config_path() -> Path:
    return data_dir() / "config.json"


def _move_cloud_key(provider: str) -> None:
    """Best effort: copy the v1 keyring key to the provider's user, then delete the old one."""
    try:
        key = keyring.get_password("SmolAgent", "cloud_api_key")
        if key:
            keyring.set_password("SmolAgent", f"{provider}_api_key", key)
            keyring.delete_password("SmolAgent", "cloud_api_key")
    except Exception:  # noqa: BLE001 - keyring backends raise assorted errors; migration must not fail
        pass


def load_settings() -> Settings:
    """Missing keys get defaults; a missing or corrupt file gives all defaults. v1 files migrate once."""
    try:
        raw = json.loads(_config_path().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config is not an object")
    except (OSError, ValueError):
        return Settings()
    ver = raw.get("config_version", 1)
    migrated = not isinstance(ver, int) or ver < CONFIG_VERSION  # a non-number version is treated as v1
    if migrated and (not isinstance(ver, int) or ver < 2):
        raw, move_key = migrate_v1(raw)
        if move_key:
            _move_cloud_key(move_key)
    if migrated:
        raw = migrate_v2(raw)
    known = {f.name for f in fields(Settings)}
    s = Settings(**{k: v for k, v in raw.items() if k in known})
    if migrated:
        with contextlib.suppress(OSError):  # best effort: a read-only folder must not stop the app
            save_settings(s)
    return s


def save_settings(s: Settings) -> None:
    _config_path().write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


# ===== LOGGING =====
# Telemetry (roadmap v0.4 Stage 1): two JSON Lines streams per app run, App and Models, each at its own level
# (Off · Errors · Normal · Detailed · Everything). One folder per run: <logs>/<yyyy-mm-dd_hh-mm-ss>/app.jsonl +
# models.jsonl. Keys and tokens are redacted before anything is written. Nothing here imports a heavy module;
# the Word, Excel and PDF writers are imported only when an export asks for them.
import logging  # noqa: E402
import traceback  # noqa: E402
from contextvars import ContextVar  # noqa: E402

LOG_LEVELS = ("off", "errors", "normal", "detailed", "everything")
LOG_LEVEL_NAMES = {"off": "Off", "errors": "Errors", "normal": "Normal", "detailed": "Detailed",
                   "everything": "Everything"}
LOG_EVENT_RANK = {"error": 1, "warning": 1, "info": 2, "detail": 3, "trace": 4}  # the setting that records it
LOG_EVENT_NAMES = {"error": "Error", "warning": "Warning", "info": "Info", "detail": "Detail", "trace": "Trace"}
LOG_STREAMS = ("app", "models")
LOG_STREAM_NAMES = {"app": "App", "models": "Models"}
LOG_SESSION_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d{1,3})?")
LOG_EXPORTS_DIR = "exports"
LOG_EXPORT_FORMATS = ("md", "pdf", "docx", "xlsx", "csv", "html", "txt", "jsonl")
LOG_EXPORT_NAMES = {"md": "Markdown", "pdf": "PDF", "docx": "Word", "xlsx": "Excel", "csv": "CSV", "html": "HTML",
                    "txt": "Text", "jsonl": "JSON Lines"}
LOG_TEXT_MAX = 200_000  # one string field, characters; longer text is cut with a marker
LOG_PREVIEW = 600  # reply and tool-result preview at Normal
LOG_VIEW_TAIL = 2000  # rows the viewer shows at most
LOG_POLL_PATHS = ("/api/state", "/api/gpu", "/api/perf/live", "/api/perf/status", "/api/events", "/api/chat",
                  "/api/logs/")  # polled by the UI: recorded at Everything only
REDACTED = "[redacted]"

# Shapes of keys and tokens. Saved keys are also redacted by value (Telemetry.add_secret), whatever their shape.
_SECRET_RES = (
    (re.compile(r"\bsk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_\-]{16,}"), REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), REDACTED),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), REDACTED),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), REDACTED),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/\-]{8,}=*"), r"\1 " + REDACTED),
    (re.compile(r"(?i)((?:api[_-]?key|x-api-key|x-goog-api-key|access[_-]?token|token|password|secret)"
                r"[\"']?\s*[:=]\s*[\"']?)[^\s\"'&,}]{6,}"), r"\1" + REDACTED),
    (re.compile(r"(?i)([?&](?:t|key|token|api_key|apikey|access_token|sig)=)[^&\s\"'#]+"), r"\1" + REDACTED),
)
_SECRET_FIELD = re.compile(r"(?i)^(?:.*[_\-])?(?:api[_\-]?key|apikey|authorization|token|secret|password|passwd|"
                           r"cookie|credentials?)$")
_DATA_URL = re.compile(r"data:(image/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=]{64,})")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_log_ctx: ContextVar[dict] = ContextVar("smolagent_log_ctx", default={})


def redact_text(text: str, secrets_: tuple[str, ...] = ()) -> str:
    for s in secrets_:
        if s and s in text:
            text = text.replace(s, REDACTED)
    for rx, rep in _SECRET_RES:
        text = rx.sub(rep, text)
    return _DATA_URL.sub(lambda m: f"[{m.group(1)} {len(m.group(2)) * 3 // 4 // 1024} KB]", text)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"…[{len(text) - limit:,} more characters]"


def log_clean(v, secrets_: tuple[str, ...] = (), limit: int = LOG_TEXT_MAX, _depth: int = 0):
    """A JSON-safe, redacted copy of `v`: secrets out, images as a short description, long text cut."""
    if _depth > 12:
        return "…"
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return _cut(redact_text(v, secrets_), limit)
    if isinstance(v, (bytes, bytearray)):
        return f"[{len(v):,} bytes]"
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        out = {}
        for k, x in list(v.items())[:500]:
            k = str(k)
            out[k] = REDACTED if (_SECRET_FIELD.match(k) and isinstance(x, str) and x) else \
                log_clean(x, secrets_, limit, _depth + 1)
        return out
    if isinstance(v, (list, tuple, set)):
        items = list(v)
        out = [log_clean(x, secrets_, limit, _depth + 1) for x in items[:1000]]
        if len(items) > 1000:
            out.append(f"…[{len(items) - 1000:,} more items]")
        return out
    size = getattr(v, "size", None)
    if hasattr(v, "mode") and isinstance(size, tuple) and len(size) == 2:  # a PIL image
        return f"[image {size[0]}×{size[1]}]"
    if hasattr(v, "model_dump"):
        with contextlib.suppress(Exception):
            return log_clean(v.model_dump(), secrets_, limit, _depth + 1)
    if hasattr(v, "__dataclass_fields__"):
        with contextlib.suppress(Exception):
            return log_clean(asdict(v), secrets_, limit, _depth + 1)
    return _cut(redact_text(repr(v), secrets_), limit)


def logs_default_root() -> Path:
    return data_dir() / "logs"


def log_session_name(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")


def _dir_bytes(p: Path) -> int:
    total = 0
    for f in p.rglob("*"):
        with contextlib.suppress(OSError):
            if f.is_file():
                total += f.stat().st_size
    return total


class Telemetry:
    """The App and Models logs of this app run. Inactive (writes nothing) until start(); everything calls it
    through the module-level TELEMETRY. Thread-safe; every line is flushed as it is written."""

    def __init__(self) -> None:
        self.root: Path | None = None
        self.session: str | None = None
        self.levels = {"app": "normal", "models": "normal"}
        self.keep_sessions, self.keep_mb = 30, 500
        self._files: dict[str, object] = {}
        self._lock = threading.RLock()
        self._secrets: set[str] = set()
        self._seq = 0
        self._counts: dict[tuple[str, int], int] = {}  # (path, size) -> line count, for the session list

    # ---- set-up ----
    def start(self, root: Path | None = None, s: "Settings | None" = None, now: datetime | None = None) -> Path:
        """Open a new session folder under `root` (default: the Save location setting) and apply retention."""
        with self._lock:
            self.close()
            if s is not None:
                self.configure(s, retention=False)
            base = Path(root) if root is not None else (Path(s.logs_folder) if s and s.logs_folder else
                                                        logs_default_root())
            base.mkdir(parents=True, exist_ok=True)
            name = log_session_name(now)
            folder, n = base / name, 1
            while folder.exists():
                n += 1
                folder = base / f"{name}-{n}"
            folder.mkdir()
            self.root, self.session = base, folder.name
            for st in LOG_STREAMS:
                self._files[st] = open(folder / f"{st}.jsonl", "a", encoding="utf-8", newline="\n")
            self.app("session", "Session started", folder=str(folder), python=sys.version.split()[0],
                     platform=sys.platform, frozen=bool(getattr(sys, "frozen", False)), pid=os.getpid(),
                     levels=dict(self.levels))
            self.apply_retention()
            return folder

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                with contextlib.suppress(Exception):
                    f.close()
            self._files = {}

    def stop(self) -> None:
        with self._lock:
            if self.session:
                self.app("session", "Session ended")
            self.close()
            self.session = None

    @property
    def active(self) -> bool:
        return bool(self._files)

    def folder(self) -> Path | None:
        return self.root / self.session if self.root and self.session else None

    def configure(self, s: "Settings", retention: bool = True) -> None:
        with self._lock:
            old = dict(self.levels)
            self.levels = {"app": s.log_level_app, "models": s.log_level_models}
            self.keep_sessions, self.keep_mb = s.logs_keep_sessions, s.logs_keep_mb
            if self.active and old != self.levels:
                self.app("settings", "Log levels changed", levels=dict(self.levels), was=old)
        if retention and self.active:
            self.apply_retention()

    def add_secret(self, value: str | None) -> None:
        """A key or token that must never reach a file (saved keys, the UI token)."""
        if value and len(value) >= 6:
            self._secrets.add(value)

    # ---- writing ----
    def on(self, stream: str, lvl: str = "info") -> bool:
        """True when `stream` records events of level `lvl` (cheap: call it before building a big payload)."""
        return self.active and LOG_EVENT_RANK[lvl] <= LOG_LEVELS.index(self.levels.get(stream, "off"))

    def emit(self, stream: str, lvl: str, cat: str, msg: str, data: dict | None = None) -> dict | None:
        if not self.on(stream, lvl):
            return None
        secrets_ = tuple(sorted(self._secrets, key=len, reverse=True))
        now = time.time()
        ctx = _log_ctx.get()
        rec = {"t": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"), "ts": round(now, 3),
               "stream": stream, "lvl": lvl, "cat": cat, "msg": _cut(redact_text(str(msg), secrets_), 4000)}
        payload = {**ctx, **(data or {})}
        if ctx.get("private"):  # a private chat: timings and counts only, never what was asked or answered
            payload = {k: v for k, v in payload.items() if k in PRIVATE_LOG_KEYS}
            rec["msg"] = re.sub(r'"[^"]*"', '"…"', rec["msg"])
        if payload:
            rec["data"] = log_clean(payload, secrets_)
        with self._lock:
            f = self._files.get(stream)
            if f is None:
                return None
            self._seq += 1
            rec["seq"] = self._seq
            try:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
            except (OSError, ValueError):  # a full disk or a closed file must never stop the app
                return None
        return rec

    def app(self, cat: str, msg: str, lvl: str = "info", **data) -> dict | None:
        return self.emit("app", lvl, cat, msg, data)

    def model(self, cat: str, msg: str, lvl: str = "info", **data) -> dict | None:
        return self.emit("models", lvl, cat, msg, data)

    def error(self, cat: str, msg: str, exc: BaseException | None = None, stream: str = "app", **data) -> None:
        if exc is not None and self.on(stream, "error"):
            data["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.emit(stream, "error", cat, msg, data)

    def warning(self, cat: str, msg: str, **data) -> None:
        self.emit("app", "warning", cat, msg, data)

    @contextlib.contextmanager
    def context(self, **fields_) -> Iterator[None]:
        """Fields added to every record written in this block on this thread (chat id, purpose, role)."""
        token = _log_ctx.set({**_log_ctx.get(), **{k: v for k, v in fields_.items() if v is not None}})
        try:
            yield
        finally:
            _log_ctx.reset(token)

    # ---- sessions on disk ----
    def base_dir(self, s: "Settings | None" = None) -> Path:
        if self.root is not None:
            return self.root
        return Path(s.logs_folder) if s and s.logs_folder else logs_default_root()

    def sessions(self, s: "Settings | None" = None) -> list[dict]:
        base = self.base_dir(s)
        out = []
        if not base.is_dir():
            return out
        for d in base.iterdir():
            if not (d.is_dir() and LOG_SESSION_RE.fullmatch(d.name)):
                continue
            row = {"id": d.name, "current": d.name == self.session, "bytes": 0}
            for st in LOG_STREAMS:
                f = d / f"{st}.jsonl"
                size = f.stat().st_size if f.is_file() else 0
                row["bytes"] += size
                row[f"{st}_lines"] = self._lines(f, size)
            out.append(row)
        out.sort(key=lambda r: r["id"], reverse=True)
        return out

    def _lines(self, f: Path, size: int) -> int:
        if not size:
            return 0
        key = (str(f), size)
        if key not in self._counts:
            n = 0
            with contextlib.suppress(OSError), open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    n += chunk.count(b"\n")
            if len(self._counts) > 2000:
                self._counts.clear()
            self._counts[key] = n
        return self._counts[key]

    def session_dir(self, sid: str, s: "Settings | None" = None) -> Path | None:
        """The folder of session `sid`, or None (never a path outside the logs folder)."""
        if not isinstance(sid, str) or not LOG_SESSION_RE.fullmatch(sid):
            return None
        d = self.base_dir(s) / sid
        return d if d.is_dir() else None

    def apply_retention(self) -> list[str]:
        """Delete the oldest sessions beyond the last N, then beyond N MB in all. Never the current one."""
        removed: list[str] = []
        rows = self.sessions()  # newest first
        total = 0
        for i, r in enumerate(rows):
            total += r["bytes"]
            if r["current"]:
                continue
            if i >= self.keep_sessions or total > self.keep_mb * 1024 * 1024:
                with contextlib.suppress(OSError):
                    shutil.rmtree(self.base_dir() / r["id"])
                    removed.append(r["id"])
                    total -= r["bytes"]
        if removed:
            self.app("logs", f"Removed {len(removed)} old log session(s)", sessions=removed)
        return removed

    def clear_old(self) -> dict:
        """Delete every session except this run's."""
        removed, freed = [], 0
        for r in self.sessions():
            if r["current"]:
                continue
            try:
                shutil.rmtree(self.base_dir() / r["id"])
            except OSError:
                continue
            removed.append(r["id"])
            freed += r["bytes"]
        self.app("logs", f"Cleared {len(removed)} old log session(s)", freed_bytes=freed)
        return {"removed": len(removed), "freed_bytes": freed}

    def move(self, new_root: Path) -> Path:
        """Move every session folder (and exports) to `new_root` and carry on writing there. On any failure
        everything moved so far goes back and the error is raised; the logs stay where they were."""
        new = Path(new_root).expanduser()
        if not new.is_absolute():
            raise ValueError("Pick a full folder path, like C:\\Logs.")
        new = new.resolve()
        with self._lock:
            old = self.base_dir().resolve()
            if new == old:
                return new
            if old in new.parents and new.relative_to(old).parts[0] in (
                    [r["id"] for r in self.sessions()] + [LOG_EXPORTS_DIR]):
                raise ValueError("The new folder can't be inside a log session.")
            new.mkdir(parents=True, exist_ok=True)
            probe = new / ".smolagent-write-test"
            try:
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            except OSError as e:
                raise ValueError(f"Can't write to {new}: {_one_line(e)}") from e
            names = [r["id"] for r in self.sessions()] + ([LOG_EXPORTS_DIR] if (old / LOG_EXPORTS_DIR).is_dir() else [])
            current = self.session
            names.sort(key=lambda n: n == current)  # this run's folder last: its files are reopened after
            was_active = self.active
            self.close()
            moved: list[tuple[Path, Path]] = []
            try:
                for name in names:
                    src, dst = old / name, new / name
                    if dst.exists():
                        if name == LOG_EXPORTS_DIR:
                            dst.mkdir(exist_ok=True)
                            for f in src.iterdir():
                                target = dst / f.name
                                if target.exists():
                                    target = dst / f"{f.stem}-moved{f.suffix}"
                                shutil.move(str(f), str(target))
                                moved.append((target, f))
                            with contextlib.suppress(OSError):
                                src.rmdir()
                            continue
                        n = 2
                        while (new / f"{name}-{n}").exists() and n < 999:
                            n += 1
                        dst = new / f"{name}-{n}"
                    shutil.move(str(src), str(dst))
                    moved.append((dst, src))
                    if name == current:
                        current = dst.name
            except OSError as e:
                for dst, src in reversed(moved):
                    with contextlib.suppress(OSError):
                        src.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(dst), str(src))
                if was_active and self.session:
                    self._reopen(old / self.session)
                raise ValueError(f"Couldn't move the logs: {_one_line(e)}. They are still in {old}.") from e
            self.root, self.session = new, current
            if was_active and current:
                self._reopen(new / current)
            self.app("logs", "Logs moved", src=str(old), dst=str(new), sessions=len(names))
            return new

    def _reopen(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for st in LOG_STREAMS:
            self._files[st] = open(folder / f"{st}.jsonl", "a", encoding="utf-8", newline="\n")


TELEMETRY = Telemetry()


# ---- reading and exporting ----
def read_log_rows(folder: Path, streams: tuple[str, ...] = LOG_STREAMS, level: str = "everything",
                  query: str = "", offsets: dict[str, int] | None = None) -> tuple[list[dict], dict[str, int]]:
    """Rows of one session, both streams merged by time, filtered by level (events that level records) and by
    a case-insensitive search over message, category and details. `offsets` (bytes per stream, from a previous
    call) reads only what was added since: the live tail. Returns (rows, new offsets)."""
    rank = LOG_LEVELS.index(level) if level in LOG_LEVELS else len(LOG_LEVELS) - 1
    q = query.strip().lower()
    rows: list[dict] = []
    new_offsets: dict[str, int] = {}
    for st in LOG_STREAMS:
        f = folder / f"{st}.jsonl"
        start = (offsets or {}).get(st, 0)
        if st not in streams or not f.is_file():
            new_offsets[st] = start
            continue
        with open(f, "rb") as fh:
            size = fh.seek(0, 2)
            if start > size:  # the file was replaced: read it again from the start
                start = 0
            fh.seek(start)
            data = fh.read()
        end = data.rfind(b"\n") + 1  # a half-written last line waits for the next read
        new_offsets[st] = start + end
        for line in data[:end].splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or LOG_EVENT_RANK.get(r.get("lvl"), 4) > rank:
                continue
            if q and q not in (f"{r.get('msg', '')} {r.get('cat', '')} "
                               f"{json.dumps(r.get('data', ''), ensure_ascii=False)}").lower():
                continue
            r.setdefault("stream", st)
            rows.append(r)
    rows.sort(key=lambda r: (r.get("ts", 0), r.get("seq", 0)))
    return rows, new_offsets


def _row_details(r: dict) -> str:
    """The details of one event as readable text: one line per field; tracebacks, prompts and replies as the
    multi-line text they are."""
    d = r.get("data")
    if not d:
        return ""
    if not isinstance(d, dict):
        return json.dumps(d, ensure_ascii=False, indent=1)
    out = []
    for k, v in d.items():
        if isinstance(v, str) and "\n" in v:
            out.append(f"{k}:")
            out.extend("  " + ln for ln in v.rstrip("\n").splitlines())
        elif isinstance(v, (dict, list)):
            out.append(f"{k}: " + json.dumps(v, ensure_ascii=False, indent=1))
        else:
            out.append(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}")
    return "\n".join(out)


def _row_cells(r: dict) -> list[str]:
    return [str(r.get("t", "")).replace("T", " "), LOG_STREAM_NAMES.get(r.get("stream"), r.get("stream", "")),
            LOG_EVENT_NAMES.get(r.get("lvl"), r.get("lvl", "")), str(r.get("cat", "")), str(r.get("msg", ""))]


LOG_EXPORT_COLUMNS = ("Time", "Stream", "Level", "Category", "Message", "Details")


def _filter_text(meta: dict) -> str:
    parts = [f"Session {meta.get('session', '')}", f"Streams: {meta.get('streams', 'App + Models')}",
             f"Level: {meta.get('level', 'Everything')}"]
    if meta.get("query"):
        parts.append(f"Search: \"{meta['query']}\"")
    parts.append(f"{meta.get('rows', 0):,} events")
    return " · ".join(parts)


def export_log(rows: list[dict], fmt: str, meta: dict) -> bytes:
    """One export of `rows` in a D6 format: md, pdf, docx, xlsx, csv, html, txt or jsonl."""
    meta = {**meta, "rows": len(rows)}
    title = f"SmolAgent log {meta.get('session', '')}"
    if fmt == "jsonl":
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    if fmt == "csv":
        import csv

        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(LOG_EXPORT_COLUMNS)
        for r in rows:
            w.writerow(_row_cells(r) + [json.dumps(r["data"], ensure_ascii=False) if r.get("data") else ""])
        return ("\ufeff" + buf.getvalue()).encode("utf-8")  # BOM: Excel opens it as UTF-8
    if fmt == "txt":
        out = [title, _filter_text(meta), ""]
        for r in rows:
            c = _row_cells(r)
            out.append(f"{c[0]}  {c[1]:<6}  {c[2]:<7}  {c[3]:<10}  {c[4]}")
            det = _row_details(r)
            if det:
                out.extend("    " + ln for ln in det.splitlines())
        return ("\n".join(out) + "\n").encode("utf-8")
    if fmt == "md":
        def cell(t: str) -> str:
            return t.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")
        out = [f"# {title}", "", _filter_text(meta), "", "| " + " | ".join(LOG_EXPORT_COLUMNS) + " |",
               "|" + "---|" * len(LOG_EXPORT_COLUMNS)]
        for r in rows:
            det = json.dumps(r["data"], ensure_ascii=False) if r.get("data") else ""
            out.append("| " + " | ".join(cell(x) for x in _row_cells(r) + [det]) + " |")
        return ("\n".join(out) + "\n").encode("utf-8")
    if fmt in ("html", "pdf"):
        return _export_html(rows, title, meta) if fmt == "html" else _export_pdf(rows, title, meta)
    if fmt == "docx":
        return _export_docx(rows, title, meta)
    if fmt == "xlsx":
        return _export_xlsx(rows, title, meta)
    raise ValueError(f"unknown export format: {fmt}")


def _lh(v) -> str:
    return str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


PRIVATE_LOG_KEYS = frozenset({"chat", "purpose", "private", "role", "member", "model", "provider", "adapter", "seconds",
                               "tokens_in", "tokens_out", "ttft_s", "gen_tps", "prompt_tps", "load_s", "total_s",
                               "ok", "tool", "requests", "tool_calls_n", "mode", "think", "num_ctx", "status"})


def _export_html(rows: list[dict], title: str, meta: dict) -> bytes:
    body = []
    for r in rows:
        c = _row_cells(r)
        det = _row_details(r)
        body.append(f'<tr class="{_lh(r.get("lvl", ""))}"><td>{_lh(c[0])}</td><td>{_lh(c[1])}</td><td>{_lh(c[2])}</td>'
                    f'<td>{_lh(c[3])}</td><td>{_lh(c[4])}'
                    + (f"<details><summary>Details</summary><pre>{_lh(det)}</pre></details>" if det else "")
                    + "</td></tr>")
    return (f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{_lh(title)}</title><style>
body{{font:13px/1.45 system-ui,sans-serif;margin:24px;color:#1d1f23}}h1{{font-size:18px}}p.m{{color:#5b616b}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #e3e5e8;padding:4px 8px;text-align:left;
vertical-align:top}}th{{background:#f4f5f7;position:sticky;top:0}}td:first-child{{white-space:nowrap;
font-variant-numeric:tabular-nums}}tr.error td,tr.warning td{{background:#fff4f2}}
pre{{white-space:pre-wrap;word-break:break-word;font:12px ui-monospace,Consolas,monospace;margin:4px 0}}
</style></head><body><h1>{_lh(title)}</h1><p class="m">{_lh(_filter_text(meta))}</p><table><thead><tr>
{''.join(f'<th>{c}</th>' for c in LOG_EXPORT_COLUMNS[:5])}</tr></thead><tbody>{''.join(body)}</tbody></table>
</body></html>""").encode("utf-8")


def _export_pdf(rows: list[dict], title: str, meta: dict) -> bytes:
    import pymupdf as fitz  # already a dependency

    parts = [f"<h1>{_lh(title)}</h1><p class='m'>{_lh(_filter_text(meta))}</p>"]
    for r in rows:
        c = _row_cells(r)
        det = _row_details(r)
        color = "#b42318" if r.get("lvl") in ("error", "warning") else "#1d1f23"
        parts.append(f"<p style='color:{color}'><b>{_lh(c[0])}</b> · {_lh(c[1])} · {_lh(c[2])} · {_lh(c[3])}<br>"
                     f"{_lh(c[4])}</p>" + (f"<pre>{_lh(det)}</pre>" if det else ""))
    css = ("body{font-family:sans-serif;font-size:8pt}h1{font-size:13pt}p{margin:0 0 3pt 0}"
           "p.m{color:#5b616b;margin-bottom:8pt}pre{font-family:monospace;font-size:7pt;margin:0 0 5pt 12pt}")
    story = fitz.Story(html="".join(parts), user_css=css)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    page = fitz.paper_rect("a4-l")
    where = page + (36, 36, -36, -36)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def _export_docx(rows: list[dict], title: str, meta: dict) -> bytes:
    import docx
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt

    d = docx.Document()
    sec = d.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Pt(36))
    d.add_heading(title, level=1)
    d.add_paragraph(_filter_text(meta))
    t = d.add_table(rows=1, cols=len(LOG_EXPORT_COLUMNS))
    t.style = "Table Grid"
    for i, name in enumerate(LOG_EXPORT_COLUMNS):
        t.rows[0].cells[i].text = name
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(_row_cells(r) + [_row_details(r)]):
            cells[i].text = _CTRL.sub("", v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7.5)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _export_xlsx(rows: list[dict], title: str, meta: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Log"
    ws.append(list(LOG_EXPORT_COLUMNS))
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        cells = _row_cells(r)
        try:
            when = datetime.fromisoformat(str(r.get("t")))
        except ValueError:
            when = cells[0]
        det = json.dumps(r["data"], ensure_ascii=False) if r.get("data") else ""
        ws.append([when] + [_cut(_CTRL.sub("", x), 32000) for x in cells[1:] + [det]])
    for row in ws.iter_rows(min_row=2, max_col=1):
        for c in row:
            c.number_format = "yyyy-mm-dd hh:mm:ss.000"
    for col, width in zip("ABCDEF", (23, 9, 9, 14, 80, 80)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=6):
        for c in row:
            c.alignment = Alignment(wrap_text=False, vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    info = wb.create_sheet("About")
    info.append([title])
    info.append([_filter_text(meta)])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class _TelemetryHandler(logging.Handler):
    """Python logging into the App log: warnings and errors from any library; the app's own loggers
    (smolagent.*) at every level."""

    MAP = {logging.CRITICAL: "error", logging.ERROR: "error", logging.WARNING: "warning", logging.INFO: "detail",
           logging.DEBUG: "trace"}

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or record.name == "smolagent" or \
            record.name.startswith("smolagent.")

    def emit(self, record: logging.LogRecord) -> None:
        try:
            lvl = self.MAP.get(record.levelno, "trace" if record.levelno < logging.INFO else "warning")
            if not TELEMETRY.on("app", lvl):
                return
            data = {"logger": record.name}
            if record.exc_info and record.exc_info[1] is not None:
                data["traceback"] = "".join(traceback.format_exception(*record.exc_info))
            TELEMETRY.emit("app", lvl, "python", record.getMessage(), data)
        except Exception:  # noqa: BLE001 - logging must never raise
            pass


_LOG_HOOKED = False


def install_log_hooks() -> None:
    """Python logging, uncaught exceptions (main and worker threads) into the App log. Once per process."""
    global _LOG_HOOKED
    if _LOG_HOOKED:
        return
    _LOG_HOOKED = True
    h = _TelemetryHandler(level=logging.DEBUG)
    logging.getLogger().addHandler(h)
    logging.getLogger("smolagent").setLevel(logging.DEBUG)
    old_hook, old_thread_hook = sys.excepthook, threading.excepthook

    def hook(et, ev, tb):
        with contextlib.suppress(Exception):
            if not issubclass(et, KeyboardInterrupt):
                TELEMETRY.error("crash", f"Uncaught {et.__name__}: {ev}", ev)
        old_hook(et, ev, tb)

    def thread_hook(a):
        with contextlib.suppress(Exception):
            name = a.thread.name if a.thread else "?"
            TELEMETRY.error("crash", f"Uncaught {a.exc_type.__name__} in thread {name}: {a.exc_value}", a.exc_value)
        old_thread_hook(a)

    sys.excepthook = hook
    threading.excepthook = thread_hook


# ===== INGEST =====

OCR_MIN_TEXT_CHARS = 50
OCR_MIN_IMAGE_COVER = 0.10  # OCR a page when its images cover at least this share of it (ruling R12)
OCR_DPI = 200


class IngestError(Exception):
    pass


@dataclass
class Page:
    file: str
    page: int  # 1-based
    text: str
    diagram_text: str
    has_images: bool


@dataclass
class Chunk:
    file: str
    page: int
    chunk_idx: int
    kind: str  # "text" | "diagram" | "table" | "figure" (the last two come from Docling)
    text: str
    meta: dict | None = None  # Docling: type, bbox, parser, heading_path, caption (stored in chunks.meta_json)


_ocr_engine = None


def ocr_png(png: bytes) -> list[str]:
    """OCR a PNG and return its text lines (RapidOCR, loaded lazily)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(png)
    return [item[1] for item in result or [] if item[1].strip()]


def _norm(s: str) -> str:
    return "".join(s.upper().split())


def _image_cover(page) -> float:
    """Share of the page covered by embedded images (bbox areas clipped to the page, summed, max 1).
    A header logo covers ~1%; a wiring diagram usually a large part of the page."""
    import pymupdf as fitz

    area = abs(page.rect)
    if not area:
        return 0.0
    covered = sum(abs(fitz.Rect(info["bbox"]) & page.rect) for info in page.get_image_info())
    return min(1.0, covered / area)


def extract_pages(pdf_path: Path, rel_name: str, ocr: Callable[[bytes], list[str]] = ocr_png,
                  on_page: Callable[[int, int], None] | None = None) -> Iterator[Page]:
    """Yield each page's text (+ OCR diagram text). on_page(done, pages) is called once the file is
    open (done=0) and after each page is read."""
    import pymupdf as fitz

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise IngestError(f"cannot open {rel_name}: {e}") from e
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise IngestError(f"{rel_name} is encrypted")
        n = doc.page_count
        if on_page:
            on_page(0, n)
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            has_images = bool(page.get_images())
            diagram_text = ""
            if len(text) < OCR_MIN_TEXT_CHARS or (has_images and _image_cover(page) >= OCR_MIN_IMAGE_COVER):
                png = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
                layer = _norm(text)
                lines = [ln for ln in ocr(png) if _norm(ln) and _norm(ln) not in layer]
                diagram_text = "\n".join(lines)
            if on_page:
                on_page(i + 1, n)
            yield Page(rel_name, i + 1, text, diagram_text, has_images)


def _split(text: str, size: int, overlap: int) -> list[str]:
    parts, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo = start + overlap  # a cut at or before this would stall progress
            cut = max(text.rfind("\n", lo + 1, end), text.rfind(". ", lo, end - 1) + 1)
            if cut > lo:
                end = cut + 1 if text[cut] == "\n" else cut
        parts.append(text[start:end])
        if end >= n:
            break
        start = end - overlap
    return parts


def chunk_page(p: Page, size: int = 1000, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for kind, text in (("text", p.text), ("diagram", p.diagram_text)):
        for part in _split(text, size, overlap):
            if part.strip():
                chunks.append(Chunk(p.file, p.page, len(chunks), kind, part))
    return chunks


def make_sample_pdf(path: Path) -> None:
    """Two-page sample: a text page, and a page holding only an embedded diagram image."""
    import pymupdf as fitz
    from PIL import Image, ImageDraw, ImageFont

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        fitz.Rect(72, 72, 520, 200),
        "To remove the brake caliper, loosen the two caliper guide bolts "
        "and lift the caliper off the rotor.",
        fontsize=12,
    )
    img = Image.new("RGB", (700, 260), "white")
    font = ImageFont.load_default(size=48)
    draw = ImageDraw.Draw(img)
    draw.text((30, 30), "RELAY 167", fill="black", font=font)
    draw.text((30, 140), "FUSE SB12", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    p2 = doc.new_page()
    p2.insert_image(fitz.Rect(72, 72, 522, 239), stream=buf.getvalue())
    doc.save(path)
    doc.close()


# ===== DOCLING =====
# Docling (IBM, MIT licence) is the document-understanding layer: it reads a manual's layout, tables, figures, captions
# and headings, so a chunk knows whether it is a table, which page box it came from and which section it sits in.
# It runs fully on this PC: models live in data_dir()/models/docling and every converter is built with
# artifacts_path pointing there, so Docling raises instead of downloading anything at index time.
#
# Verified against docling 2.158.0 (docling-core 2.110.0):
# * The 2B model is the VLM preset "granite_docling_v2_2b" (Hugging Face repo ibm-granite/granite-docling-v2-2b).
#   Docling's own VLM default is the smaller "granite_docling_v2_500m"; SmolAgent always asks for the 2B explicitly.
# * docling.utils.model_downloader.download_models() has no vlm_model= argument: the 2B is selected with
#   with_granite_docling_v2_2b=True. It lands in <output_dir>/ibm-granite--granite-docling-v2-2b.
# * The CLI equivalent is `docling-tools models download granite_docling_v2_2b -o <dir>` (a positional model name).
# * VlmConvertOptions.from_preset(), VlmPipelineOptions and docling.pipeline.vlm_pipeline.VlmPipeline are as in the
#   Docling docs; the 2B runs on Transformers >= 5.23 in bfloat16.
# The page renders, figure crops, legends and the catalogue stay on PyMuPDF: Docling only replaces the text chunks.

DOCLING_VLM_PRESET = "granite_docling_v2_2b"
DOCLING_VLM_REPO = "ibm-granite/granite-docling-v2-2b"
DOCLING_VLM_EST_BYTES = 4_700_000_000  # ~2.2B parameters in bf16 plus the processor files (progress estimate only)
DOCLING_CHUNKER_VERSION = 1  # bump when docling_to_chunks() changes what it emits: the parse cache is keyed by it
PARSER_MODES = ("auto", "vlm_2b", "standard", "legacy")
PARSER_LABELS = {"auto": "Auto (recommended)", "vlm_2b": "Docling VLM 2B (GPU preferred)",
                 "standard": "Docling Standard (CPU-friendly)", "legacy": "Legacy parser"}
PARSER_IDS = {"vlm_2b": "docling_vlm_2b", "standard": "docling_standard", "legacy": "legacy"}
DOCLING_SETUP_ITEM = "docling-2b"  # the wizard's download row for Granite-Docling-v2-2B
DOCLING_OCR_MODES = ("auto", "on", "off")  # Standard pipeline OCR: auto = only when the PDF has image-only pages
CHUNK_KINDS = ("text", "diagram", "table", "figure")  # what a manual's chunks can be


class DoclingUnavailable(IngestError):
    """Docling (or the model a mode needs) isn't installed here."""


def docling_models_dir() -> Path:
    """Where SmolAgent keeps Docling's models: $SMOLAGENT_DOCLING_MODELS, else data_dir()/models/docling."""
    env = os.environ.get("SMOLAGENT_DOCLING_MODELS")
    return Path(env) if env else data_dir() / "models" / "docling"


@functools.lru_cache(maxsize=1)
def docling_available() -> bool:
    """True when the docling package can be imported (it isn't bundled in the PyInstaller build)."""
    import importlib.util

    try:
        return importlib.util.find_spec("docling") is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def cuda_available() -> bool:
    """True when PyTorch is installed with CUDA and sees a GPU. Never raises (no torch = False). Cached: importing
    torch takes seconds and the answer can't change while the app runs."""
    import importlib.util

    try:
        if importlib.util.find_spec("torch") is None:
            return False
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def choose_docling_mode(config_mode: str = "auto", cuda: bool | None = None, available: bool | None = None) -> str:
    """The parser to run: an explicit setting wins; Auto picks the 2B VLM on a CUDA GPU and the Standard pipeline on
    CPU. Without Docling installed every Docling mode resolves to the legacy parser."""
    mode = config_mode if config_mode in PARSER_MODES else "auto"
    if mode == "legacy":
        return "legacy"
    if not (docling_available() if available is None else available):
        return "legacy"
    if mode != "auto":
        return mode
    return "vlm_2b" if (cuda_available() if cuda is None else cuda) else "standard"


def docling_model_path(models_dir: Path | None = None) -> Path:
    return Path(models_dir or docling_models_dir()) / DOCLING_VLM_REPO.replace("/", "--")


def docling_model_present(models_dir: Path | None = None) -> bool:
    """The 2B model's folder holds its config and weights (a half-finished download has no weights yet)."""
    p = docling_model_path(models_dir)
    return (p / "config.json").is_file() and any(p.glob("*.safetensors"))


def docling_standard_ready(models_dir: Path | None = None) -> bool:
    """The Standard pipeline's layout model is in SmolAgent's models folder (download_models() fetches it, with
    TableFormer and the OCR models, before the 2B). Without it Docling would go online, so SmolAgent doesn't run it."""
    d = Path(models_dir or docling_models_dir())
    try:
        return any(p.is_dir() and "layout" in p.name.lower() for p in d.iterdir())
    except OSError:
        return False


def ensure_docling_models(progress_callback: Callable[[int, str], None] | None = None,
                          output_dir: Path | None = None, force: bool = False,
                          downloader: Callable[..., Any] | None = None) -> dict:
    """Download Granite-Docling-v2-2B (and the Standard pipeline's layout, table and OCR models) if they aren't here.
    Returns {"status": "present" | "downloaded" | "failed" | "unavailable", "path": ..., "error": ...}. Never raises:
    a failed download only means indexing uses the Standard pipeline. progress_callback(pct, text) is called while it
    runs (pct is estimated from the bytes on disk, since Docling's downloader has no progress hook)."""
    with _docling_download_lock:  # startup, the wizard and a re-index may all ask at once: one download
        return _ensure_docling_models(progress_callback, output_dir, force, downloader)


_docling_download_lock = threading.Lock()


def _ensure_docling_models(progress_callback, output_dir, force, downloader) -> dict:
    out = Path(output_dir or docling_models_dir())
    path = docling_model_path(out)
    say = progress_callback or (lambda pct, text: None)
    if not force and docling_model_present(out):
        say(100, "Docling model (2B) already downloaded")
        return {"status": "present", "path": str(path), "error": None}
    if downloader is None:
        if not docling_available():
            return {"status": "unavailable", "path": str(path),
                    "error": "Docling isn't installed in this build; the legacy parser is used."}
        try:
            from docling.utils.model_downloader import download_models as downloader
        except Exception as e:
            return {"status": "failed", "path": str(path), "error": f"Docling's downloader can't load: {_one_line(e)}"}
    out.mkdir(parents=True, exist_ok=True)
    say(0, "Downloading Docling document-understanding model (2B)")
    TELEMETRY.app("docling", f"Downloading {DOCLING_VLM_REPO} to {out}")
    done = threading.Event()

    def watch() -> None:  # progress from the bytes written so far
        while not done.wait(1.0):
            pct = min(99, int(_dir_bytes(path) * 100 / DOCLING_VLM_EST_BYTES)) if path.exists() else 0
            say(pct, "Downloading Docling document-understanding model (2B)")

    watcher = threading.Thread(target=watch, name="docling-download-progress", daemon=True)
    watcher.start()
    try:
        downloader(output_dir=out, force=force, progress=False, with_granite_docling_v2_2b=True)
    except Exception as e:
        TELEMETRY.warning("docling", f"Docling model download failed: {_one_line(e)}; indexing uses the Standard "
                                     "pipeline until it is repaired (Settings → Library → Download/repair).")
        return {"status": "failed", "path": str(path), "error": _one_line(e)}
    finally:
        done.set()
        watcher.join(timeout=2)
    if not docling_model_present(out):
        return {"status": "failed", "path": str(path), "error": "the download finished but the model files are missing"}
    say(100, "Docling model (2B) downloaded")
    TELEMETRY.app("docling", f"Docling model ready in {path}")
    return {"status": "downloaded", "path": str(path), "error": None}


def docling_status(s: "Settings | None" = None) -> dict:
    """Settings → Library status line: is Docling installed, is the 2B model here, where, and the parser in use."""
    s = s or Settings()
    avail = docling_available()
    cuda = cuda_available() if avail else False
    ready = avail and docling_standard_ready()
    active = choose_docling_mode(s.parser_mode, cuda=cuda, available=avail)
    if active != "legacy" and not ready and not (active == "vlm_2b" and docling_model_present()):
        active = "legacy"  # as Library.effective_parser(): no models here yet, no Docling
    return {"installed": avail, "cuda": cuda, "model_present": docling_model_present(),
            "model_path": str(docling_model_path()), "model_id": DOCLING_VLM_PRESET,
            "model_status": s.docling_model_status, "model_error": s.docling_model_error,
            "setting": s.parser_mode, "active": active, "standard_ready": ready, "labels": PARSER_LABELS}


def pdf_precheck(pdf_path: Path, rel: str = "") -> dict:
    """Open the PDF with PyMuPDF before handing it to Docling: clear errors for a missing, corrupt or
    password-protected file, and the number of image-only pages (scans), which turns OCR on in Auto."""
    import pymupdf as fitz

    name = rel or Path(pdf_path).name
    if not Path(pdf_path).is_file():
        raise IngestError(f"{name}: file not found")
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise IngestError(f"cannot open {name}: the PDF looks damaged ({_one_line(e)})") from e
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise IngestError(f"{name} is password-protected; remove the password and index it again")
        n = doc.page_count
        if n == 0:
            raise IngestError(f"{name} has no pages")
        image_only = 0
        for page in doc:
            if len(page.get_text().strip()) < OCR_MIN_TEXT_CHARS and page.get_images():
                image_only += 1
    return {"pages": n, "image_only_pages": image_only}


_converters: dict[tuple, Any] = {}  # built converters (they load their models once)
_converters_lock = threading.Lock()


def build_vlm_converter(models_dir: Path | None = None):
    """Docling's VLM pipeline with Granite-Docling-v2-2B, reading the model from SmolAgent's models folder only."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    opts = VlmPipelineOptions(artifacts_path=str(models_dir or docling_models_dir()))
    opts.vlm_options = VlmConvertOptions.from_preset(DOCLING_VLM_PRESET)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline,
                                                                              pipeline_options=opts)})


def build_standard_converter(models_dir: Path | None = None, ocr: bool = False):
    """Docling's standard PDF pipeline: layout + TableFormer (accurate mode), OCR only when asked (scans); runs on CPU."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(artifacts_path=str(models_dir or docling_models_dir()))  # never downloads at index time
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE  # owner: accuracy first (spec tables)
    opts.table_structure_options.do_cell_matching = True
    opts.do_ocr = bool(ocr)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _converter(mode: str, models_dir: Path | None, ocr: bool, factory: Callable | None):
    if factory is not None:
        return factory(mode, models_dir, ocr)
    key = (mode, str(models_dir or docling_models_dir()), ocr if mode == "standard" else None)
    with _converters_lock:
        if key not in _converters:
            _converters[key] = (build_vlm_converter(models_dir) if mode == "vlm_2b"
                                else build_standard_converter(models_dir, ocr))
        return _converters[key]


def _is_oom(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return "outofmemory" in text.replace(" ", "") or "out of memory" in text


def _is_model_missing(e: BaseException) -> bool:
    text = str(e)  # docling 2.158: FileNotFoundError per model; RuntimeError when the folder itself is missing
    return isinstance(e, FileNotFoundError) or "not found in artifacts_path" in text or (
        "artifacts_path" in text and "not valid" in text)


_docling_retry_tried = False  # docling_parse() already tried to download a missing 2B model in this run


def docling_parse(pdf_path: Path, mode: str = "auto", models_dir: Path | None = None, ocr: str = "auto",
                  converter_factory: Callable | None = None, ensure: Callable[[], dict] | None = None,
                  rel: str = "") -> tuple[Any, str, list[str]]:
    """Convert one PDF. Returns (DoclingDocument, the mode that produced it, fallback events). The 2B VLM falls back to
    the Standard pipeline once on CUDA out-of-memory, and on a missing model after one download attempt. Raises
    IngestError for files Docling can't read at all (the caller then uses the legacy parser)."""
    mode = choose_docling_mode(mode)
    if mode == "legacy":
        raise DoclingUnavailable("Docling isn't installed; using the legacy parser")
    name = rel or Path(pdf_path).name
    info = pdf_precheck(Path(pdf_path), name)
    use_ocr = ocr == "on" or (ocr == "auto" and info["image_only_pages"] > 0)
    events: list[str] = []

    def run(m: str):
        res = _converter(m, models_dir, use_ocr, converter_factory).convert(str(pdf_path), raises_on_error=False)
        status = str(getattr(getattr(res, "status", None), "value", getattr(res, "status", "success")))
        if status == "failure" or getattr(res, "document", None) is None:
            errs = "; ".join(_one_line(getattr(e, "error_message", e)) for e in getattr(res, "errors", []) or [])
            raise IngestError(f"Docling couldn't read {name}" + (f": {errs}" if errs else ""))
        if status == "partial_success":
            events.append(f"{name}: Docling read only part of the file")
        return res.document

    if mode == "vlm_2b":
        global _docling_retry_tried
        while True:
            try:
                return run("vlm_2b"), "vlm_2b", events
            except Exception as e:
                if _is_oom(e):
                    events.append(f"{name}: the 2B model ran out of GPU memory; retried with the Standard pipeline")
                elif _is_model_missing(e) and not _docling_retry_tried:
                    _docling_retry_tried = True  # once per app run, not once per manual
                    st = (ensure or ensure_docling_models)()
                    if st.get("status") in ("present", "downloaded"):
                        events.append(f"{name}: the 2B model was missing and has been downloaded")
                        with _converters_lock:  # rebuild: the old converter failed to load its model
                            _converters.pop(("vlm_2b", str(models_dir or docling_models_dir()), None), None)
                        continue
                    events.append(f"{name}: the 2B model isn't downloaded ({st.get('error')}); "
                                  "used the Standard pipeline")
                elif _is_model_missing(e):
                    events.append(f"{name}: the 2B model is still missing; used the Standard pipeline")
                else:
                    events.append(f"{name}: the 2B model failed ({_one_line(e)}); used the Standard pipeline")
                for ev in events[-1:]:
                    TELEMETRY.warning("docling", ev)
                break
    try:
        return run("standard"), "standard", events
    except IngestError:
        raise
    except Exception as e:
        if use_ocr and ("ocr" in str(e).lower()):
            events.append(f"{name}: OCR failed ({_one_line(e)}); read again without OCR")
            TELEMETRY.warning("docling", events[-1])
            use_ocr = False
            return run("standard"), "standard", events
        raise IngestError(f"Docling couldn't read {name}: {_one_line(e)}") from e


def parse_pdf_with_docling(pdf_path: str, mode: str = "auto"):
    """The DoclingDocument for a PDF (see docling_parse for the fallbacks)."""
    return docling_parse(Path(pdf_path), mode)[0]


def _label(item) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab) or "").lower()


def _prov(item, doc) -> tuple[int | None, list[float] | None]:
    """(page number, [x0, y0, x1, y1] in PDF points from the page's top-left) from a Docling item's provenance."""
    prov = getattr(item, "prov", None) or []
    if not prov:
        return None, None
    p = prov[0]
    page = getattr(p, "page_no", None)
    bb = getattr(p, "bbox", None)
    if bb is None:
        return page, None
    try:
        pages = getattr(doc, "pages", None) or {}
        size = getattr(pages.get(page), "size", None) if hasattr(pages, "get") else None
        if size is not None and hasattr(bb, "to_top_left_origin"):
            bb = bb.to_top_left_origin(page_height=size.height)
        box = [float(bb.l), float(bb.t), float(bb.r), float(bb.b)]
        return page, [round(v, 1) for v in box]
    except Exception:
        return page, None


def _caption(item, doc) -> str:
    try:
        return str(item.caption_text(doc) or "").strip()
    except Exception:
        return ""


def _table_md(item, doc) -> str:
    for call in (lambda: item.export_to_markdown(doc=doc), lambda: item.export_to_markdown()):
        try:
            md = str(call() or "").strip()
            if md:
                return md
        except Exception:
            continue
    return str(getattr(item, "text", "") or "").strip()


def docling_to_chunks(doc, source_path: str = "", parser: str = "docling_standard", size: int = 1000,
                      overlap: int = 150) -> list[dict]:
    """Typed chunks from a DoclingDocument: text (paragraphs, list items, under their headings), table (Markdown with
    its caption and section as context) and figure (caption). Each carries type, text, page, bbox (PDF points from the
    page's top-left), source_path, parser and heading_path. Page headers and footers are left out; consecutive text
    on one page under one heading is joined up to `size` characters."""
    out: list[dict] = []
    heads: list[tuple[int, str]] = []  # (level, title) of the open headings
    buf: dict | None = None

    def path() -> list[str]:
        return [t for _lv, t in heads]

    def flush() -> None:
        nonlocal buf
        if buf and buf["parts"]:
            body = "\n".join(buf["parts"])
            ctx = " > ".join(buf["heading_path"])
            for piece in _split(body, size, overlap):
                if piece.strip():
                    out.append({"type": "text", "text": (f"{ctx}\n{piece}" if ctx else piece), "page": buf["page"],
                                "bbox": buf["bbox"], "source_path": source_path, "parser": parser,
                                "heading_path": list(buf["heading_path"])})
        buf = None

    for entry in doc.iterate_items():
        item = entry[0] if isinstance(entry, tuple) else entry
        label = _label(item)
        if label in ("page_header", "page_footer", "caption"):
            continue  # captions are read from the table or figure they belong to
        page, bbox = _prov(item, doc)
        text = str(getattr(item, "text", "") or "").strip()
        if label in ("title", "section_header"):
            flush()
            lv = 0 if label == "title" else int(getattr(item, "level", 1) or 1)
            while heads and heads[-1][0] >= lv:
                heads.pop()
            if text:
                heads.append((lv, text))
            continue
        if label == "table":
            flush()
            md, cap = _table_md(item, doc), _caption(item, doc)
            if cap and md.startswith(cap):  # docling-core puts the caption above the Markdown table: say it once
                md = md[len(cap):].lstrip()
            ctx = " > ".join(path())
            head = "Table" + (f": {cap}" if cap else "") + (f" (section: {ctx})" if ctx else "")
            if md or cap:
                out.append({"type": "table", "text": f"{head}\n{md}".strip(), "page": page, "bbox": bbox,
                            "source_path": source_path, "parser": parser, "heading_path": path(),
                            **({"caption": cap} if cap else {})})
            continue
        if label in ("picture", "chart"):
            flush()
            cap = _caption(item, doc)
            ctx = " > ".join(path())
            body = cap or text
            out.append({"type": "figure", "text": ("Figure" + (f": {body}" if body else "")
                                                   + (f" (section: {ctx})" if ctx else "")),
                        "page": page, "bbox": bbox, "source_path": source_path, "parser": parser,
                        "heading_path": path(), **({"caption": cap} if cap else {})})
            continue
        if not text:
            continue
        if label == "list_item":
            marker = str(getattr(item, "marker", "") or "-").strip() or "-"
            text = f"{marker} {text}"
        if buf is None or buf["page"] != page or buf["heading_path"] != path():
            flush()
            buf = {"page": page, "bbox": bbox, "heading_path": path(), "parts": []}
        elif bbox and buf["bbox"]:  # grow the box to cover the joined items
            b = buf["bbox"]
            buf["bbox"] = [min(b[0], bbox[0]), min(b[1], bbox[1]), max(b[2], bbox[2]), max(b[3], bbox[3])]
        buf["parts"].append(text)
    flush()
    return out


def compute_cache_key(sha256: str, mode: str, model_id: str | None = None) -> str:
    """The parse cache key: file hash + parser mode + model id + chunker version, so a mode switch never reuses
    another mode's chunks."""
    model = model_id if model_id is not None else (DOCLING_VLM_PRESET if mode == "vlm_2b" else "standard")
    raw = f"{sha256}|{mode}|{model}|chunker{DOCLING_CHUNKER_VERSION}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def load_cached_parse(cache_dir: Path, key: str) -> list[dict] | None:
    f = Path(cache_dir) / f"{key}.json.gz"
    try:
        data = json.loads(gzip.decompress(f.read_bytes()).decode("utf-8"))
        return data["chunks"] if isinstance(data, dict) and isinstance(data.get("chunks"), list) else None
    except (OSError, ValueError, KeyError, EOFError):
        return None


def save_cached_parse(cache_dir: Path, key: str, chunks: list[dict], meta: dict | None = None) -> None:
    d = Path(cache_dir)
    with contextlib.suppress(OSError):
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.{os.getpid()}.part"
        tmp.write_bytes(gzip.compress(json.dumps({"chunks": chunks, **(meta or {})}).encode("utf-8")))
        os.replace(tmp, d / f"{key}.json.gz")


def merge_docling_chunks(rel: str, docling: list[dict], pages: list[Page]) -> list[Chunk]:
    """Store chunks for one manual from Docling's typed chunks plus what only the legacy reader has: the OCR'd
    diagram labels (kind "diagram", e.g. relay and fuse numbers inside wiring pictures) and the legacy text of any page
    Docling returned nothing for (so no page goes missing from search). chunk_idx counts per page."""
    by_page: dict[int, list[Chunk]] = {}
    covered = set()
    for d in docling:
        pg = d.get("page")
        if not isinstance(pg, int) or not d.get("text", "").strip():
            continue
        covered.add(pg)
        meta = {k: d.get(k) for k in ("type", "bbox", "parser", "heading_path", "caption") if d.get(k) is not None}
        by_page.setdefault(pg, []).append(Chunk(rel, pg, 0, d["type"] if d.get("type") in CHUNK_KINDS else "text",
                                                d["text"], meta))
    for p in pages:
        for c in chunk_page(p):
            if c.kind == "diagram" or p.page not in covered:
                c.meta = {"type": c.kind, "parser": "legacy"}
                by_page.setdefault(p.page, []).append(c)
    out: list[Chunk] = []
    for pg in sorted(by_page):
        for i, c in enumerate(by_page[pg]):
            c.chunk_idx = i
            out.append(c)
    return out


# ===== INDEX =====

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
RRF_K = 60
CANDIDATES = 30
SNIPPET_CHARS = 400
EMBED_BATCH = 32  # texts per embedding batch
PAGE_RENDER_DPI = 200  # the viewer's page image, made at import


def model_dir() -> Path | None:
    """Where bundled embedding model files live: $SMOLAGENT_MODEL_DIR, else <exe dir>/models when frozen."""
    env = os.environ.get("SMOLAGENT_MODEL_DIR")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        # PyInstaller >= 6 puts bundled data in <exe dir>/_internal (sys._MEIPASS)
        bundled = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "models"
        return bundled if bundled.is_dir() else Path(sys.executable).parent / "models"
    return None


def _unit(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-12)


class Embedder:
    """bge-small-en-v1.5 via fastembed (ONNX). The model loads on first use."""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _get(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                d = model_dir()
                self._model = TextEmbedding(EMBED_MODEL, cache_dir=str(d) if d else None)
            return self._model

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        """Unit vectors for `texts`, in order. Embedded shortest first in batches of EMBED_BATCH, so a batch is padded
        only to its own longest text: memory stays flat on big imports (attention grows with batch x length²)."""
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = np.array(list(self._get().embed([texts[i] for i in order], batch_size=EMBED_BATCH)), dtype=np.float32)
        out = np.empty_like(vecs)
        out[np.array(order)] = vecs
        return _unit(out)

    def embed_query(self, text: str) -> np.ndarray:
        return _unit(np.array(list(self._get().query_embed(text))[0], dtype=np.float32))


@dataclass
class Hit:
    rank: int
    file: str
    page: int
    kind: str
    snippet: str
    score: float
    evidence_id: str = ""  # pg:<source>:<page>, seg:<id>@<cue_ms>, ... (knowledge store)
    source_title: str = ""
    tier: str = "manual"  # D8 source tier
    owner: str = ""
    cue_ms: int | None = None
    attribution: str = ""
    citation: str = ""  # how to cite it: (File.pdf, p.N), (Diagnostic data: VAG fault codes), ...
    system: str = ""  # catalogue v2: the page's system (Rep. gr.) and zone on the car
    zone: str = ""
    systems_extra: list = field(default_factory=list)  # other systems the page covers (keyword layer, T10b.0b)
    meta: dict = field(default_factory=dict)  # Docling chunk metadata: type, bbox, parser, heading_path, caption


@dataclass
class IndexReport:
    added: list[str]
    updated: list[str]
    removed: list[str]
    skipped: list[tuple[str, str]]
    no_text_pages: list[tuple[str, int]]


_V03_SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    file TEXT PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL,
    mtime REAL NOT NULL, pages INTEGER NOT NULL, indexed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pages(
    file TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
    diagram_text TEXT NOT NULL, has_images INTEGER NOT NULL, PRIMARY KEY(file, page));
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, file TEXT NOT NULL, page INTEGER NOT NULL,
    chunk_idx INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, emb BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file);
"""  # v0.3's index.db: kept to read it during migration (Task 6) and to build it in tests


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _list_pdfs(folder: Path) -> dict[str, Path]:
    """Every PDF under `folder`, keyed by its posix path relative to it. Any listing error aborts the
    run: Path.rglob silently skips a folder it can't read, and its files would then be purged."""
    def fail(e: OSError) -> None:
        raise IngestError(f"Can't read {e.filename or folder}: {e.strerror or e}") from e

    out: dict[str, Path] = {}
    for dirpath, _dirs, names in os.walk(folder, onerror=fail):
        for name in names:
            if name.lower().endswith(".pdf"):
                p = Path(dirpath) / name
                out[p.relative_to(folder).as_posix()] = p
    return out


def _wants_pages(progress: Callable) -> bool:
    """True if an index progress callback accepts the page-level form (file, done, total, page, pages)."""
    try:
        inspect.signature(progress).bind("", 0, 0, 0, 0)
    except (TypeError, ValueError):
        return False
    return True


FITMENT_FIELDS = ("make", "model", "model_code", "year_from", "year_to", "engine", "gearbox", "market")


@dataclass
class Fitment:
    """Which cars a source (or a row) applies to. None = any."""
    make: str | None = None
    model: str | None = None
    model_code: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    engine: str | None = None
    gearbox: str | None = None
    market: str | None = None


def fitment_rows(spec: "Fitment | dict | None") -> list[Fitment]:
    """One Fitment per combination of the listed engine codes and model codes ("CBFA, CCTA" = two rows).
    [] when nothing is set."""
    if spec is None:
        return []
    d = asdict(spec) if isinstance(spec, Fitment) else dict(spec)
    base = {k: d.get(k) for k in FITMENT_FIELDS if d.get(k) not in (None, "")}
    for k in ("year_from", "year_to"):
        if k in base:
            base[k] = int(base[k])
    if not base:
        return []
    split = lambda v: [s for s in re.split(r"[,;/\s]+", str(v)) if s] or [None]  # noqa: E731
    engines = split(base.pop("engine")) if "engine" in base else [None]
    codes = split(base.pop("model_code")) if "model_code" in base else [None]
    return [Fitment(**base, engine=e, model_code=c) for e in engines for c in codes]


def fitment_matches(rows: list[dict], vehicle: dict | None) -> bool:
    """A row applies to `vehicle` when it has no fitments, or any fitment row matches field by field
    (a missing field on either side = any; the year must fall in the range)."""
    if not vehicle or not rows:
        return True
    want = {k: str(v).strip().upper() for k, v in vehicle.items() if v not in (None, "") and k != "year"}
    year = vehicle.get("year")
    for r in rows:
        if any(r.get(k) and want.get(k) and str(r[k]).strip().upper() != want[k]
               for k in ("model", "model_code", "engine", "gearbox", "market")):
            continue
        have = str(r.get("make") or "").strip().upper()
        if have and want.get("make") and have != want["make"] and not (
                "VAG" in (have, want["make"]) and pack_make(have) == pack_make(want["make"])):
            continue  # "VAG" (the diagnostic data's group tag) matches VW, Audi, SEAT, Skoda ...
        if year:
            y = int(year)
            if (r.get("year_from") and y < int(r["year_from"])) or (r.get("year_to") and y > int(r["year_to"])):
                continue
        return True
    return False


def evidence_citation(ref: str) -> str:
    """How to cite a non-page evidence id: (Diagnostic data: VAG fault codes), (Diagnostic data: VAG adaptation)."""
    kind, _, rest = (ref or "").partition(":")
    if kind == "dtc":
        mk = rest.split(":")[0]
        return "(Diagnostic data: generic OBD-II fault codes)" if mk == "OBD" else f"(Diagnostic data: {mk} fault codes)"
    if kind == "diag":
        return f"(Diagnostic data: {rest.split(':')[0].replace('_', ' ')})"
    return f"({ref})"


def _fts_query(text: str) -> str:
    """An FTS5 query that can't fail: every word quoted, joined with OR (ranked by bm25, like v0.3's BM25).
    "" when the text has no words."""
    words = [w for w in re.split(r"[\W_]+", (text or "").lower()) if w]
    return " OR ".join(f'"{w}"' for w in list(dict.fromkeys(words))[:32])


_CODE_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _query_codes(text: str) -> list[str]:
    """Code-shaped candidates in a query, normalised like stored codes (upper case, no spaces or dashes):
    every alphanumeric token holding a digit or 4 capitals, plus VW part numbers written with spaces."""
    toks = _CODE_TOKEN.findall(text or "")
    out = [t.upper() for t in toks if any(c.isdigit() for c in t) or (len(t) == 4 and t.isupper())]
    for m in _PART_NO_RE.finditer((text or "").upper()):
        out.append(re.sub(r"[\s.-]", "", m.group(0)))
    return list(dict.fromkeys(out))[:32]


@dataclass
class ManualImport:
    """Everything read from one PDF before its single write transaction."""
    pages: list[Page]
    labels: dict[int, str]
    sections: list[tuple[int, int, str, int, int]]  # (parent index or -1, level, title, page_from, page_to)
    chunks: list[Chunk]
    extras: dict[int, dict]  # page -> render, figures, legend, specs, tables, steps, meta (Task 4)
    media: list[tuple]  # media rows to record: (sha, root, ext, kind, bytes, width, height)
    parser: dict = field(default_factory=lambda: {"parser": "legacy"})  # what made the chunks (sources.meta_json)


def toc_sections(toc: list, n_pages: int) -> list[tuple[int, int, str, int, int]]:
    """PDF bookmarks [[level, title, page], ...] as sections (parent index, level, title, page_from, page_to).
    A section runs to the page before the next bookmark at its level or above, or to the last page."""
    entries = [(int(lv), str(t).strip(), int(p)) for lv, t, p, *_ in toc if 1 <= int(p) <= n_pages and str(t).strip()]
    out: list[tuple[int, int, str, int, int]] = []
    stack: list[int] = []  # indexes of the open ancestors
    for i, (lv, title, page) in enumerate(entries):
        while stack and entries[stack[-1]][0] >= lv:
            stack.pop()
        end = n_pages
        for lv2, _t, p2 in entries[i + 1:]:
            if lv2 <= lv:
                end = max(page, p2 - 1) if p2 > page else page
                break
        out.append((stack[-1] if stack else -1, lv, title, page, end))
        stack.append(i)
    return out


def section_for_page(sections: list[tuple[int, int, str, int, int]], page: int) -> int:
    """Index of the deepest section covering `page` (-1 when none)."""
    best, key = -1, None
    for i, (_parent, lv, _t, a, b) in enumerate(sections):
        if a <= page <= b and (key is None or (lv, a) >= key):
            best, key = i, (lv, a)
    return best


class Library:
    """The manuals (and, as the store grows, every other source) on the knowledge store `carlib.db`.
    Three connections: lookups, searches and one writer, so the UI's status calls never wait for a search
    and readers see the last committed state while an import runs."""

    def __init__(self, home: Path, embedder: Embedder, folder: Path | None = None,
                 video_folder: Path | None = None, parser_mode: str = "auto", docling_ocr: str = "auto") -> None:
        self.home = Path(home)
        self.parser_mode = parser_mode  # Settings.parser_mode (Core keeps it in step); see choose_docling_mode()
        self.docling_ocr = docling_ocr
        self.docling_factory: Callable | None = None  # test seam: (mode, models_dir, ocr) -> converter
        self.home.mkdir(parents=True, exist_ok=True)
        self.store_dir = Path(folder) if folder else self.home / "library"
        check_store_location(self.store_dir)
        self.embedder = embedder
        self.media = MediaStore(self.store_dir / "media", Path(video_folder) if video_folder else None)
        self._lock = threading.RLock()  # lookups (self._db)
        self._search_lock = threading.Lock()  # searches (self._sdb)
        self._write_lock = threading.Lock()  # the writer connection
        self._index_lock = threading.Lock()  # one index_folder() run at a time
        self._db = open_store(self.store_dir / STORE_FILE)
        self._sdb, self.vec = connect_store(self.store_dir / STORE_FILE)
        self._wdb: sqlite3.Connection | None = None
        self.migrated: list[str] = []  # manuals the last index run took from v0.3's index.db (no OCR, no embedding)
        self.parse_log: list[dict] = []  # per manual of the last index run: parser, seconds, chunks by type, fallbacks

    @property
    def db_path(self) -> Path:
        return self.store_dir / STORE_FILE

    @property
    def docling_cache_dir(self) -> Path:
        """Parsed Docling output, one gzip JSON per (file hash, parser mode, model, chunker version)."""
        return self.store_dir / "docling_cache"

    def _writer(self) -> sqlite3.Connection:
        if self._wdb is None:
            self._wdb, _ = connect_store(self.db_path)
        return self._wdb

    def close(self) -> None:
        """Close carlib.db (and its WAL files). Idempotent; later use raises sqlite3.ProgrammingError.
        Windows can't delete a folder while these files are open."""
        with self._lock, self._search_lock, self._write_lock:
            self._db.close()
            self._sdb.close()
            if self._wdb is not None:
                self._wdb.close()

    def backup(self, dest: Path) -> dict:
        """Copy the library to `dest`: the database through SQLite's online backup (a consistent snapshot while the
        app runs) and every media file `dest` doesn't have yet (by hash, so later backups only copy what's new).
        Restore = Library → Move pointed at the backup folder."""
        dest = Path(dest)
        if dest.resolve() == self.store_dir.resolve():
            raise ValueError("Pick a different folder from the library itself.")
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / STORE_FILE
        tmp = dest / f"{STORE_FILE}.{os.getpid()}.tmp"
        out = sqlite3.connect(tmp)
        try:
            with self._lock:
                self._db.backup(out)
            out.execute("PRAGMA journal_mode=DELETE")  # a single self-contained file
        finally:
            out.close()
        for ext in ("-wal", "-shm"):
            with contextlib.suppress(OSError):
                (dest / (STORE_FILE + ext)).unlink()
        os.replace(tmp, target)
        with self._lock:
            rows = self._db.execute("SELECT sha256, root, ext FROM media").fetchall()
        copied = 0
        for sha, root, ext in rows:
            src = self.media._target(root, sha, ext)
            dst = dest / "media" / sha[:2] / f"{sha}.{ext}"
            if dst.exists() or not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, part)
            os.replace(part, dst)
            copied += 1
        return {"folder": str(dest), "db_mb": round(target.stat().st_size / 1e6, 1), "media_copied": copied,
                "media_total": len(rows)}

    def source_id(self, file: str) -> int:
        with self._lock:
            r = self._db.execute("SELECT id FROM sources WHERE key=?", (file,)).fetchone()
        if r is None:
            raise KeyError(file)
        return r[0]

    # -- indexing ---------------------------------------------------------

    def index_folder(self, folder: Path, progress: Callable[..., None] | None = None,
                     fitment: "Fitment | dict | None" = None, force: bool = False) -> IndexReport:
        """Index new and changed PDFs under `folder` and purge the ones that are gone.

        progress(file, done, total) is called after each file. A callback that also accepts
        (page, pages) is called while a file is read too: progress(file, done, total, page, pages),
        where `done` counts the files already finished and page 0 means the file was just opened.
        `fitment` (make, model, model code(s), years, engine code(s), gearbox) is saved for every manual
        this run writes; without it a re-imported manual keeps the fitment it had.
        `force` re-reads every manual even when its file is unchanged: Re-index all, after the PDF parser setting
        changed (the Docling parse cache keeps that fast for manuals already parsed in that mode).
        Raises IngestError, leaving the store unchanged, if the folder is missing, can't be fully
        listed, or holds no PDFs while the store has some. Each manual is written in one transaction."""
        folder = Path(folder)
        if not folder.is_dir():
            raise IngestError(f"PDF folder not found: {folder}")
        with self._index_lock:  # one run at a time (startup indexing vs the Index now button)
            return self._index(folder, progress, fitment, force)

    def _index(self, folder: Path, progress: Callable[..., None] | None, fitment, force: bool = False) -> IndexReport:
        on_disk = _list_pdfs(folder)
        with self._lock:
            known = {r[0]: r[1:] for r in self._db.execute(
                "SELECT key, sha256, mtime, origin FROM sources WHERE kind='manual'")}
        if known and not on_disk:
            raise IngestError(f"No PDFs found in {folder}; index left unchanged.")
        report = IndexReport([], [], [], [], [])
        gone = sorted(set(known) - set(on_disk))
        for rel in gone:
            self._delete_source(rel)
        report.removed += gone
        todo: list[tuple[str, Path, str, float, bool]] = []
        for rel in sorted(on_disk):
            path, old = on_disk[rel], known.get(rel)
            try:  # an unreadable file is skipped; the rest of the run goes on
                mtime = path.stat().st_mtime
                digest = None if old and old[1] == mtime and not force else _sha256(path)
            except Exception as e:
                report.skipped.append((rel, f"{type(e).__name__}: {e}"))
                continue
            if old and digest in (None, old[0]) and not force:  # same content: keep mtime and path current
                if (old[1], old[2]) != (mtime, str(path)):  # e.g. the folder was moved or re-lettered
                    self._write_sql("UPDATE sources SET mtime=?, origin=? WHERE key=?", (mtime, str(path), rel))
                continue
            todo.append((rel, path, digest, mtime, old is not None))
        pages_cb = progress if progress is not None and _wants_pages(progress) else None
        total = len(todo)
        old = _open_v03_index(self.home / "index.db")  # v0.3's index: its OCR text and embeddings are reused
        self.migrated = []
        self.parse_log = []
        try:
            for done, (rel, path, digest, mtime, existed) in enumerate(todo):
                on_page = None
                if pages_cb is not None:
                    def on_page(page: int, pages: int, rel=rel, done=done) -> None:
                        pages_cb(rel, done, total, page, pages)
                try:
                    reuse = _v03_rows(old, rel, digest) if old is not None else None
                    if reuse is not None and self.effective_parser() == "legacy":
                        imp = self._read_manual(path, rel, on_page, pages=reuse[0], digest=digest)
                        imp.chunks, embs = reuse[1], reuse[2]  # same PDF as v0.3 indexed: no OCR, no embedding
                    else:  # Docling: v0.3's OCR'd pages are still reused, the chunks are new
                        imp = self._read_manual(path, rel, on_page, pages=reuse[0] if reuse else None, digest=digest)
                        embs = self.embedder.embed_docs([c.text for c in imp.chunks])
                        reuse = None
                    self._write_manual(rel, path, digest, mtime, imp, embs, fitment)
                except Exception as e:  # one bad file must not stop the run (KeyboardInterrupt still propagates)
                    msg = str(e) if isinstance(e, IngestError) else f"{type(e).__name__}: {e}"
                    report.skipped.append((rel, msg))
                else:
                    if reuse is not None:
                        self.migrated.append(rel)
                    (report.updated if existed else report.added).append(rel)
                    report.no_text_pages += [(rel, p.page) for p in imp.pages
                                             if not p.text.strip() and not p.diagram_text.strip()]
                if progress:
                    progress(rel, done + 1, total)
        finally:
            if old is not None:
                self._retire_v03_index(old, set(on_disk))
        return report

    def _retire_v03_index(self, old: sqlite3.Connection, on_disk: set[str]) -> None:
        """Once every manual of v0.3's index.db is in the store, rename it index.db.v03 (kept as a backup) so
        later runs don't open it."""
        try:
            want = {r[0] for r in old.execute("SELECT file FROM files")}
        except sqlite3.Error:
            want = set()
        old.close()
        with self._lock:
            have = {r[0] for r in self._db.execute("SELECT key FROM sources WHERE kind='manual'")}
        if not (want - have) & on_disk:  # every manual still there is in the store (taken over or read afresh)
            src = self.home / "index.db"
            try:
                os.replace(src, src.with_name("index.db.v03"))
                for ext in ("-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        src.with_name("index.db" + ext).unlink()
            except OSError:
                pass

    def _write_sql(self, sql: str, args: tuple = ()) -> None:
        with self._write_lock:
            self._writer().execute(sql, args)

    def _read_manual(self, path: Path, rel: str, on_page: Callable | None,
                     pages: list[Page] | None = None, digest: str | None = None) -> ManualImport:
        """Read one PDF: page text + OCR (extract_pages, unless `pages` already holds them), bookmarks, printed
        labels and the per-page extras. Media files are written as they are made (content-addressed, so a failed
        import leaves only unused files); their rows are recorded with the rest in the write transaction."""
        import pymupdf as fitz

        given = pages

        def known_pages() -> Iterator[Page]:
            if on_page:
                on_page(0, len(given))
            for i, p in enumerate(given, 1):
                if on_page:
                    on_page(i, len(given))
                yield p

        pages: list[Page] = []
        labels: dict[int, str] = {}
        extras: dict[int, dict] = {}
        media_rows: list[tuple] = []
        try:
            doc = fitz.open(path)
        except Exception as e:
            raise IngestError(f"cannot open {rel}: {e}") from e
        with doc:
            for p in (known_pages() if given is not None else extract_pages(path, rel, on_page=on_page)):
                pages.append(p)
                if 1 <= p.page <= doc.page_count:
                    pdf_page = doc[p.page - 1]
                    try:
                        label = pdf_page.get_label()
                    except Exception:
                        label = ""
                    if label:
                        labels[p.page] = label
                    extras[p.page] = self._page_extras(pdf_page, p, media_rows)
            try:
                toc = doc.get_toc(simple=True)
            except Exception:
                toc = []
            sections = toc_sections(toc, len(pages))
        chunks, parsed = self._manual_chunks(path, rel, pages, digest)
        imp = ManualImport(pages, labels, sections, chunks, extras, media_rows)
        imp.parser = parsed
        return imp

    def effective_parser(self) -> str:
        """The parser this library runs now: choose_docling_mode(), except that Docling Standard needs its models in
        SmolAgent's models folder (it would otherwise go online), so without them the legacy parser is used."""
        mode = choose_docling_mode(self.parser_mode)
        if self.docling_factory is not None or mode == "legacy" or docling_standard_ready():
            return mode
        return mode if mode == "vlm_2b" and docling_model_present() else "legacy"  # nothing downloaded yet

    def _manual_chunks(self, path: Path, rel: str, pages: list[Page], digest: str | None) -> tuple[list[Chunk], dict]:
        """The manual's chunks from the parser in use (Settings → PDF parser), and what produced them. Docling output
        is cached by file hash + mode + model; any Docling failure falls back to the legacy chunks with a warning, so
        a manual is never left out of the library."""
        t0 = time.perf_counter()
        mode = self.effective_parser()
        legacy = [c for p in pages for c in chunk_page(p)]
        info: dict = {"parser": "legacy", "setting": self.parser_mode, "fallbacks": []}
        if mode == "legacy" and choose_docling_mode(self.parser_mode) != "legacy":
            info["fallbacks"].append(f"{rel}: Docling's models aren't downloaded yet (Library → PDF parser → "
                                     "Download/repair); used the legacy parser")
        if mode != "legacy":
            sha = digest or _sha256(path)
            used = mode
            dicts = load_cached_parse(self.docling_cache_dir, compute_cache_key(sha, mode))
            cached = dicts is not None  # a 2B run that fell back is cached as Standard, so the next run tries the 2B again
            if dicts is None:
                try:
                    doc, used, events = docling_parse(path, mode, ocr=self.docling_ocr,
                                                      converter_factory=self.docling_factory, rel=rel)
                    dicts = docling_to_chunks(doc, str(path), PARSER_IDS[used])
                    info["fallbacks"] += events
                    save_cached_parse(self.docling_cache_dir, compute_cache_key(sha, used), dicts,
                                      {"file": rel, "mode": used, "requested": mode})
                except Exception as e:  # corrupt, password-protected, Docling missing or broken: keep the manual
                    msg = f"{rel}: Docling failed ({_one_line(e)}); used the legacy parser"
                    info["fallbacks"].append(msg)
                    TELEMETRY.warning("docling", msg)
            if dicts is not None:
                chunks = merge_docling_chunks(rel, dicts, pages)
                info.update(parser=PARSER_IDS[used], cached=cached,
                            model=DOCLING_VLM_PRESET if used == "vlm_2b" else "docling-standard")
            else:
                chunks = legacy
        else:
            chunks = legacy
        counts: dict[str, int] = {}
        for c in chunks:
            counts[c.kind] = counts.get(c.kind, 0) + 1
        info.update(seconds=round(time.perf_counter() - t0, 2), chunks=counts)
        self.parse_log.append({"file": rel, **info})
        TELEMETRY.app("docling", f"{rel}: {info['parser']} in {info['seconds']} s, chunks {counts}"
                      + (" (cached)" if info.get("cached") else ""), lvl="detail", **info)
        return chunks, info

    def _page_extras(self, pdf_page, page: Page, media_rows: list[tuple]) -> dict:
        """Per-page data made at import so no PDF is opened at question time."""
        return page_extras(pdf_page, page, self.media, media_rows, ocr_png)

    def _clear_source(self, conn: sqlite3.Connection, sid: int, fitments: bool) -> None:
        """Delete everything derived from source `sid` (the source row stays, so its id and evidence ids do)."""
        if vec_loaded(conn) and _vec_table_exists(conn):
            conn.execute("DELETE FROM chunks_vec WHERE rowid IN (SELECT id FROM chunks WHERE source_id=?)", (sid,))
        conn.execute("DELETE FROM codes WHERE source_id=?", (sid,))
        if fitments:
            conn.execute("DELETE FROM fitments WHERE target='source' AND target_id=?", (sid,))
        for t in ("chunks", "legend_items", "specs", "tables_", "procedures", "figures", "sections", "pages"):
            conn.execute(f"DELETE FROM {t} WHERE source_id=?", (sid,))

    def _delete_source(self, rel: str) -> None:
        conn = self._writer()
        with self._write_lock:
            r = conn.execute("SELECT id FROM sources WHERE key=?", (rel,)).fetchone()
            if r is None:
                return
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._clear_source(conn, r[0], fitments=True)
                conn.execute("DELETE FROM sources WHERE id=?", (r[0],))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def _insert_chunks(self, conn: sqlite3.Connection, sid: int, chunks: list[Chunk], embs: np.ndarray,
                       section_ids: list[int | None]) -> None:
        with_vec = vec_loaded(conn) and _vec_table_exists(conn)
        for j, c in enumerate(chunks):
            emb = embs[j].astype(np.float32).tobytes()  # IndexError when the embedder returned too few vectors
            cid = conn.execute(
                "INSERT INTO chunks(source_id, kind, page, section_id, chunk_idx, text, emb, meta_json) "
                "VALUES(?,?,?,?,?,?,?,?)", (sid, c.kind, c.page, section_ids[j], c.chunk_idx, c.text, emb,
                                            json.dumps(c.meta) if c.meta else None)).lastrowid
            if with_vec:
                conn.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES(?,?)", (cid, emb))
            for code, kind in extract_codes(c.text):
                conn.execute("INSERT INTO codes(code, kind, target, target_id, source_id) VALUES(?,?,?,?,?)",
                             (code, kind, "chunk", cid, sid))

    def _write_manual(self, rel: str, path: Path, digest: str, mtime: float, imp: ManualImport, embs,
                      fitment) -> int:
        conn = self._writer()
        now = datetime.now(timezone.utc).isoformat()
        rows = fitment_rows(fitment)
        parser_json = json.dumps({k: v for k, v in imp.parser.items() if k in ("parser", "model", "setting")})
        with self._write_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                r = conn.execute("SELECT id FROM sources WHERE key=?", (rel,)).fetchone()
                if r is not None:
                    sid = r[0]
                    self._clear_source(conn, sid, fitments=fitment is not None)
                    conn.execute("UPDATE sources SET title=?, origin=?, sha256=?, mtime=?, pages=?, indexed_at=?, "
                                 "status='ok', meta_json=? WHERE id=?", (Path(rel).stem, str(path), digest, mtime,
                                                                         len(imp.pages), now, parser_json, sid))
                else:
                    sid = conn.execute(
                        "INSERT INTO sources(kind, key, title, tier, origin, sha256, mtime, pages, added_at, "
                        "indexed_at, meta_json) VALUES('manual',?,?,'manual',?,?,?,?,?,?,?)",
                        (rel, Path(rel).stem, str(path), digest, mtime, len(imp.pages), now, now,
                         parser_json)).lastrowid
                conn.executemany("INSERT OR IGNORE INTO media(sha256, root, ext, mime, kind, bytes, width, height, "
                                 "added_at) VALUES(?,?,?,?,?,?,?,?,?)",
                                 [(sha, root, ext, _MIME.get(ext, "application/octet-stream"), kind, size, w, h, now)
                                  for sha, root, ext, kind, size, w, h in imp.media])
                conn.executemany(
                    "INSERT INTO pages(source_id, page, label, text, diagram_text, has_images) VALUES(?,?,?,?,?,?)",
                    [(sid, p.page, imp.labels.get(p.page), p.text, p.diagram_text, int(p.has_images))
                     for p in imp.pages])
                sec_ids: list[int] = []
                for parent, lv, title, a, b in imp.sections:
                    sec_ids.append(conn.execute(
                        "INSERT INTO sections(source_id, parent_id, level, title, page_from, page_to) "
                        "VALUES(?,?,?,?,?,?)", (sid, sec_ids[parent] if parent >= 0 else None, lv, title, a, b)
                    ).lastrowid)
                page_sec = {p.page: section_for_page(imp.sections, p.page) for p in imp.pages}
                section_ids = [sec_ids[page_sec[c.page]] if page_sec.get(c.page, -1) >= 0 else None
                               for c in imp.chunks]
                self._insert_chunks(conn, sid, imp.chunks, embs, section_ids)
                self._write_extras(conn, sid, imp, sec_ids, page_sec)
                self._catalogue_source(conn, sid)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('catalogue_version', ?)",
                             (str(CATALOGUE_VERSION),))  # older manuals still show as stale (pages.cat_state)
                for f in rows:
                    conn.execute("INSERT INTO fitments(target, target_id, make, model, model_code, year_from, "
                                 "year_to, engine, gearbox, market) VALUES('source',?,?,?,?,?,?,?,?,?)",
                                 (sid, f.make, f.model, f.model_code, f.year_from, f.year_to, f.engine, f.gearbox,
                                  f.market))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return sid

    def _write_extras(self, conn, sid: int, imp: ManualImport, sec_ids: list[int], page_sec: dict) -> None:
        """Rows from the per-page extras: render and meta on the page, figures, legend items, specs, tables, and
        the procedures (one per section whose pages hold instruction lines) with their steps."""
        sec_of = lambda pg: sec_ids[page_sec[pg]] if page_sec.get(pg, -1) >= 0 else None  # noqa: E731
        procs: dict[object, int] = {}
        step_idx: dict[int, int] = {}
        for pg in sorted(imp.extras):
            ex = imp.extras[pg]
            if not ex:
                continue
            conn.execute("UPDATE pages SET render_sha=?, title=?, meta_json=?, lines_json=?, svg_sha=? "
                         "WHERE source_id=? AND page=?",
                         (ex["render"], ex["title"], json.dumps(ex["meta"]), json.dumps(ex["lines"]), ex.get("svg"),
                          sid, pg))
            fig_ids = []
            traces = ex.get("traces") or [None] * len(ex["figures"])
            for i, (f, crop) in enumerate(zip(ex["figures"], ex["crops"])):
                fig_ids.append(conn.execute(
                    "INSERT INTO figures(source_id, page, idx, x, y, w, h, code, crop_sha, title, svg_sha) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, pg, i, f.x, f.y, f.w, f.h, f.code, crop, ex["title"], traces[i])).lastrowid)
            first_fig = fig_ids[0] if fig_ids else None
            fig_at = lambda y: (fig_ids[figure_for_y(ex["figures"], y)]  # noqa: E731  (the figure a line belongs to)
                                if fig_ids and y is not None else first_fig)
            item_fig: dict[str, int | None] = {}
            for li in ex["legend"]:
                code = (_PART_CODE_RE.search(li.name) or [None, None])[1]
                item_fig.setdefault(str(li.n), fig_at(getattr(li, "y", None)))
                conn.execute("INSERT INTO legend_items(source_id, page, figure_id, item, part, part_code, lines, "
                             "notes_json, torque_nm) VALUES(?,?,?,?,?,?,?,?,?)",
                             (sid, pg, fig_at(getattr(li, "y", None)), str(li.n), li.name, code, "\n".join(li.notes),
                              json.dumps(li.notes), li.torque_nm))
            for s in ex["specs"]:
                conn.execute("INSERT INTO specs(source_id, page, section_id, figure_id, item, part, part_code, value, "
                             "value_num, unit, notes, method, checked) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (sid, pg, sec_of(pg), item_fig.get(str(s["item"]), first_fig) if s["method"] == "legend"
                              else None, s["item"], s["part"], s["part_code"], s["value"], s["value_num"], s["unit"],
                              s["notes"], s["method"], s["checked"]))
            for i, t in enumerate(ex["tables"]):
                x0, y0, x1, y1 = t["bbox"]
                conn.execute("INSERT INTO tables_(source_id, page, idx, x, y, w, h, rows_json) VALUES(?,?,?,?,?,?,?,?)",
                             (sid, pg, i, x0, y0, x1 - x0, y1 - y0, json.dumps(t["rows"])))
            if ex["steps"]:
                key = sec_of(pg) or ("page", pg)
                if key not in procs:
                    title = (imp.sections[page_sec[pg]][2] if page_sec.get(pg, -1) >= 0 else "") or ex["title"] or f"p.{pg}"
                    procs[key] = conn.execute(
                        "INSERT INTO procedures(source_id, section_id, title, page_from, page_to) VALUES(?,?,?,?,?)",
                        (sid, sec_of(pg), title, pg, pg)).lastrowid
                pid = procs[key]
                conn.execute("UPDATE procedures SET page_to=? WHERE id=?", (pg, pid))
                for text, y in zip(ex["steps"], step_lines_y(ex["steps"], ex["lines"])):
                    step_idx[pid] = step_idx.get(pid, 0) + 1
                    conn.execute("INSERT INTO steps(procedure_id, idx, text, page, figure_id, refs_json) VALUES(?,?,?,?,?,?)",
                                 (pid, step_idx[pid], text, pg, fig_at(y), json.dumps(step_refs(text))))

    # -- catalogue (catalogue v2) -----------------------------------------

    def _catalogue_source(self, conn: sqlite3.Connection, sid: int) -> int:
        """The rules pass for one manual, from what the store holds (so it re-runs without the PDF): per page the
        repair group, system, zone and side, clean lines and text; per figure its section, procedure and area;
        parts and every mention; flags for pages with no repair group and for unknown groups. Owner-confirmed
        rows (cat_by='owner') are left alone. Returns the number of pages catalogued."""
        rows = conn.execute("SELECT page, text, COALESCE(title,''), lines_json FROM pages WHERE source_id=? "
                            "ORDER BY page", (sid,)).fetchall()
        lines = {pg: json.loads(lj) if lj else [] for pg, _t, _ti, lj in rows}
        noise = noise_keys(lines)
        systems = {g: (n, z) for g, n, z in conn.execute("SELECT rep_gr, name, default_zone FROM systems")}
        secs = conn.execute("SELECT id, parent_id, level, title, page_from, page_to FROM sections WHERE source_id=?",
                            (sid,)).fetchall()
        by_id = {r[0]: r for r in secs}

        def section_of(pg: int):
            best = max((r for r in secs if (r[4] or 0) <= pg <= (r[5] or 0)), key=lambda r: (r[2], r[4]), default=None)
            chain, r = [], best
            while r is not None:
                chain.insert(0, r[3])
                r = by_id.get(r[1])
            return (best[0] if best else None), chain

        missing, unknown = [], set()
        area: dict[int, tuple] = {}
        for pg, text, title, _lj in rows:
            rg = repair_group(text)
            if rg is None:
                missing.append(pg)
            elif rg not in systems:
                unknown.add(rg)
            system, default_zone = systems.get(rg, (None, None)) if rg is not None else (None, None)
            sec_id, chain = section_of(pg)
            zone, side = zone_for(chain + [title], default_zone)
            cl = clean_lines(lines[pg], noise, title)
            ctext = clean_text(cl)
            system, zone, extras, filled = keyword_fill(system, zone, ctext or text, " ".join(chain + [title]),
                                                        group_printed=rg is not None)
            area[pg] = (sec_id, system, zone, side)
            conn.execute("UPDATE pages SET rep_gr=?, system=?, zone=?, side=?, clean_json=?, clean_text=?, "
                         "systems_extra=?, filled_by=?, cat_by='rules', cat_state='ok' "
                         "WHERE source_id=? AND page=? AND COALESCE(cat_by,'')!='owner'",
                         (rg, system, zone, side, json.dumps(cl), ctext, json.dumps(extras) if extras else None,
                          ",".join(filled) or None, sid, pg))
            proc = conn.execute("SELECT id FROM procedures WHERE source_id=? AND page_from<=? AND page_to>=? "
                                "ORDER BY page_from DESC, id LIMIT 1", (sid, pg, pg)).fetchone()
            conn.execute("UPDATE figures SET section_id=?, procedure_id=?, system=?, zone=?, side=?, "
                         "cat_by=COALESCE(cat_by,'rules'), cat_state=COALESCE(cat_state,'ok') "
                         "WHERE source_id=? AND page=? AND COALESCE(cat_by,'')!='owner'",
                         (sec_id, proc[0] if proc else None, system, zone, side, sid, pg))
        # parts and where they are mentioned: legend items, the steps on their page, specs
        conn.execute("DELETE FROM part_mentions WHERE source_id=?", (sid,))
        touched: set[int] = set()
        page_parts: dict[int, list[tuple[str, int]]] = {}

        def part_id(name: str, code: str | None) -> int:
            conn.execute("INSERT OR IGNORE INTO parts(name, part_code) VALUES(?,?)", (name, code))
            return conn.execute("SELECT id FROM parts WHERE name=?", (name,)).fetchone()[0]

        for lid, pg, part, code in conn.execute("SELECT id, page, part, part_code FROM legend_items WHERE source_id=?",
                                                (sid,)).fetchall():
            name = normalise_part(part)
            if not name:
                continue
            pid = part_id(name, code)
            touched.add(pid)
            page_parts.setdefault(pg, []).append((name, pid))
            conn.execute("INSERT INTO part_mentions(part_id, target, target_id, source_id, page) VALUES(?,?,?,?,?)",
                         (pid, "legend", lid, sid, pg))
        for st_id, pg, text in conn.execute("SELECT st.id, st.page, st.text FROM steps st JOIN procedures pr "
                                            "ON pr.id=st.procedure_id WHERE pr.source_id=?", (sid,)).fetchall():
            norm = f" {normalise_part(text)} "
            for name, pid in page_parts.get(pg, []):
                if f" {name} " in norm:
                    conn.execute("INSERT INTO part_mentions(part_id, target, target_id, source_id, page) "
                                 "VALUES(?,?,?,?,?)", (pid, "step", st_id, sid, pg))
        for sp_id, pg, part in conn.execute("SELECT id, page, part FROM specs WHERE source_id=?", (sid,)).fetchall():
            r = conn.execute("SELECT id FROM parts WHERE name=?", (normalise_part(part or ""),)).fetchone()
            if r:
                conn.execute("INSERT INTO part_mentions(part_id, target, target_id, source_id, page) VALUES(?,?,?,?,?)",
                             (r[0], "spec", sp_id, sid, pg))
        for pid in touched:  # a part's area: where most of its mentions are
            best = conn.execute(
                "SELECT p.system, p.zone, p.side, COUNT(*) n FROM part_mentions m JOIN pages p "
                "ON p.source_id=m.source_id AND p.page=m.page WHERE m.part_id=? AND p.zone IS NOT NULL "
                "GROUP BY p.system, p.zone, p.side ORDER BY n DESC LIMIT 1", (pid,)).fetchone()
            if best:
                conn.execute("UPDATE parts SET system=?, zone=?, side=? WHERE id=?", (*best[:3], pid))
        conn.execute("DELETE FROM catalogue_flags WHERE source_id=? AND state='open' AND reason LIKE 'rules:%'", (sid,))
        if missing:
            conn.execute("INSERT INTO catalogue_flags(target, target_id, reason, source_id) VALUES('source',?,?,?)",
                         (sid, "rules: no repair group printed on pages " + _page_ranges(missing), sid))
        for rg in sorted(unknown):
            conn.execute("INSERT INTO catalogue_flags(target, target_id, reason, source_id) VALUES('source',?,?,?)",
                         (sid, f"rules: repair group {rg} is not in the systems table (Settings → Library)", sid))
        return len(rows)

    def catalogue_outdated(self) -> bool:
        """True when a manual's pages haven't been through the current rules pass (a store from before catalogue
        v2, or new rules): start-up runs recatalogue() in the background then."""
        with self._lock:
            v = self._db.execute("SELECT value FROM meta WHERE key='catalogue_version'").fetchone()
            stale = self._db.execute(
                "SELECT 1 FROM pages p JOIN sources s ON s.id=p.source_id WHERE s.kind='manual' AND s.status='ok' "
                "AND p.cat_state IS NULL LIMIT 1").fetchone()
        return stale is not None or v is None or v[0] != str(CATALOGUE_VERSION)

    def recatalogue(self, rel: str | None = None, on_progress: Callable[[int, int], None] | None = None) -> dict:
        """Re-run the catalogue rules pass from the store (one manual or all), one transaction per manual. Page SVGs
        and figure traces a store lacks are made when the PDF is still there; otherwise they're counted as skipped
        and the JPEG renders stay. Returns {"manuals", "pages", "svg_skipped"}."""
        conn = self._writer()
        out = {"manuals": 0, "pages": 0, "svg_skipped": 0}
        with self._write_lock:
            srcs = conn.execute("SELECT id, key, origin FROM sources WHERE kind='manual' AND status='ok'"
                                + (" AND key=?" if rel else "") + " ORDER BY key", ((rel,) if rel else ())).fetchall()
            for n, (sid, _key, origin) in enumerate(srcs, 1):
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if not self._fill_vectors(conn, sid, origin):
                        out["svg_skipped"] += 1
                    out["pages"] += self._catalogue_source(conn, sid)
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                out["manuals"] += 1
                if on_progress:
                    on_progress(n, len(srcs))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('catalogue_version', ?)",
                         (str(CATALOGUE_VERSION),))
        return out

    def vector_path(self, file: str, page: int, figure: int | None = None) -> Path | None:
        """The page's vector SVG (or, with `figure`, that figure's traced SVG) on disk; None when there is none."""
        with self._lock:
            if figure is None:
                r = self._db.execute("SELECT p.svg_sha FROM pages p JOIN sources s ON s.id=p.source_id "
                                     "WHERE s.key=? AND p.page=?", (file, page)).fetchone()
            else:
                r = self._db.execute("SELECT f.svg_sha FROM figures f JOIN sources s ON s.id=f.source_id "
                                     "WHERE s.key=? AND f.page=? AND f.idx=?", (file, page, figure)).fetchone()
        if not r or not r[0]:
            return None
        path = self.media._target("local", r[0], "svg")
        return path if path.exists() else None

    def vector_figures(self, file: str, page: int) -> list[int]:
        """Indexes of the page's figures that have a traced SVG."""
        with self._lock:
            return [i for (i,) in self._db.execute(
                "SELECT f.idx FROM figures f JOIN sources s ON s.id=f.source_id WHERE s.key=? AND f.page=? "
                "AND f.svg_sha IS NOT NULL ORDER BY f.idx", (file, page))]

    def catalogue(self, file: str | None = None, section: int | str | None = None, page: int | None = None) -> dict:
        """The manuals as a person flips through them. No arguments: every manual's table of contents
        {"manuals": [{"file", "sections": [{"id", "level", "title", "pages": [a, b], "system"}]}]}; a file: that
        manual's contents; a file and a section (id or title): its pages [{"page", "title", "system", "zone",
        "figures", "kinds"}]; a file and a page: what is on it (figures with their parts, steps, specs) and where on
        the car it is. Raises KeyError for an unknown manual, section or page."""
        with self._lock:
            db = self._db
            srcs = db.execute("SELECT id, key FROM sources WHERE kind='manual' AND status='ok'"
                              + (" AND key=?" if file else "") + " ORDER BY key", ((file,) if file else ())).fetchall()
            if file and not srcs:
                raise KeyError(file)
            if file and page is not None:
                sid = srcs[0][0]
                r = db.execute("SELECT COALESCE(title,''), system, zone, side, rep_gr FROM pages WHERE source_id=? "
                               "AND page=?", (sid, int(page))).fetchone()
                if r is None:
                    raise KeyError(f"{file} p.{page}")
                figs = []
                for fid, idx, fzone in db.execute("SELECT id, idx, zone FROM figures WHERE source_id=? AND page=? "
                                                  "ORDER BY idx", (sid, int(page))).fetchall():
                    parts = [p for (p,) in db.execute("SELECT part FROM legend_items WHERE figure_id=? ORDER BY id",
                                                      (fid,))]
                    figs.append({"idx": idx, "parts": parts, "zone": fzone})
                steps = [t for (t,) in db.execute("SELECT st.text FROM steps st JOIN procedures pr ON "
                                                  "pr.id=st.procedure_id WHERE pr.source_id=? AND st.page=? "
                                                  "ORDER BY st.procedure_id, st.idx", (sid, int(page)))]
                specs = [{"item": i, "value": v} for i, v in db.execute(
                    "SELECT item, value FROM specs WHERE source_id=? AND page=? ORDER BY id", (sid, int(page)))]
                return {"file": file, "page": int(page), "title": r[0], "system": r[1], "zone": r[2], "side": r[3],
                        "rep_gr": r[4], "figures": figs, "steps": steps, "specs": specs}
            out = []
            for sid, key in srcs:
                secs = db.execute("SELECT id, level, title, page_from, page_to FROM sections WHERE source_id=? "
                                  "ORDER BY page_from, level, id", (sid,)).fetchall()
                if file and section is not None:
                    hit = [x for x in secs if str(x[0]) == str(section)] or \
                          [x for x in secs if str(section).lower() in x[2].lower()]
                    if not hit:
                        raise KeyError(f"{file} section {section}")
                    sec = hit[0]
                    pages = []
                    for pg, title, system, zone, cj in db.execute(
                            "SELECT page, COALESCE(title,''), system, zone, clean_json FROM pages WHERE source_id=? "
                            "AND page BETWEEN ? AND ? ORDER BY page", (sid, sec[3], sec[4])).fetchall():
                        nfig = db.execute("SELECT COUNT(*) FROM figures WHERE source_id=? AND page=?",
                                          (sid, pg)).fetchone()[0]
                        kinds = sorted({ln[5] for ln in json.loads(cj or "[]") if len(ln) > 5} - {"body"})
                        if db.execute("SELECT 1 FROM specs WHERE source_id=? AND page=? LIMIT 1", (sid, pg)).fetchone():
                            kinds.append("specs")
                        pages.append({"page": pg, "title": title, "system": system, "zone": zone, "figures": nfig,
                                      "kinds": kinds})
                    return {"file": key, "section": {"id": sec[0], "title": sec[2], "pages": [sec[3], sec[4]]},
                            "pages": pages}
                sys_of = lambda pg: (db.execute("SELECT system FROM pages WHERE source_id=? AND page=?",  # noqa: E731
                                                (sid, pg)).fetchone() or [None])[0]
                out.append({"file": key, "sections": [{"id": i, "level": lv, "title": t, "pages": [a, b],
                                                       "system": sys_of(a)} for i, lv, t, a, b in secs]})
            return {"manuals": out}

    def _fill_vectors(self, conn: sqlite3.Connection, sid: int, origin: str | None) -> bool:
        """Page SVGs and figure traces a manual lacks (a store from before catalogue v2). False when some are
        missing and the PDF is gone (they stay missing; the JPEG renders are used)."""
        need = [r[0] for r in conn.execute("SELECT page FROM pages WHERE source_id=? AND svg_sha IS NULL", (sid,))]
        for fid, crop in conn.execute("SELECT id, crop_sha FROM figures WHERE source_id=? AND svg_sha IS NULL "
                                      "AND crop_sha IS NOT NULL", (sid,)).fetchall():
            path = self.media._target("local", crop, "png")
            trace = trace_figure(path.read_bytes()) if path.exists() else None
            if trace:
                conn.execute("UPDATE figures SET svg_sha=? WHERE id=?",
                             (self.media.put(trace.encode("utf-8"), "svg", "figure_svg", conn=conn), fid))
        if not need:
            return True
        if not origin or not Path(origin).exists():
            return False
        import pymupdf as fitz

        with fitz.open(origin) as doc:
            for pg in need:
                if 1 <= pg <= doc.page_count:
                    data = doc[pg - 1].get_svg_image(text_as_path=True).encode("utf-8")
                    if len(data) <= PAGE_SVG_MAX_BYTES:
                        conn.execute("UPDATE pages SET svg_sha=? WHERE source_id=? AND page=?",
                                     (self.media.put(data, "svg", "page_svg", conn=conn), sid, pg))
        return True

    # -- search -----------------------------------------------------------

    def warm(self) -> int:
        """Load the embedding model and touch the indexes now (after any running index_folder()), so the
        first question doesn't pay for them. Returns the number of chunks."""
        with self._index_lock:
            pass
        with self._search_lock:
            n = self._sdb.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if n:
            self.search("warm up")
        return n

    def _vec_candidates(self, qv: np.ndarray, n: int) -> list[int]:
        """Chunk ids nearest to `qv`: sqlite-vec KNN, or numpy over the stored embeddings in batches of 4,096
        (never every row at once) when the extension isn't loaded."""
        q = qv.astype(np.float32)
        if self.vec and _vec_table_exists(self._sdb):
            try:
                return [r[0] for r in self._sdb.execute(
                    "SELECT rowid FROM chunks_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (q.tobytes(), n))]
            except sqlite3.Error:
                pass
        best_ids = np.zeros(0, dtype=np.int64)
        best_sc = np.zeros(0, dtype=np.float32)
        last = 0
        while True:
            rows = self._sdb.execute("SELECT id, emb FROM chunks WHERE id>? AND emb IS NOT NULL ORDER BY id LIMIT 4096",
                                     (last,)).fetchall()
            if not rows:
                break
            last = rows[-1][0]
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
            sc = mat @ q
            best_ids, best_sc = np.concatenate([best_ids, ids]), np.concatenate([best_sc, sc])
            if len(best_sc) > n:
                keep = np.argpartition(-best_sc, n - 1)[:n]
                best_ids, best_sc = best_ids[keep], best_sc[keep]
        order = np.argsort(-best_sc, kind="stable")
        return [int(best_ids[i]) for i in order[:n]]

    def search(self, query: str, k: int = 8, kinds: list[str] | None = None, tiers: list[str] | None = None,
               vehicle: dict | None = None, systems: list[str] | None = None,
               zones: list[str] | None = None) -> list[Hit]:
        """Hybrid search: exact codes first (P0300, G341, part numbers), then FTS5 bm25 and the vector index
        fused with RRF; filtered by chunk kind, source tier, the vehicle's fitment and the catalogue's systems and
        zones; one hit per page. Without a zone filter, hits from the area the question names (its part names)
        come before hits from other areas of the car."""
        if not query or not query.strip():
            return []
        with self._search_lock:
            if self._sdb.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
                return []
        qv = self.embedder.embed_query(query)
        filtered = bool(kinds or tiers or vehicle or systems or zones)
        n = 100 if filtered else CANDIDATES
        fused: dict[int, float] = {}
        with self._search_lock:
            codes = _query_codes(query)
            if codes:
                marks = ",".join("?" * len(codes))
                for (cid,) in self._sdb.execute(
                        f"SELECT DISTINCT target_id FROM codes WHERE target='chunk' AND code IN ({marks})", codes):
                    fused[cid] = fused.get(cid, 0.0) + 1.0  # an exact code outranks any fused score (< 0.04)
            fq = _fts_query(query)
            if fq:
                try:
                    ids = [r[0] for r in self._sdb.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (fq, n))]
                except sqlite3.Error:
                    ids = []
                for rank, cid in enumerate(ids, 1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            for rank, cid in enumerate(self._vec_candidates(qv, n), 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            if not fused:
                return []
            ids = list(fused)
            rows = {}
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                for r in self._sdb.execute(
                        "SELECT c.id, c.source_id, c.page, c.kind, c.text, c.segment_id, s.key, s.title, s.tier, "
                        "o.name, c.ref, p.system, p.zone, p.systems_extra, c.meta_json FROM chunks c "
                        "JOIN sources s ON s.id=c.source_id "
                        "LEFT JOIN owners o ON o.id=s.owner_id LEFT JOIN pages p ON p.source_id=c.source_id AND "
                        f"p.page=c.page WHERE c.id IN ({','.join('?' * len(part))}) AND s.status='ok'", part):
                    rows[r[0]] = r
            fits: dict[int, list[dict]] = {}
            own: dict[int, list[dict]] = {}  # a chunk's own fitments win over its source's (fault-code detail)
            if vehicle:
                for sid in {r[1] for r in rows.values()}:
                    fits[sid] = [dict(zip(FITMENT_FIELDS, f)) for f in self._sdb.execute(
                        f"SELECT {', '.join(FITMENT_FIELDS)} FROM fitments WHERE target='source' AND target_id=?",
                        (sid,))]
                ref_ids = [cid for cid, r in rows.items() if r[10]]
                for i in range(0, len(ref_ids), 500):
                    part = ref_ids[i:i + 500]
                    for f in self._sdb.execute(
                            f"SELECT target_id, {', '.join(FITMENT_FIELDS)} FROM fitments WHERE target='chunk' AND "
                            f"target_id IN ({','.join('?' * len(part))})", part):
                        own.setdefault(f[0], []).append(dict(zip(FITMENT_FIELDS, f[1:])))
        best: dict[tuple, tuple[tuple, float]] = {}
        for cid, sc in sorted(fused.items(), key=lambda kv: -kv[1]):
            r = rows.get(cid)
            if r is None:  # a stale vector (the store was written without the extension)
                continue
            if kinds and r[3] not in kinds:
                continue
            if tiers and r[8] not in tiers:
                continue
            if systems and r[11] not in systems and not set(systems) & set(json.loads(r[13] or "[]")):
                continue  # an extra system (keyword layer) counts as a match too
            if zones and r[12] not in zones:
                continue
            if vehicle:
                if vehicle.get("make") and r[10] and r[10].startswith("dtc:"):
                    mk = r[10].split(":")[1]
                    if mk not in ("OBD", pack_make(vehicle["make"])):
                        continue
                if not fitment_matches(own.get(cid) or fits.get(r[1], []), vehicle):
                    continue
            where = (r[1], r[2], r[5]) if (r[2] is not None or r[5] is not None) else (r[1], r[10] or cid)
            best.setdefault(where, (r, sc))
        ranked = list(best.values())
        if not zones:  # the question's area first (stable: score order within each group); other areas after
            want = {a["zone"] for a in area_parts(self, query)}
            if want:
                ranked.sort(key=lambda rs: 1 if rs[0][12] and rs[0][12] not in want else 0)
        hits = []
        for rank, (r, sc) in enumerate(ranked[:k], 1):
            _cid, sid, page, kind, text, seg, key, title, tier, owner, ref, system, zone, extra, meta = r
            if page is not None:
                ev, cite = f"pg:{sid}:{page}", f"({key}, p.{page})"
            elif ref:
                ev, cite = ref, evidence_citation(ref)
            else:
                ev, cite = f"seg:{seg}@0", f"({title or key})"
            hits.append(Hit(rank, key, page, kind, " ".join(text.split())[:SNIPPET_CHARS], sc,
                            evidence_id=ev, source_title=title or key, tier=tier, owner=owner or "",
                            attribution=f"{owner}" if owner else "", citation=cite, system=system or "",
                            zone=zone or "", systems_extra=json.loads(extra or "[]"),
                            meta=json.loads(meta) if meta else {}))
        return hits

    # -- lookups ----------------------------------------------------------

    def page_record(self, file: str, page: int) -> dict | None:
        """What the page and figure services need for one page, from the store: the render's media path, the
        page meta, text lines with boxes, the figures with their crops. None when the page was imported
        without extras (then the services fall back to the PDF)."""
        with self._lock:
            r = self._db.execute(
                "SELECT p.source_id, p.render_sha, p.meta_json, p.lines_json, p.text FROM pages p JOIN sources s "
                "ON s.id=p.source_id WHERE s.key=? AND p.page=?", (file, page)).fetchone()
            if r is None or not r[1] or not r[2]:
                return None
            figs = self._db.execute("SELECT x, y, w, h, code, crop_sha FROM figures WHERE source_id=? AND page=? "
                                    "ORDER BY idx", (r[0], page)).fetchall()
            render = self.media.path(r[1], self._db)
            crops = [self.media.path(f[5], self._db) if f[5] else None for f in figs]
        return {"source_id": r[0], "render_sha": r[1], "render": render, "meta": json.loads(r[2]),
                "lines": json.loads(r[3] or "[]"), "text": r[4],
                "figures": [Figure(f[0], f[1], f[2], f[3], f[4] or "") for f in figs], "crops": crops}

    def _cite(self, sid: int, page: int | None) -> tuple[str, str, str]:
        """(file key, tier, citation) for a source and page."""
        r = self._db.execute("SELECT key, tier, kind FROM sources WHERE id=?", (sid,)).fetchone()
        if r is None:
            raise KeyError(sid)
        return r[0], r[1], f"({r[0]}, p.{page})" if page else f"({r[0]})"

    def open_evidence(self, evidence_id: str) -> dict:
        """The verbatim text behind an evidence id and the media that render it:
        {"id", "text", "images": [media sha], "citation", "file", "page", "tier"}. Raises KeyError."""
        kind, _, rest = (evidence_id or "").strip().partition(":")
        with self._lock:
            if kind == "pg":
                sid, _, pg = rest.partition(":")
                r = self._db.execute("SELECT text, diagram_text, render_sha FROM pages WHERE source_id=? AND page=?",
                                     (int(sid), int(pg))).fetchone()
                if r is None:
                    raise KeyError(evidence_id)
                file, tier, cite = self._cite(int(sid), int(pg))
                text = r[0] + (f"\n[Diagram text]\n{r[1]}" if r[1].strip() else "")
                return {"id": evidence_id, "text": text, "images": [r[2]] if r[2] else [], "citation": cite,
                        "file": file, "page": int(pg), "tier": tier}
            if kind == "fig":
                r = self._db.execute("SELECT source_id, page, code, crop_sha FROM figures WHERE id=?",
                                     (int(rest),)).fetchone()
                if r is None:
                    raise KeyError(evidence_id)
                legend = self._db.execute("SELECT item, part, lines FROM legend_items WHERE source_id=? AND page=? "
                                          "ORDER BY id", (r[0], r[1])).fetchall()
                file, tier, cite = self._cite(r[0], r[1])
                text = (f"Figure {r[2]}" if r[2] else "Figure") + "".join(
                    f"\n{i} - {p}" + "".join(f"\n    {ln}" for ln in (lines or "").splitlines() if ln)
                    for i, p, lines in legend)
                return {"id": evidence_id, "text": text, "images": [r[3]] if r[3] else [], "citation": cite,
                        "file": file, "page": r[1], "tier": tier}
            if kind == "tbl":
                r = self._db.execute("SELECT source_id, page, rows_json FROM tables_ WHERE id=?", (int(rest),)).fetchone()
                if r is None:
                    raise KeyError(evidence_id)
                file, tier, cite = self._cite(r[0], r[1])
                rows = json.loads(r[2])
                return {"id": evidence_id, "text": "\n".join(" | ".join(c or "" for c in row) for row in rows),
                        "rows": rows, "images": [], "citation": cite, "file": file, "page": r[1], "tier": tier}
            if kind == "spec":
                r = self._db.execute("SELECT source_id, page, item, part, value, notes, checked FROM specs WHERE id=?",
                                     (int(rest),)).fetchone()
                if r is None:
                    raise KeyError(evidence_id)
                file, tier, cite = self._cite(r[0], r[1])
                head = " - ".join(x for x in (r[2], r[3]) if x)
                text = f"{head}: {r[4]}" + (f"\n{r[5]}" if r[5] else "") + ("" if r[6] else "\n(unchecked)")
                return {"id": evidence_id, "text": text, "images": [], "citation": cite, "file": file,
                        "page": r[1], "tier": tier}
            if kind == "dtc":
                mk, _, code = rest.partition(":")
                if not code:
                    raise KeyError(evidence_id)
                got = self.lookup_dtc(code, None if mk == "OBD" else {"make": mk})
                if not (got["texts"] or got["generic"] or got["details"]):
                    raise KeyError(evidence_id)
                lines = [f"{code} ({t['make']}): {t['text']}" for t in got["texts"]]
                lines += [f"{code} (generic OBD-II): {t}" for t in got["generic"]]
                for d in got["details"]:
                    lines.append(_detail_text({**d, "code": code}) + (f"\nSource: {d['source']}" if d.get("source") else ""))
                return {"id": evidence_id, "text": "\n".join(lines), "images": [], "citation": evidence_citation(evidence_id),
                        "file": "", "page": None, "tier": "technical_reference"}
            if kind == "diag":
                table, _, rid = rest.partition(":")
                if table == "models":
                    r = self._db.execute("SELECT make, code, name, year_from, brand FROM diag_models WHERE code=?",
                                         (rid,)).fetchone()
                    text = r and f"VIN model code {r[1]}: {r[4] or ''} {r[2]} (from {r[3] or '?'})".replace("  ", " ")
                elif table in ("adaptation", "actuator", "basic_setting"):
                    r = self._db.execute(f"SELECT make, ref, name, uses FROM {table} WHERE id=?", (int(rid),)).fetchone()
                    text = r and f"{table.replace('_', ' ')} {r[1]}: {r[2]} (used by {r[3] or 0} control units)"
                elif table == "coding":
                    r = self._db.execute("SELECT make, param, bit FROM coding WHERE id=?", (int(rid),)).fetchone()
                    text = r and f"coding {r[1]}: {r[2]}"
                elif table == "coding_values":
                    r = self._db.execute("SELECT make, param, bit, byte, value FROM coding_values WHERE id=?",
                                         (int(rid),)).fetchone()
                    text = r and f"coding {r[1]} ({r[2]}), byte {r[3]}: {r[4]}"
                else:
                    r = text = None
                if not r:
                    raise KeyError(evidence_id)
                return {"id": evidence_id, "text": f"[{r[0]}] {text}", "images": [], "citation": evidence_citation(evidence_id),
                        "file": "", "page": None, "tier": "technical_reference"}
            if kind == "step":
                r = self._db.execute("SELECT p.source_id, s.page, s.text, p.title, s.idx FROM steps s JOIN procedures p "
                                     "ON p.id=s.procedure_id WHERE s.id=?", (int(rest),)).fetchone()
                if r is None:
                    raise KeyError(evidence_id)
                file, tier, cite = self._cite(r[0], r[1])
                return {"id": evidence_id, "text": f"{r[3]}, step {r[4]}: {r[2]}", "images": [], "citation": cite,
                        "file": file, "page": r[1], "tier": tier}
        raise KeyError(evidence_id)

    def lookup_dtc(self, code: str, vehicle: dict | None = None) -> dict:
        """A fault code from the diagnostic data: the make's texts (all makes when the car's make isn't known), the
        generic OBD-II text, and the detail (what sets it, enable conditions, MIL) that fits the car's engine and
        model code; detail for other engines is left out. {"code", "texts", "generic", "details", "evidence_id"}."""
        code = re.sub(r"[\s-]", "", (code or "").upper())
        mk = pack_make((vehicle or {}).get("make"))
        with self._lock:
            texts = [{"make": m, "text": t} for m, t in self._db.execute(
                "SELECT DISTINCT make, text FROM dtc WHERE code=? ORDER BY make", (code,)) if not mk or m == mk]
            generic = [t for (t,) in self._db.execute("SELECT DISTINCT text FROM obd_dtc WHERE code=?", (code,))]
            rows = self._db.execute(
                "SELECT id, make, system, model_year, engine, grp, text, monitor, criteria, threshold, enable, time, mil, "
                "procedure, ref FROM dtc_detail WHERE code=? ORDER BY id", (code,)).fetchall()
            fits = {r[0]: [dict(zip(FITMENT_FIELDS, f)) for f in self._db.execute(
                f"SELECT {', '.join(FITMENT_FIELDS)} FROM fitments WHERE target='dtc_detail' AND target_id=?", (r[0],))]
                for r in rows}
        cols = ("id", "make", "system", "model_year", "engine", "group", "text", "monitor", "criteria", "threshold",
                "enable", "time", "mil", "procedure", "source")
        details = [{k: v for k, v in zip(cols, r) if v not in (None, "")} for r in rows
                   if fitment_matches(fits[r[0]], vehicle)]
        return {"code": code, "texts": texts, "generic": generic, "details": details,
                "evidence_id": f"dtc:{mk or (texts[0]['make'] if texts else 'OBD')}:{code}"}

    def lookup_diag(self, kind: str, query: str, make: str | None = None, k: int = 10) -> list[dict]:
        """Adaptation channels, output tests, basic settings, coding parameters and values, or model codes whose
        names match the words of `query` (keyword index, ranked). Each: kind, make, ref, text, evidence_id."""
        if kind not in DIAG_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(DIAG_KINDS)}")
        fq = _fts_query(query)
        if not fq:
            return []
        mk = pack_make(make)
        rows: list = []
        with self._lock:
            for q in (fq.replace(" OR ", " "), fq):  # every word first (short names match any one word), then any
                try:
                    rows = self._db.execute(
                        "SELECT kind, make, ref, text FROM diag_fts WHERE diag_fts MATCH ? AND kind=? "
                        + ("AND make=? " if mk else "") + "ORDER BY rank LIMIT ?",
                        (q, kind, mk, k) if mk else (q, kind, k)).fetchall()
                except sqlite3.Error:
                    rows = []
                if rows:
                    break
        return [{"kind": r[0], "make": r[1], "ref": r[2], "text": r[3],
                 "evidence_id": f"diag:{r[0]}:{r[2].split(':', 1)[1]}"} for r in rows]

    def get_spec(self, query: str, vehicle: dict | None = None, k: int = 10) -> list[dict]:
        """Spec rows (values as printed) whose part, item, notes or section match the query's words, checked rows
        first. Each: evidence_id, file, page, citation, part, item, value, unit, notes, checked, tier."""
        words = [w for w in re.split(r"[\W_]+", (query or "").lower()) if len(w) > 2 or w.isdigit()]
        codes = set(_query_codes(query))
        if not words and not codes:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT sp.id, sp.source_id, sp.page, sp.item, sp.part, sp.part_code, sp.value, sp.unit, sp.notes, "
                "sp.checked, s.key, s.tier, COALESCE(se.title, '') FROM specs sp JOIN sources s ON s.id=sp.source_id "
                "LEFT JOIN sections se ON se.id=sp.section_id WHERE s.status='ok'").fetchall()
            fits = {}
            if vehicle:
                for sid in {r[1] for r in rows}:
                    fits[sid] = [dict(zip(FITMENT_FIELDS, f)) for f in self._db.execute(
                        f"SELECT {', '.join(FITMENT_FIELDS)} FROM fitments WHERE target='source' AND target_id=?", (sid,))]
        stem = lambda t: t[:-1] if t.endswith("s") and len(t) > 3 else t  # noqa: E731
        want = {stem(w) for w in words}
        scored = []
        for r in rows:
            if vehicle and not fitment_matches(fits.get(r[1], []), vehicle):
                continue
            part_words = {stem(w) for w in re.split(r"[\W_]+", f"{r[3]} {r[4]}".lower()) if w}
            other = {stem(w) for w in re.split(r"[\W_]+", f"{r[8]} {r[12]} {r[7]}".lower()) if w}
            score = 2 * len(want & part_words) + len(want & other) + (5 if r[5] and r[5] in codes else 0)
            if score:
                scored.append((score, r[9], -r[0], r))
        scored.sort(key=lambda t: (-t[0], -t[1], -t[2]))
        return [{"evidence_id": f"spec:{r[0]}", "file": r[10], "page": r[2], "citation": f"({r[10]}, p.{r[2]})",
                 "item": r[3], "part": r[4], "value": r[6], "unit": r[7], "notes": r[8], "checked": bool(r[9]),
                 "tier": r[11]} for _s, _c, _i, r in scored[:k]]

    def tables_on(self, file: str, page: int) -> list[str]:
        """Evidence ids of the tables found on a page."""
        with self._lock:
            return [f"tbl:{r[0]}" for r in self._db.execute(
                "SELECT t.id FROM tables_ t JOIN sources s ON s.id=t.source_id WHERE s.key=? AND t.page=? ORDER BY t.idx",
                (file, page))]

    def media_path(self, sha: str) -> Path:
        with self._lock:
            return self.media.path(sha, self._db)

    def page_text(self, file: str, page: int) -> tuple[str, str]:
        with self._lock:
            r = self._db.execute("SELECT p.text, p.diagram_text FROM pages p JOIN sources s ON s.id=p.source_id "
                                 "WHERE s.key=? AND p.page=?", (file, page)).fetchone()
        if r is None:
            raise KeyError((file, page))
        return r[0], r[1]

    def page_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._db.execute(
                "SELECT key, pages FROM sources WHERE kind='manual' AND status='ok' ORDER BY key").fetchall())

    def diagram_pages(self, file: str) -> set[int]:
        with self._lock:
            rows = self._db.execute("SELECT p.page FROM pages p JOIN sources s ON s.id=p.source_id "
                                    "WHERE s.key=? AND p.diagram_text<>''", (file,)).fetchall()
        return {r[0] for r in rows}

    def pdf_path(self, file: str) -> Path:
        with self._lock:
            r = self._db.execute("SELECT origin FROM sources WHERE key=? AND kind='manual'", (file,)).fetchone()
        if r is None:
            raise KeyError(file)
        return Path(r[0])

    def manuals(self) -> list[dict]:
        """Indexed manuals for the Library screen: pages, pages with diagrams (OCR text), when indexed."""
        with self._lock:
            rows = self._db.execute(
                "SELECT s.key, s.pages, s.indexed_at, (SELECT COUNT(*) FROM pages p WHERE p.source_id=s.id AND "
                "p.diagram_text<>'') FROM sources s WHERE s.kind='manual' ORDER BY s.key").fetchall()
        return [{"file": r[0], "pages": r[1], "indexed": r[2], "diagram_pages": r[3]} for r in rows]

    def stats(self) -> dict:
        with self._lock:
            q = lambda sql: self._db.execute(sql).fetchone()[0]  # noqa: E731
            return {
                "files": q("SELECT COUNT(*) FROM sources WHERE kind='manual'"),
                "pages": q("SELECT COUNT(*) FROM pages"),
                "chunks": q("SELECT COUNT(*) FROM chunks"),
                "ocr_pages": q("SELECT COUNT(*) FROM pages WHERE diagram_text<>''"),
                "last_indexed": q("SELECT MAX(indexed_at) FROM sources WHERE kind='manual'"),
                "parsers": dict(self._db.execute(
                    "SELECT COALESCE(json_extract(meta_json, '$.parser'), 'legacy'), COUNT(*) FROM sources "
                    "WHERE kind='manual' GROUP BY 1").fetchall()),
                "chunk_kinds": dict(self._db.execute(
                    "SELECT c.kind, COUNT(*) FROM chunks c JOIN sources s ON s.id=c.source_id "
                    "WHERE s.kind='manual' GROUP BY c.kind").fetchall()),
            }


def _open_v03_index(path: Path) -> sqlite3.Connection | None:
    """v0.3's index.db, if there is one to migrate from (None otherwise or when it can't be read)."""
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.execute("SELECT file, sha256 FROM files LIMIT 1").fetchall()
        return conn
    except sqlite3.Error:
        with contextlib.suppress(Exception):
            conn.close()
        return None


def _v03_rows(old: sqlite3.Connection, rel: str, sha: str | None) -> tuple[list[Page], list[Chunk], np.ndarray] | None:
    """The pages (text + OCR) and chunks (with embeddings) v0.3 indexed for this exact PDF, or None. Matched by
    file name and sha256, so a changed PDF is read afresh."""
    try:
        r = old.execute("SELECT sha256 FROM files WHERE file=?", (rel,)).fetchone()
        if r is None or not sha or r[0] != sha:
            return None
        pages = [Page(rel, pg, t, d, bool(h)) for pg, t, d, h in old.execute(
            "SELECT page, text, diagram_text, has_images FROM pages WHERE file=? ORDER BY page", (rel,))]
        rows = old.execute("SELECT page, chunk_idx, kind, text, emb FROM chunks WHERE file=? ORDER BY id",
                           (rel,)).fetchall()
    except sqlite3.Error:
        return None
    if not pages or any(len(r[4]) != EMBED_DIM * 4 for r in rows):
        return None
    chunks = [Chunk(rel, pg, ci, kind, text) for pg, ci, kind, text, _ in rows]
    embs = (np.frombuffer(b"".join(r[4] for r in rows), dtype=np.float32).reshape(len(rows), EMBED_DIM)
            if rows else np.zeros((0, EMBED_DIM), dtype=np.float32))
    return pages, chunks, embs


# ---- codes found in text (P1 Task 4 refines) ----
_DTC_RE = re.compile(r"\b([PBCU][0-3][0-9A-F]{3})\b")
_PART_CODE_RE = re.compile(r"-\s?([A-Z]{1,2}\d{1,4}[A-Z]?)\s?-")
_PART_NO_RE = re.compile(r"\b\d[A-Z0-9]{2}[ .-]?\d{3}[ .-]?\d{3}(?:[ .-]?[A-Z]{1,3})?\b")


def extract_codes(text: str) -> list[tuple[str, str]]:
    """Codes that tokenizers and embeddings handle badly, normalised (upper case, no spaces/dashes):
    fault codes (P0300), VW part codes printed between dashes (-G341-), part numbers (5Q0 615 424)."""
    out: list[tuple[str, str]] = []
    for m in _DTC_RE.finditer(text or ""):
        out.append((m.group(1), "dtc"))
    for m in _PART_CODE_RE.finditer(text or ""):
        out.append((m.group(1), "part_code"))
    for m in _PART_NO_RE.finditer(text or ""):
        code = re.sub(r"[ .-]", "", m.group(0))
        if any(c.isalpha() for c in code):  # a run of digits is a measurement or a date, not a part number
            out.append((code, "part_no"))
    return list(dict.fromkeys(out))


# ===== STORE =====
# The knowledge store (roadmap v0.4 Stage 7, spec docs/superpowers/specs/2026-12-01-knowledge-store-design.md):
# one SQLite file (carlib.db, WAL) holds every kind of car knowledge, and a content-addressed media folder holds
# the renders, figure crops and (later) video. Everything is extracted at import; question time only reads.

STORE_SCHEMA_VERSION = 2  # 2: catalogue v2 (systems, zones, parts, clean text, SVG pages)
STORE_FILE = "carlib.db"
SOURCE_TIERS = ("manual", "owner_data", "calculation", "datasheet", "technical_reference", "forum", "assumption")

_STORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS media(
    sha256 TEXT PRIMARY KEY, root TEXT NOT NULL CHECK(root IN ('local','bulk')), ext TEXT NOT NULL, mime TEXT,
    kind TEXT, bytes INTEGER, width INTEGER, height INTEGER, duration_ms INTEGER, added_at TEXT);
CREATE TABLE IF NOT EXISTS owners(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, channel TEXT, url TEXT, tier TEXT NOT NULL DEFAULT 'technical_reference',
    note TEXT);
CREATE TABLE IF NOT EXISTS consents(
    id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES owners(id), granted_at TEXT NOT NULL,
    scope TEXT NOT NULL, evidence_sha256 TEXT REFERENCES media(sha256), recorded_at TEXT, revoked_at TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS sources(
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('manual','video','diag_pack','note')),
    key TEXT NOT NULL UNIQUE,            -- manuals: the PDF's path relative to the library folder ("sub/b.pdf")
    title TEXT, owner_id INTEGER REFERENCES owners(id), tier TEXT NOT NULL DEFAULT 'manual',
    origin TEXT,                         -- file path or URL it was imported from
    sha256 TEXT, mtime REAL, pages INTEGER, consent_id INTEGER REFERENCES consents(id), published_at TEXT,
    added_at TEXT, indexed_at TEXT, status TEXT NOT NULL DEFAULT 'ok', meta_json TEXT);
CREATE INDEX IF NOT EXISTS sources_sha ON sources(sha256);
CREATE TABLE IF NOT EXISTS fitments(
    id INTEGER PRIMARY KEY, target TEXT NOT NULL, target_id INTEGER NOT NULL, make TEXT, model TEXT,
    model_code TEXT, year_from INTEGER, year_to INTEGER, engine TEXT, gearbox TEXT, market TEXT);
CREATE INDEX IF NOT EXISTS fitments_target ON fitments(target, target_id);

CREATE TABLE IF NOT EXISTS pages(
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE, page INTEGER NOT NULL,
    label TEXT, text TEXT NOT NULL, diagram_text TEXT NOT NULL, has_images INTEGER NOT NULL,
    render_sha TEXT REFERENCES media(sha256), title TEXT, meta_json TEXT, lines_json TEXT,
    PRIMARY KEY(source_id, page));
CREATE TABLE IF NOT EXISTS sections(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    parent_id INTEGER, level INTEGER NOT NULL, title TEXT NOT NULL, page_from INTEGER, page_to INTEGER);
CREATE INDEX IF NOT EXISTS sections_source ON sections(source_id, page_from);
CREATE TABLE IF NOT EXISTS figures(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, idx INTEGER NOT NULL, x REAL, y REAL, w REAL, h REAL, code TEXT,
    crop_sha TEXT REFERENCES media(sha256), title TEXT);
CREATE INDEX IF NOT EXISTS figures_page ON figures(source_id, page);
CREATE TABLE IF NOT EXISTS legend_items(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, figure_id INTEGER REFERENCES figures(id) ON DELETE CASCADE, item TEXT NOT NULL,
    part TEXT NOT NULL, part_code TEXT, lines TEXT, notes_json TEXT, torque_nm REAL);
CREATE INDEX IF NOT EXISTS legend_page ON legend_items(source_id, page);
CREATE TABLE IF NOT EXISTS specs(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, section_id INTEGER, figure_id INTEGER, item TEXT, part TEXT, part_code TEXT,
    value TEXT NOT NULL, value_num REAL, unit TEXT, notes TEXT,
    method TEXT CHECK(method IN ('legend','table','text')), checked INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS specs_source ON specs(source_id, page);
CREATE TABLE IF NOT EXISTS tables_(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, idx INTEGER NOT NULL, x REAL, y REAL, w REAL, h REAL, rows_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS procedures(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    section_id INTEGER, title TEXT NOT NULL, page_from INTEGER, page_to INTEGER);
CREATE TABLE IF NOT EXISTS steps(
    id INTEGER PRIMARY KEY, procedure_id INTEGER NOT NULL REFERENCES procedures(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, figure_id INTEGER, refs_json TEXT);

CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, page INTEGER, segment_id INTEGER, section_id INTEGER, chunk_idx INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL, emb BLOB, ref TEXT,  -- ref: the evidence id of a chunk that isn't a page (dtc:VAG:P0300)
    meta_json TEXT);  -- Docling: {"type", "bbox", "parser", "heading_path", "caption"}; NULL for older chunks
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id, page);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize="unicode61 remove_diacritics 2");
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS codes(
    code TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, target_id INTEGER NOT NULL, source_id INTEGER);
CREATE INDEX IF NOT EXISTS codes_code ON codes(code);
CREATE INDEX IF NOT EXISTS codes_source ON codes(source_id);

CREATE TABLE IF NOT EXISTS segments(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, transcript TEXT, caption TEXT,
    keyframe_sha TEXT REFERENCES media(sha256));
CREATE TABLE IF NOT EXISTS sentences(
    id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, text TEXT NOT NULL, emb BLOB);
CREATE TABLE IF NOT EXISTS scene_cuts(
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE, at_ms INTEGER NOT NULL,
    PRIMARY KEY(source_id, at_ms));
CREATE TABLE IF NOT EXISTS links(
    id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    manual_source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE, section_id INTEGER, page INTEGER,
    score REAL, cue_ms INTEGER, end_ms INTEGER,
    status TEXT NOT NULL DEFAULT 'auto' CHECK(status IN ('auto','confirmed','rejected')));

CREATE TABLE IF NOT EXISTS dtc(source_id INTEGER, make TEXT, code TEXT NOT NULL, text TEXT);
CREATE INDEX IF NOT EXISTS dtc_code ON dtc(code, make);
CREATE TABLE IF NOT EXISTS obd_dtc(source_id INTEGER, code TEXT NOT NULL, text TEXT);
CREATE TABLE IF NOT EXISTS dtc_detail(
    id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, code TEXT NOT NULL, system TEXT, model_year TEXT,
    engine TEXT, grp TEXT, text TEXT, monitor TEXT, criteria TEXT, threshold TEXT, enable TEXT, time TEXT,
    mil TEXT, procedure TEXT, ref TEXT);
CREATE INDEX IF NOT EXISTS dtc_detail_code ON dtc_detail(code, make);
CREATE TABLE IF NOT EXISTS diag_models(source_id INTEGER, make TEXT, code TEXT, name TEXT, year_from INTEGER,
    brand TEXT);
CREATE TABLE IF NOT EXISTS adaptation(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS actuator(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS basic_setting(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, ref TEXT, name TEXT,
    uses TEXT);
CREATE TABLE IF NOT EXISTS coding(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, param TEXT, bit TEXT);
CREATE TABLE IF NOT EXISTS coding_values(id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, param TEXT, bit TEXT,
    byte TEXT, value TEXT);
CREATE TABLE IF NOT EXISTS formulas(source_id INTEGER, make TEXT, tag TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS strings(source_id INTEGER, make TEXT, tag TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS strings_tag ON strings(tag, make);
CREATE TABLE IF NOT EXISTS service_procs(
    id INTEGER PRIMARY KEY, source_id INTEGER, make TEXT, slot TEXT, title TEXT, module_json TEXT, steps_json TEXT,
    requires_json TEXT, warning TEXT, models_json TEXT, verified INTEGER, ref TEXT);
CREATE TABLE IF NOT EXISTS pack_rows(source_id INTEGER NOT NULL, key TEXT NOT NULL, make TEXT, idx INTEGER NOT NULL,
    json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS pack_rows_key ON pack_rows(source_id, key, idx);
CREATE VIRTUAL TABLE IF NOT EXISTS diag_fts USING fts5(
    kind UNINDEXED, make UNINDEXED, ref UNINDEXED, text, tokenize="unicode61 remove_diacritics 2");

CREATE TABLE IF NOT EXISTS cars(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, vin TEXT, make TEXT, model TEXT, model_code TEXT, year INTEGER,
    engine TEXT, gearbox TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS car_events(
    id INTEGER PRIMARY KEY, car_id INTEGER NOT NULL REFERENCES cars(id) ON DELETE CASCADE, at TEXT NOT NULL,
    kind TEXT NOT NULL, module TEXT, payload_json TEXT, actor TEXT);

CREATE TRIGGER IF NOT EXISTS sources_video_needs_consent BEFORE INSERT ON sources
WHEN NEW.kind = 'video' AND (NEW.owner_id IS NULL OR NEW.consent_id IS NULL)
BEGIN SELECT RAISE(ABORT, 'a video source needs an owner and a permission record'); END;
CREATE TRIGGER IF NOT EXISTS sources_video_keeps_consent BEFORE UPDATE OF kind, owner_id, consent_id ON sources
WHEN NEW.kind = 'video' AND (NEW.owner_id IS NULL OR NEW.consent_id IS NULL)
BEGIN SELECT RAISE(ABORT, 'a video source needs an owner and a permission record'); END;
CREATE TABLE IF NOT EXISTS systems(rep_gr INTEGER PRIMARY KEY, name TEXT NOT NULL, default_zone TEXT);
CREATE TABLE IF NOT EXISTS parts(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, part_code TEXT, system TEXT, zone TEXT, side TEXT);
CREATE TABLE IF NOT EXISTS part_mentions(
    part_id INTEGER NOT NULL REFERENCES parts(id) ON DELETE CASCADE, target TEXT NOT NULL, target_id INTEGER,
    source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE, page INTEGER);
CREATE INDEX IF NOT EXISTS part_mentions_part ON part_mentions(part_id);
CREATE INDEX IF NOT EXISTS part_mentions_source ON part_mentions(source_id, page);
CREATE TABLE IF NOT EXISTS catalogue_flags(
    id INTEGER PRIMARY KEY, target TEXT NOT NULL, target_id INTEGER, reason TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'open' CHECK(state IN ('open','fixed','accepted')),
    source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE);
"""

# Catalogue v2 (schema 2): columns added to schema-1 tables, so a v1 store upgrades in place with every row kept.
_CATALOGUE_COLUMNS = {
    "pages": {"rep_gr": "INTEGER", "system": "TEXT", "zone": "TEXT", "side": "TEXT", "kinds_json": "TEXT",
              "summary": "TEXT", "clean_json": "TEXT", "clean_text": "TEXT", "svg_sha": "TEXT", "cat_by": "TEXT",
              "cat_state": "TEXT", "systems_extra": "TEXT", "filled_by": "TEXT"},
    "figures": {"section_id": "INTEGER", "procedure_id": "INTEGER", "system": "TEXT", "zone": "TEXT", "side": "TEXT",
                "view": "TEXT", "description": "TEXT", "svg_sha": "TEXT", "cat_by": "TEXT", "cat_state": "TEXT"},
}
CAR_ZONES = ("front", "engine_bay", "cabin", "rear", "underbody", "roof", "wheel")
CAR_SIDES = ("left", "right", "centre")
# VW repair groups ("Rep. gr. NN") -> (system, default zone). None: the group covers several areas (bonnet and rear
# lid, bumpers, lights), so section and page titles decide. A group not listed here is flagged, never guessed.
SYSTEM_SEED: dict[int, tuple[str, str | None]] = {
    0: ("Technical data", None), 1: ("Self-diagnosis", None), 10: ("Engine removal", "engine_bay"),
    13: ("Crankshaft group", "engine_bay"), 15: ("Cylinder head", "engine_bay"), 17: ("Lubrication", "engine_bay"),
    19: ("Cooling system", "engine_bay"), 20: ("Fuel supply", "underbody"), 21: ("Turbocharging", "engine_bay"),
    24: ("Fuel injection", "engine_bay"), 26: ("Exhaust", "underbody"), 27: ("Starter and generator", "engine_bay"),
    28: ("Ignition", "engine_bay"), 30: ("Clutch", "engine_bay"), 34: ("Gearbox", "engine_bay"),
    39: ("Final drive", "underbody"), 40: ("Front suspension", "wheel"), 42: ("Rear suspension", "wheel"),
    44: ("Wheels and tyres", "wheel"), 45: ("ABS", "wheel"), 46: ("Brakes mechanical", "wheel"),
    47: ("Brakes hydraulic", "wheel"), 48: ("Steering", "engine_bay"), 50: ("Body front", "front"),
    51: ("Body centre", "cabin"), 53: ("Body rear", "rear"), 55: ("Bonnet and lids", None),
    57: ("Front doors", "cabin"), 58: ("Rear doors", "cabin"), 60: ("Sunroof", "roof"), 63: ("Bumpers", None),
    64: ("Glass", None), 66: ("Exterior equipment", None), 68: ("Interior equipment", "cabin"),
    69: ("Occupant protection", "cabin"), 70: ("Interior trim", "cabin"), 72: ("Seats", "cabin"),
    80: ("Heating", "cabin"), 87: ("Air conditioning", "engine_bay"), 90: ("Instruments", "cabin"),
    92: ("Wipers and washers", "front"), 94: ("Lights", None), 97: ("Wiring", None),
}


def _add_columns(conn: sqlite3.Connection, table: str, cols: dict[str, str]) -> None:
    """Add the columns `table` doesn't have yet (ALTER TABLE ADD COLUMN); existing ones are left alone."""
    have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    for name, decl in cols.items():
        if name not in have:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


class StoreLocationError(Exception):
    """The library folder can't hold the database (a network drive or a cloud-synced folder)."""


def _load_vec(conn: sqlite3.Connection) -> bool:
    """Load the sqlite-vec extension into `conn`. False when it's missing or the build can't load extensions:
    search then falls back to numpy over the stored embeddings (read in batches)."""
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        conn.execute("SELECT vec_version()").fetchone()
        return True
    except Exception:
        return False


def vec_loaded(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT vec_version()").fetchone()
        return True
    except sqlite3.Error:
        return False


def _vec_table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunks_vec'").fetchone() is not None


def sync_vectors(conn: sqlite3.Connection, batch: int = 4096) -> int:
    """Make chunks_vec hold exactly the chunks' embeddings (it's derived data). Needed after the store was
    written by a build without the extension. Returns the number of vectors written. Caller holds any lock."""
    if not vec_loaded(conn):
        return 0
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[{EMBED_DIM}])")
    try:  # vec0's rowid shadow table: counting it doesn't scan the vectors (a full scan takes seconds at 1M rows)
        n_vec, max_vec = conn.execute("SELECT COUNT(*), COALESCE(MAX(rowid),0) FROM chunks_vec_rowids").fetchone()
    except sqlite3.Error:
        n_vec, max_vec = conn.execute("SELECT COUNT(*), COALESCE(MAX(rowid),0) FROM chunks_vec").fetchone()
    # every chunk carries its embedding (chunks.emb is never NULL for manual text), so the cheap counts compare
    n_emb, max_emb = conn.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM chunks").fetchone()
    if n_vec == n_emb and max_vec == max_emb:
        return 0
    conn.execute("BEGIN")
    try:
        conn.execute("DELETE FROM chunks_vec")
        written, last = 0, 0
        while True:
            rows = conn.execute("SELECT id, emb FROM chunks WHERE id>? AND emb IS NOT NULL ORDER BY id LIMIT ?",
                                (last, batch)).fetchall()
            if not rows:
                break
            conn.executemany("INSERT INTO chunks_vec(rowid, embedding) VALUES(?,?)", rows)
            written += len(rows)
            last = rows[-1][0]
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return written


def connect_store(path: Path) -> tuple[sqlite3.Connection, bool]:
    """Another connection to an existing store (readers and the writer each get their own, so a reader never
    waits for an import and sees the last committed state). Returns (connection, sqlite-vec loaded)."""
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
    try:
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        has_vec = _load_vec(conn)
    except BaseException:
        conn.close()
        raise
    return conn, has_vec


def open_store(path: Path) -> sqlite3.Connection:
    """Open (and create or upgrade) the knowledge store at `path`: WAL, foreign keys on, every schema-v1 table,
    FTS5 indexes kept in step with `chunks` by triggers, and the vector table when sqlite-vec loads.
    Reopening is a no-op. Autocommit mode: callers BEGIN/COMMIT their own transactions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn, has_vec = connect_store(path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_STORE_SCHEMA)
        if "ref" not in {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}:  # a store made before P2
            conn.execute("ALTER TABLE chunks ADD COLUMN ref TEXT")
        _add_columns(conn, "chunks", {"meta_json": "TEXT"})  # Docling chunk metadata (type, bbox, heading path)
        got = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        version = int(got.get("schema_version") or STORE_SCHEMA_VERSION)
        if version > STORE_SCHEMA_VERSION:
            raise StoreLocationError(f"{path} was made by a newer SmolAgent (store schema {version}); "
                                     f"this one reads schema {STORE_SCHEMA_VERSION}.")
        for table, cols in _CATALOGUE_COLUMNS.items():
            _add_columns(conn, table, cols)
        conn.executemany("INSERT OR IGNORE INTO systems(rep_gr, name, default_zone) VALUES(?,?,?)",
                         [(g, n, z) for g, (n, z) in SYSTEM_SEED.items()])
        if "schema_version" in got and version < STORE_SCHEMA_VERSION:
            conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(STORE_SCHEMA_VERSION),))
        now = datetime.now(timezone.utc).isoformat()
        for k, v in (("schema_version", str(STORE_SCHEMA_VERSION)), ("embed_model", EMBED_MODEL),
                     ("embed_dim", str(EMBED_DIM)), ("created_at", now)):
            conn.execute("INSERT OR IGNORE INTO meta VALUES(?,?)", (k, v))
        if has_vec:
            sync_vectors(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def is_network_path(p: Path) -> bool:
    """True when `p` is on a network share (UNC path, mapped network drive, NFS/SMB mount). SQLite must not be
    written over SMB: its file locking there is unreliable."""
    s = str(p)
    if s.startswith(("\\\\", "//")):
        return True
    if sys.platform == "win32":
        try:
            import ctypes

            drive = os.path.splitdrive(os.path.abspath(s))[0]
            if drive:
                return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4  # DRIVE_REMOTE
        except Exception:
            return False
        return False
    try:
        real = os.path.realpath(s)
        best, fstype = "", ""
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3 and (real == parts[1] or real.startswith(parts[1].rstrip("/") + "/")):
                    if len(parts[1]) > len(best):
                        best, fstype = parts[1], parts[2]
        return fstype in {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "9p", "afs"}
    except OSError:
        return False


def is_synced_path(p: Path) -> bool:
    """True when `p` sits inside a OneDrive (or similar) synced folder: the sync client rewrites the database's
    files behind SQLite's back."""
    real = os.path.normcase(os.path.realpath(str(p)))
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(var)
        if root:
            r = os.path.normcase(os.path.realpath(root))
            if real == r or real.startswith(r.rstrip("\\/") + os.sep):
                return True
    return False


def check_store_location(folder: Path) -> None:
    """Raise StoreLocationError, before anything is created, when `folder` can't hold the database."""
    if is_network_path(folder):
        raise StoreLocationError(
            f"The library folder {folder} is on a network drive. The database can't be written there safely "
            "(file locking over a network share is unreliable). Pick a folder on this PC; videos may live on "
            "the NAS (Video folder).")
    if is_synced_path(folder):
        raise StoreLocationError(
            f"The library folder {folder} is inside OneDrive. The sync client changes the database's files "
            "while SmolAgent has them open. Pick a folder outside OneDrive.")


_MIME = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp", "mp4": "video/mp4",
         "pdf": "application/pdf", "txt": "text/plain", "json": "application/json",
         "svg": "image/svg+xml"}


class MediaStore:
    """Content-addressed files: <root>/<sha256[:2]>/<sha256>.<ext>. Same bytes, same file. The `local` root
    holds small hot files (renders, crops, keyframes); `bulk` holds video originals (may be a NAS folder)."""

    def __init__(self, local: Path, bulk: Path | None = None) -> None:
        self.roots = {"local": Path(local), "bulk": Path(bulk) if bulk else Path(local)}

    def _target(self, root: str, sha: str, ext: str) -> Path:
        return self.roots[root] / sha[:2] / f"{sha}.{ext}"

    def _record(self, conn, sha: str, root: str, ext: str, kind: str, size: int, width=None, height=None,
                duration_ms=None) -> None:
        conn.execute("INSERT OR IGNORE INTO media(sha256, root, ext, mime, kind, bytes, width, height, duration_ms, "
                     "added_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                     (sha, root, ext, _MIME.get(ext, "application/octet-stream"), kind, size, width, height,
                      duration_ms, datetime.now(timezone.utc).isoformat()))

    def put(self, data: bytes, ext: str, kind: str, conn: sqlite3.Connection | None = None, root: str = "local",
            width: int | None = None, height: int | None = None) -> str:
        """Store `data` (if not there yet) and record it in `media` when `conn` is given. Returns its sha256."""
        ext = ext.lower().lstrip(".")
        sha = hashlib.sha256(data).hexdigest()
        out = self._target(root, sha, ext)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, out)
        if conn is not None:
            self._record(conn, sha, root, ext, kind, len(data), width, height)
        return sha

    def put_file(self, path: Path, ext: str, kind: str, conn: sqlite3.Connection | None = None,
                 root: str = "bulk", duration_ms: int | None = None) -> str:
        """Copy a (possibly large) file in by hash, streaming. Returns its sha256."""
        ext = ext.lower().lstrip(".")
        sha = _sha256(Path(path))
        out = self._target(root, sha, ext)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            shutil.copyfile(path, tmp)
            os.replace(tmp, out)
        if conn is not None:
            self._record(conn, sha, root, ext, kind, out.stat().st_size, duration_ms=duration_ms)
        return sha

    def path(self, sha: str, conn: sqlite3.Connection) -> Path:
        r = conn.execute("SELECT root, ext FROM media WHERE sha256=?", (sha,)).fetchone()
        if r is None:
            raise KeyError(sha)
        return self._target(r[0], sha, r[1])

    def read(self, sha: str, conn: sqlite3.Connection) -> bytes:
        return self.path(sha, conn).read_bytes()


# ---- specs and steps found at import (P1 Task 4) ----
SPEC_UNITS = ("Nm", "lb·ft", "lb-ft", "mm", "bar", "kPa", "°C", "ml", "L", "V", "Ω", "A")
_NUM = r"\d+(?:[.,]\d+)?"
_SPEC_RE = re.compile(
    rf"(?<![\w.,])({_NUM}(?:\s*(?:\.\.\.|…|–|-|to)\s*{_NUM})?)\s*({'|'.join(re.escape(u) for u in SPEC_UNITS)})"
    rf"(?![\w])((?:\s*\+\s*{_NUM}\s*°)*)")


def _ws(t: str) -> str:
    return " ".join((t or "").replace("­", "").split())


def _spec_values(text: str) -> list[tuple[str, float | None, str]]:
    """(value as printed, number or None for a range, unit) for every value with a unit in `text`.
    Torque-angle tails ("30 Nm + 90°") stay part of the value."""
    out = []
    for m in _SPEC_RE.finditer(text or ""):
        num, unit = m.group(1), m.group(2)
        value = text[m.start():m.end()].strip()  # verbatim, exactly as printed
        number = None if re.search(r"\.\.\.|…|–|-|to", num[1:]) else float(num.replace(",", "."))
        out.append((value, number, unit))
    return out


def extract_specs(page_text: str, legend: list["LegendItem"], tables: list[list[list[str]]]) -> list[dict]:
    """Values with units on a page, kept verbatim: from legend notes ("7 - Nut / 60 Nm"), from table rows,
    and from instruction lines ("Tightening torque: 35 Nm"). checked = 1 only when the value is found in the
    page text with whitespace normalised (the verbatim rule of extract_vw_manuals.py)."""
    page = _ws(page_text)
    out: list[dict] = []
    seen_lines: set[str] = set()
    taken: list[tuple[str, str]] = []  # (part, value) already found in the legend or a table

    def add(item, part, value, number, unit, notes, method):
        if method != "text":
            taken.append((_ws(part), value))
        part_code = (_PART_CODE_RE.search(part or "") or [None, None])[1]
        out.append({"item": item, "part": part, "part_code": part_code, "value": value, "value_num": number,
                    "unit": unit, "notes": notes, "method": method, "checked": int(_ws(value) in page)})

    for li in legend or []:
        seen_lines.add(_ws(li.name))
        for i, note in enumerate(li.notes):
            seen_lines.add(_ws(note))
            for value, number, unit in _spec_values(note):
                rest = [n for j, n in enumerate(li.notes) if j != i]
                if _ws(note) != _ws(value):
                    rest.insert(0, note)
                add(str(li.n), li.name, value, number, unit, "\n".join(rest), "legend")
    for rows in tables or []:
        for row in rows:
            cells = [_ws(c) for c in row if c and _ws(c)]
            if len(cells) < 2:
                continue
            for c in cells[1:]:
                for value, number, unit in _spec_values(c):
                    add(cells[0][:80], cells[0][:80], value, number, unit, " | ".join(cells), "table")
            seen_lines.update(cells)
    for line in (page_text or "").splitlines():
        t = _ws(line)
        if not t or t in seen_lines or len(t) > 200:
            continue
        for value, number, unit in _spec_values(t):
            if any(v == value and p and p in t for p, v in taken):  # a table row's text line, already read
                continue
            before = t[:t.find(value)].rstrip(" :–-=")
            before = re.sub(r"^[–\-•❑q]\s+", "", before)
            add("", before[:80], value, number, unit, t, "text")
    return out


_STEP_MARK = re.compile(r"^\s*[–—•-]\s+(?=\S)")


def extract_steps(lines: list[str]) -> list[str]:
    """Instruction lines ("– Remove bolts -1-.") as steps, verbatim without the leading dash; a line that
    continues an unfinished step (no closing punctuation yet) is joined to it."""
    steps: list[str] = []
    open_step = False
    for raw in lines:
        line = raw.strip()
        if not line:
            open_step = False
            continue
        if _STEP_MARK.match(line):
            steps.append(_STEP_MARK.sub("", line, count=1).strip())
            open_step = not steps[-1].endswith((".", ":", "!", "?"))
            continue
        if open_step and steps and not _ITEM_RE.match(line):
            prev = steps[-1]
            steps[-1] = prev[:-1] + line if prev.endswith(("‐", "­")) else prev + " " + line
            open_step = not steps[-1].endswith((".", ":", "!", "?"))
        else:
            open_step = False
    return steps


_LOOSE_CODE_RE = re.compile(r"[A-Z0-9]\s?\d{2}\s?[-–—]\s?[0-9OIlS]{3,5}")  # a figure code, OCR misreads included
_REF_PAGE_RE = re.compile(r"\b(?:page|p\.)\s*(\d{1,4})\b", re.I)
_REF_ARROW_RE = re.compile(r"⇒\s*(.{3,80}?)(?=\s+(?:and|or)\s+⇒|\s*⇒|[;\n]|\.\s+[A-Z]|\.?\s*$)")


def step_refs(text: str) -> list[dict]:
    """Cross-references in a step: printed pages ("see page 24") and arrow references ("⇒ Rep. gr. 46")."""
    refs = [{"page": int(m.group(1))} for m in _REF_PAGE_RE.finditer(text or "")]
    refs += [{"ref": _ws(m.group(1))} for m in _REF_ARROW_RE.finditer(text or "") if not _REF_PAGE_RE.match(m.group(1))]
    return refs


# ---- catalogue rules (catalogue v2, part 1): what a page is and where on the car ----
_REP_GR_RE = re.compile(r"(⇒\s*)?\b(?:Rep\.?\s*gr\.?|RG)\s*(\d{1,2})\b", re.I)
# (pattern, zone), checked in order on each title, most specific title first: a wheel-housing or brake title is a
# wheel job even when it says "front" or "rear"; "rear lid" is rear even though Rep. Gr. 55 also holds the bonnet.
ZONE_WORDS: list[tuple[re.Pattern, str]] = [(re.compile(p, re.I), z) for p, z in (
    (r"wheel\s*housing|wheel\s*bearing|brake\s*(?:caliper|disc|pad|carrier)|\bhub\b|strut|shock\s*absorber|"
     r"wheel\s*arch|wheel\s*bolt", "wheel"),
    (r"rear\s*lid|tailgate|\bboot\b|luggage\s*compartment|rear\s*bumper|tail\s*light|rear\s*apron|rear\s*panel",
     "rear"),
    (r"bonnet|lock\s*carrier|grille|front\s*bumper|headlight|front\s*end|front\s*apron|bumper\s*cover,\s*front",
     "front"),
    (r"dash\s*panel|\bseats?\b|door\s*trim|headliner|centre\s*console|center\s*console|instrument\s*cluster|"
     r"glove\s*box|interior", "cabin"),
    (r"sunroof|\broof\b", "roof"),
    (r"underbody|exhaust|fuel\s*tank|heat\s*shield|silencer|catalytic", "underbody"),
    (r"radiator|\bengine\b|coolant|turbo|intake\s*manifold|timing\s*(?:belt|chain)|thermostat|water\s*pump|"
     r"cylinder\s*head|oil\s*(?:pump|filter|sump)", "engine_bay"),
)]
SIDE_WORDS: list[tuple[re.Pattern, str]] = [(re.compile(p, re.I), s) for p, s in (
    (r"\bleft\b|\bLH\b", "left"), (r"\bright\b|\bRH\b", "right"))]


def repair_group(text: str) -> int | None:
    """This page's VW repair group ("Rep. gr. 19", "Rep. Gr.55", "RG 47"); a cross-reference ("⇒ Rep. gr. 26")
    names another page's group and doesn't count. None when the page prints none."""
    for m in _REP_GR_RE.finditer(text or ""):
        if not m.group(1):
            return int(m.group(2))
    return None


def zone_for(titles: list[str], default_zone: str | None) -> tuple[str | None, str | None]:
    """(zone, side) on the car from section and page titles, most general first (the last title is the most
    specific and is read first); the repair group's default zone when no title names an area."""
    zone = side = None
    for title in reversed([t for t in titles if t]):
        if zone is None:
            zone = next((z for rx, z in ZONE_WORDS if rx.search(title)), None)
        if side is None:
            side = next((sd for rx, sd in SIDE_WORDS if rx.search(title)), None)
    return (zone or default_zone, side)


# ---- keyword tags: the second layer (Stage 10b, T10b.0b, owner 2026-12-06 "option 1") ----
# The repair group and titles above decide a page's system and zone. Only where they leave a blank do words in the
# page's own text fill it (pages.filled_by says which); a page that also covers other systems gets up to two of them
# as extras (pages.systems_extra), which search can match but which never change the page's main tag or the
# picture picker. Owner edits and the vision pass win over both.
KEYWORD_TAGS_VERSION = 1

# keyword system -> (name as the catalogue writes it, default zone, words)
KEYWORD_SYSTEMS: dict[str, tuple[str, str | None, tuple[str, ...]]] = {
    "engine": ("Engine mechanical", "engine_bay", (
        "cylinder head", "cylinder block", "engine block", "crankshaft", "camshaft", "timing chain", "timing belt",
        "chain tensioner", "ribbed belt", "poly v-belt", "valve cover", "cylinder head cover", "piston",
        "connecting rod", "balance shaft", "engine mount", "engine support", "tappet", "rocker arm", "valve timing",
        "sealing flange")),
    "lubrication": ("Lubrication", "engine_bay", (
        "oil pump", "oil filter", "oil pan", "oil sump", "oil cooler", "oil pressure", "engine oil", "oil level",
        "oil drain plug", "oil separator", "crankcase ventilation")),
    "cooling": ("Cooling system", "engine_bay", (
        "radiator", "coolant", "coolant pump", "water pump", "thermostat", "coolant hose", "expansion tank",
        "coolant reservoir", "radiator fan", "cooling fan", "fan shroud", "coolant temperature", "antifreeze",
        "cooling system")),
    "fuel": ("Fuel supply", None, (
        "fuel pump", "fuel tank", "fuel filter", "fuel rail", "injector", "injection valve", "high-pressure pump",
        "high pressure pump", "fuel pressure", "fuel line", "fuel supply", "activated charcoal", "filler neck")),
    "intake": ("Turbocharging", "engine_bay", (
        "turbocharger", "turbo", "intercooler", "charge air", "charge pressure", "wastegate", "boost pressure",
        "intake manifold", "air filter", "air cleaner", "throttle valve", "throttle body", "mass air flow",
        "air mass meter", "diverter valve", "recirculating air valve")),
    "exhaust": ("Exhaust", "underbody", (
        "exhaust", "catalytic converter", "catalyst", "muffler", "silencer", "downpipe", "exhaust manifold",
        "oxygen sensor", "lambda probe", "lambda sensor", "exhaust gas recirculation", "particulate filter")),
    "starting_charging": ("Starter and generator", "engine_bay", (
        "starter", "alternator", "generator", "battery", "voltage regulator", "battery terminal")),
    "ignition": ("Ignition", "engine_bay", ("spark plug", "ignition coil", "glow plug", "knock sensor")),
    "clutch": ("Clutch", "engine_bay", (
        "clutch", "pressure plate", "clutch disc", "release bearing", "clutch slave cylinder",
        "clutch master cylinder", "dual-mass flywheel", "dual mass flywheel", "flywheel")),
    "transmission": ("Gearbox", "engine_bay", (
        "gearbox", "transmission", "dsg", "dual clutch", "selector lever", "gear selector", "shift mechanism",
        "selector mechanism", "mechatronic", "final drive", "differential", "atf", "gear oil", "selector cable")),
    "driveshafts": ("Drive shafts", "wheel", (
        "drive shaft", "driveshaft", "drive axle", "cv joint", "constant velocity joint", "propshaft", "prop shaft",
        "joint boot")),
    "suspension": ("Suspension", "wheel", (
        "shock absorber", "suspension strut", "strut", "coil spring", "control arm", "wishbone", "ball joint",
        "anti-roll bar", "stabilizer bar", "stabiliser bar", "subframe", "wheel bearing", "wheel hub",
        "coupling rod", "trailing arm", "transverse link", "wheel alignment", "camber")),
    "wheels": ("Wheels and tyres", "wheel", (
        "wheel bolt", "tyre", "tire", "tyre pressure", "tire pressure", "rim", "spare wheel", "wheel change")),
    "brakes": ("Brakes mechanical", "wheel", (
        "brake", "brakes", "caliper", "brake pad", "brake pads", "brake disc", "brake rotor", "brake fluid",
        "brake booster", "brake servo", "abs", "handbrake", "parking brake", "brake line", "brake hose",
        "brake carrier", "bleeding")),
    "steering": ("Steering", "engine_bay", (
        "steering", "tie rod", "track rod", "steering rack", "steering gear", "steering column", "steering wheel",
        "power steering")),
    "body": ("Body", None, (
        "bumper", "bonnet", "hood", "fender", "wing", "lock carrier", "grille", "radiator grille", "door",
        "tailgate", "trunk lid", "boot lid", "rear lid", "luggage compartment lid", "sunroof", "exterior mirror",
        "windscreen", "windshield", "window regulator", "sill", "wheel housing liner", "underbody", "noise insulation",
        "sealing strip", "door lock", "spoiler", "hinge")),
    "interior": ("Interior trim", "cabin", (
        "seat", "seats", "trim panel", "interior trim", "dash panel", "dashboard", "centre console", "center console",
        "headliner", "roof trim", "carpet", "glove box", "glove compartment", "airbag", "seat belt", "door trim",
        "pillar trim", "cup holder", "sun visor")),
    "hvac": ("Heating and air conditioning", None, (
        "air conditioning", "a/c compressor", "air conditioner compressor", "refrigerant", "refrigerant circuit",
        "condenser", "evaporator", "heater core", "heat exchanger", "fresh air blower", "blower", "climatronic",
        "dust and pollen filter", "pollen filter", "heater")),
    "electrical": ("Wiring", None, (
        "fuse", "relay", "wiring harness", "control unit", "headlight", "headlamp", "tail light", "tail lamp",
        "bulb", "wiper", "horn", "instrument cluster", "can bus", "earth connection", "ground connection",
        "current flow diagram")),
    "diagnostics": ("Self-diagnosis", None, (
        "fault code", "dtc", "vehicle diagnostic tester", "diagnostic tester", "guided fault finding",
        "self-diagnosis", "readiness code", "measured value")),
}
# words inside another system's phrases that would mislead on their own ("brake" in "brake light")
_KEYWORD_NOT = {"brakes": ("brake light", "brake lights", "brake light switch"),
                "cooling": ("charge air cooler", "oil cooler", "egr cooler"),
                "body": ("door contact switch",)}
KEYWORD_MIN_SCORE = 3  # word hits on a page before a keyword system counts (a passing mention isn't a topic)
KEYWORD_EXTRA_SHARE = 0.5  # an extra system needs at least half the score of the page's strongest one
KEYWORD_MAX_EXTRAS = 2


def _kw_re(words: tuple[str, ...]) -> re.Pattern:
    alts = sorted({w.lower() for w in words}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in alts) + r")(?![a-z0-9])")


_KW_RES = {tag: _kw_re(words) for tag, (_n, _z, words) in KEYWORD_SYSTEMS.items()}
_KW_NOT_RES = {tag: _kw_re(words) for tag, words in _KEYWORD_NOT.items()}


def keyword_systems(text: str, titles: str = "") -> list[tuple[str, float]]:
    """Keyword systems a page is about, strongest first: [(catalogue name, score)]. Body-text words count 1 each
    (at most 6 per system), title words 3. Only systems scoring KEYWORD_MIN_SCORE or more."""
    text, titles = (text or "").lower(), (titles or "").lower()
    out = []
    for tag, rx in _KW_RES.items():
        nx = _KW_NOT_RES.get(tag)
        t, ti = (nx.sub(" ", text), nx.sub(" ", titles)) if nx else (text, titles)
        score = min(len(rx.findall(t)), 6) + 3 * min(len(rx.findall(ti)), 2)
        if score >= KEYWORD_MIN_SCORE:
            out.append((KEYWORD_SYSTEMS[tag][0], float(score)))
    return sorted(out, key=lambda kv: -kv[1])


def keyword_zone(text: str) -> str | None:
    """The zone the page's text points to most: the zone words (ZONE_WORDS) counted over the text; at least two
    hits and more than any other zone, else None."""
    counts = {}
    for rx, z in ZONE_WORDS:
        n = len(rx.findall(text or ""))
        if n:
            counts[z] = counts.get(z, 0) + n
    if not counts:
        return None
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    if ranked[0][1] < 2 or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
        return None
    return ranked[0][0]


def keyword_fill(system: str | None, zone: str | None, text: str, titles: str = "",
                 group_printed: bool = False) -> tuple[str | None, str | None, list[str], list[str]]:
    """The second layer for one page: (system, zone, extras, filled). `system` and `zone` from the rules pass are
    kept; a blank system is filled from the keywords only when the page prints no repair group (an unknown group
    is flagged, never guessed); a blank zone from the zone words in the text, else the keyword system's usual zone.
    `extras`: up to two more keyword systems the page covers; `filled`: which fields the keywords set."""
    found = keyword_systems(text, titles)
    filled: list[str] = []
    if not system and not group_printed and found:
        system = found[0][0]
        filled.append("system")
    if not zone:
        z = keyword_zone(f"{titles}\n{text}")
        if z is None and "system" in filled:
            z = next((dz for _t, (n, dz, _w) in KEYWORD_SYSTEMS.items() if n == system), None)
        if z:
            zone = z
            filled.append("zone")
    top = found[0][1] if found else 0
    extras = [n for n, sc in found if n != system and sc >= KEYWORD_EXTRA_SHARE * top][:KEYWORD_MAX_EXTRAS]
    return system, zone, extras, filled


NOISE_MIN_SHARE = 0.30  # a running line: same text (digits ignored) at the same height on >= 30 % of the pages
NOISE_MIN_PAGES = 3
NOISE_BAND = 0.08  # ... and inside the top or bottom 8 % of the manual's text area (headers, footers, page numbers)
_WARNING_RE = re.compile(r"^\s*(?:caution|note|warning|danger|attention)\b", re.I)


def _noise_key(line: list) -> tuple[int, str]:
    return round(float(line[1]) / 6), re.sub(r"\s+", " ", re.sub(r"\d+", "", str(line[4]))).strip().lower()


def noise_keys(pages_lines: dict[int, list[list]], min_share: float = NOISE_MIN_SHARE) -> set[tuple[int, str]]:
    """Keys of running headers, footers and page numbers: lines whose text (digits ignored) sits at the same
    height (6 pt bands) on at least `min_share` of a manual's pages (and on at least 3), in the top or bottom band
    of the manual's text area. Lines are [x0, y0, x1, y1, text] in PDF points."""
    ys = [float(ln[1]) for lines in pages_lines.values() for ln in lines] + \
         [float(ln[3]) for lines in pages_lines.values() for ln in lines]
    if not ys or not pages_lines:
        return set()
    top, bottom = min(ys), max(ys)
    band = (bottom - top) * NOISE_BAND
    seen: dict[tuple[int, str], int] = {}
    for lines in pages_lines.values():
        for key in {_noise_key(ln) for ln in lines
                    if float(ln[1]) <= top + band or float(ln[3]) >= bottom - band}:
            seen[key] = seen.get(key, 0) + 1
    need = max(NOISE_MIN_PAGES, min_share * len(pages_lines))
    return {k for k, n in seen.items() if n >= need and k[1]}


def clean_lines(lines: list[list], noise: set, title: str = "") -> list[list]:
    """A page's lines without running headers, footers and page numbers, each tagged with its kind:
    heading | step | legend | note | warning | body. Returns [x0, y0, x1, y1, text, kind]."""
    out = []
    for ln in lines:
        if _noise_key(ln) in noise:
            continue
        text = str(ln[4]).strip()
        if not text:
            continue
        if title and text == title.strip():
            kind = "heading"
        elif _STEP_MARK.match(text):
            kind = "step"
        elif _ITEM_RE.match(text):
            kind = "legend"
        elif text[:1] in _CHECKBOX:
            kind = "note"
        elif _WARNING_RE.match(text):
            kind = "warning"
        else:
            kind = "body"
        out.append([*ln[:4], text, kind])
    return out


def clean_text(lines: list[list]) -> str:
    """The clean page as text, one line per line, in the order given (reading order of the text layer)."""
    return "\n".join(str(ln[4]) for ln in lines)


COMMON_PART_WORDS = frozenset({"bolt", "nut", "lock", "seal", "cover", "clip", "bracket", "screw", "washer",
                               "gasket", "o-ring", "retainer"})  # on their own they say nothing about where a part is


def normalise_part(name: str) -> str:
    """A part name as one key: lower case, part codes (-G341-) and item numbers (-1-) removed, ® and ™ removed,
    a plural "s" taken off the last word (not "ss"), whitespace collapsed."""
    t = re.sub(r"-\s*[A-Z]?\d+[A-Z]?\s*-", " ", name or "")
    t = re.sub(r"[®™]", "", t).lower()
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split(" ") if t else []
    if words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return " ".join(words)


CATALOGUE_VERSION = 2  # 2: keyword tags as a second layer (T10b.0b). bump when the rules pass changes: start-up re-catalogues every manual from the store


def _page_ranges(pages: list[int]) -> str:
    """[1, 2, 3, 7, 9, 10] -> "1-3, 7, 9-10"."""
    out, run = [], []
    for p in sorted(set(pages)):
        if run and p == run[-1] + 1:
            run.append(p)
        else:
            if run:
                out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = [p]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


PAGE_SVG_MAX_BYTES = 6_000_000  # a page SVG larger than this (huge embedded scans) keeps only the JPEG render


TRACE_UPSCALE = 2  # thin (1 px) lines are lost when traced at their own size; traced 2x larger they all survive
TRACE_THRESHOLD = 200  # grey anti-aliased line edges count as ink (measured: 100 % of line pixels kept)


def trace_figure(png: bytes) -> str | None:
    """A figure crop traced to SVG line art (vtracer, black and white), enlarged 2x first so 1-pixel lines survive,
    with a viewBox so it scales into the figure's box at the crop's own size. None when vtracer is missing or fails:
    the raster crop is then the only version."""
    try:
        import vtracer
        from PIL import Image

        img = Image.open(io.BytesIO(png)).convert("L")
        w, h = img.size
        big = img.resize((w * TRACE_UPSCALE, h * TRACE_UPSCALE), Image.LANCZOS)
        buf = io.BytesIO()
        big.save(buf, "PNG")
        cfg = vtracer.Config(clustering="bw", filter_speckle=4 * TRACE_UPSCALE, binary_threshold=TRACE_THRESHOLD,
                             mode="spline")
        out = cfg.convert_bytes(buf.getvalue())
    except Exception:  # noqa: BLE001  (a trace is a nicety)
        return None
    if not isinstance(out, str) or "<svg" not in out[:400]:
        return None
    bw, bh = w * TRACE_UPSCALE, h * TRACE_UPSCALE
    out = out.replace(f'width="{bw}" height="{bh}"', f'width="{w}" height="{h}"', 1)
    if "viewBox" not in out[:400]:  # without a viewBox the browser can't scale it into the figure's box
        out = out.replace("<svg ", f'<svg viewBox="0 0 {bw} {bh}" ', 1)
    return out


def page_extras(pdf_page, page: "Page", media: "MediaStore", media_rows: list[tuple],
                ocr: Callable[[bytes], list[str]] | None) -> dict:
    """Everything the page and figure services need for one page, made once at import: the viewer's render,
    figure boxes with their codes and analysis crops, the legend, the page meta, text lines with boxes,
    tables, specs and steps. Media files are written now; their rows go in `media_rows`."""
    def keep(data: bytes, ext: str, kind: str, w: int, h: int) -> str:
        sha = media.put(data, ext, kind)
        media_rows.append((sha, "local", ext, kind, len(data), w, h))
        return sha

    jpeg, w, h = _render_jpeg_bytes(pdf_page, PAGE_RENDER_DPI)
    render = keep(jpeg, "jpg", "render", w, h)
    # Figure codes (N46-10100) are printed inside the image. A page whose full-page OCR (extract_pages) shows
    # nothing code-like has none, so the slow per-figure corner OCR is skipped there.
    if page.diagram_text and not _LOOSE_CODE_RE.search(page.diagram_text):
        ocr = None
    figs = figure_boxes(pdf_page, ocr)
    legend = parse_legend(pdf_page, figs)
    lines = _page_lines(pdf_page)
    meta = _meta_dict(pdf_page, figs, legend, lines)
    crops, traces = [], []
    for f in figs:
        gray, png, _s = _figure_crop(pdf_page, f)
        crops.append(keep(png, "png", "figure", gray.shape[1], gray.shape[0]))
        trace = trace_figure(png)  # vector line art for zooming past the scan's own resolution (labelled a trace)
        traces.append(keep(trace.encode("utf-8"), "svg", "figure_svg", gray.shape[1], gray.shape[0]) if trace else None)
    svg = None
    try:  # the page as vector SVG: text stays text (sharp at any zoom); embedded figures keep their own resolution
        data = pdf_page.get_svg_image(text_as_path=True).encode("utf-8")  # glyph outlines: the PDF's own font
        if len(data) <= PAGE_SVG_MAX_BYTES:
            svg = keep(data, "svg", "page_svg", w, h)
    except Exception:  # the JPEG render stays the fallback
        svg = None
    tables = []
    try:  # table detection is slow (~0.3 s a page): only where several lines carry values with units
        if sum(1 for ln in page.text.splitlines() if _SPEC_RE.search(ln)) < 2:
            raise LookupError
        for t in pdf_page.find_tables().tables:
            rows = [[c if c is not None else "" for c in r] for r in t.extract()]
            if rows and any(any(c.strip() for c in r) for r in rows):
                tables.append({"bbox": [round(v, 2) for v in t.bbox], "rows": rows})
    except Exception:  # table detection is a nicety
        tables = []
    return {"render": render, "svg": svg, "traces": traces, "figures": figs, "crops": crops, "legend": legend,
            "lines": lines, "meta": meta,
            "title": meta["title"], "tables": tables,
            "specs": extract_specs(page.text, legend, [t["rows"] for t in tables]),
            "steps": extract_steps(page.text.splitlines())}


# ---- diagnostic data: the Revline pack (knowledge store P2) ----
PACK_FORMAT = "revline-pack"
PACK_TAGGED = {"dtc", "models", "adaptation", "actuator", "coding", "coding_values", "basic_setting", "formulas",
               "strings", "service_menu", "vehicle_ecus", "eculib"}  # rows carry a trailing make tag in the ALL pack
PACK_EMBED_MAKES = ("VAG",)  # fault codes of these makes (and the generic OBD-II texts) are search chunks too
DIAG_KINDS = ("adaptation", "actuator", "basic_setting", "coding", "coding_values", "models")
MAKE_GROUPS = {"VAG": ("VW", "VOLKSWAGEN", "AUDI", "SEAT", "SKODA", "ŠKODA", "CUPRA", "PORSCHE", "BENTLEY",
                       "LAMBORGHINI", "VAG"),
               "TOYOTA": ("TOYOTA", "LEXUS"), "HONDA": ("HONDA", "ACURA")}


class PackError(Exception):
    """A diagnostic pack that can't be used (unreachable, truncated, wrong checksum, wrong format)."""


def pack_make(make: str | None) -> str | None:
    """The pack's make tag for a car make ("VW" -> "VAG"), or None."""
    m = (make or "").strip().upper()
    for tag, names in MAKE_GROUPS.items():
        if m in names:
            return tag
    return m or None


def read_pack(raw: bytes, index_meta: dict | None = None) -> dict:
    """The pack as a dict, after checking its sha256 against index.json's (when given) and its format."""
    sha = hashlib.sha256(raw).hexdigest()
    want = (index_meta or {}).get("sha256")
    if want and want.lower() != sha:
        raise PackError(f"The pack's checksum doesn't match index.json (got {sha[:12]}…, expected {want[:12]}…); "
                        "it may be truncated. The previous diagnostic data was kept.")
    try:
        data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    except (OSError, EOFError, ValueError) as e:
        raise PackError(f"The pack can't be read ({_one_line(e)}); the previous diagnostic data was kept.") from e
    meta = data.get("meta") if isinstance(data, dict) else None
    if not isinstance(meta, dict) or meta.get("format") != PACK_FORMAT or int(meta.get("schema") or 0) != 1:
        raise PackError("That file isn't a Revline pack (format revline-pack, schema 1).")
    data["_sha256"] = sha
    return data


def _detail_text(d: dict) -> str:
    parts = [f"{d.get('code')} ({' '.join(x for x in (d.get('engine'), str(d.get('model_year') or '')) if x)}): "
             f"{d.get('text') or ''}".strip()]
    for k, label in (("group", "Group"), ("monitor", "Monitor"), ("criteria", "Sets when"), ("threshold", "Threshold"),
                     ("enable", "Enable conditions"), ("time", "Time"), ("mil", "MIL"), ("procedure", "Procedure")):
        if d.get(k):
            parts.append(f"{label}: {d[k]}")
    return "\n".join(parts)


def import_pack(lib: "Library", raw: bytes, index_meta: dict | None = None, origin: str = "") -> dict:
    """Import (or re-import) a Revline pack into the store in one transaction: typed tables for what the agent
    queries, every row of every key in pack_rows (so an export rebuilds the pack exactly), the names in diag_fts,
    fault-code chunks (VAG and generic) with embeddings, and engine / model-code fitments for the fault-code
    detail. A newer pack replaces the source's rows; a bad pack changes nothing. Returns a summary."""
    data = read_pack(raw, index_meta)
    meta = data["meta"]
    sha = data.pop("_sha256")
    pack_make_tag = None if str(meta.get("make", "")).upper() == "ALL" else str(meta.get("make") or "").upper()
    keys = [k for k in data if k != "meta"]

    def make_of(key: str, row) -> str | None:
        if key in PACK_TAGGED and isinstance(row, list) and pack_make_tag is None:
            return row[-1]
        return pack_make_tag or ("VAG" if key not in ("obd_dtc",) else None)

    def body(key: str, row) -> list:
        return row[:-1] if key in PACK_TAGGED and isinstance(row, list) and pack_make_tag is None else row

    # the texts to embed, made before the write transaction (embedding is the slow part)
    chunk_rows: list[tuple[str, str, str | None, dict | None]] = []  # (text, ref, kind, detail for fitments)
    for row in data.get("dtc", []):
        mk = make_of("dtc", row)
        if mk in PACK_EMBED_MAKES:
            code, text = body("dtc", row)[:2]
            chunk_rows.append((f"{code} ({mk}): {text}", f"dtc:{mk}:{code}", None))
    generic: dict[str, list[str]] = {}
    for code, text in (r[:2] for r in data.get("obd_dtc", [])):
        generic.setdefault(code, []).append(text)
    for code, texts in generic.items():
        chunk_rows.append((f"{code} (generic OBD-II): " + " / ".join(dict.fromkeys(texts)), f"dtc:OBD:{code}", None))
    for d in data.get("dtc_detail", []):
        if isinstance(d, dict) and d.get("code"):
            chunk_rows.append((_detail_text(d), f"dtc:VAG:{d['code']}", d))
    embs = lib.embedder.embed_docs([t for t, _r, _d in chunk_rows])

    conn = lib._writer()
    now = datetime.now(timezone.utc).isoformat()
    key = f"pack:{meta.get('id') or 'pack'}"
    counts: dict[str, int] = {}
    with lib._write_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            r = conn.execute("SELECT id FROM sources WHERE key=?", (key,)).fetchone()
            meta_json = json.dumps({"meta": meta, "keys": keys, "origin": origin}, ensure_ascii=False)
            if r is not None:
                sid = r[0]
                _clear_pack(conn, sid)
                conn.execute("UPDATE sources SET title=?, origin=?, sha256=?, indexed_at=?, status='ok', meta_json=? "
                             "WHERE id=?", (meta.get("title"), origin, sha, now, meta_json, sid))
            else:
                sid = conn.execute(
                    "INSERT INTO sources(kind, key, title, tier, origin, sha256, added_at, indexed_at, meta_json) "
                    "VALUES('diag_pack',?,?,'technical_reference',?,?,?,?,?)",
                    (key, meta.get("title"), origin, sha, now, now, meta_json)).lastrowid
            for k in keys:
                rows = data[k] if isinstance(data[k], list) else []
                counts[k] = len(rows)
                conn.executemany("INSERT INTO pack_rows(source_id, key, make, idx, json) VALUES(?,?,?,?,?)",
                                 ((sid, k, make_of(k, row), i, json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                                  for i, row in enumerate(rows)))  # a generator: 1.2 M strings rows aren't held twice
            _pack_typed(conn, sid, data, make_of, body)
            # fault-code chunks: exact codes through the codes table, meaning through the vector index
            with_vec = vec_loaded(conn) and _vec_table_exists(conn)
            for j, (text, ref, detail) in enumerate(chunk_rows):
                emb = embs[j].astype(np.float32).tobytes()
                cid = conn.execute("INSERT INTO chunks(source_id, kind, text, emb, ref) VALUES(?, 'dtc', ?, ?, ?)",
                                   (sid, text, emb, ref)).lastrowid
                if with_vec:
                    conn.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES(?,?)", (cid, emb))
                conn.execute("INSERT INTO codes(code, kind, target, target_id, source_id) VALUES(?, 'dtc', 'chunk', ?, ?)",
                             (ref.rsplit(":", 1)[-1], cid, sid))
                for f in _detail_fitments(detail):
                    _insert_fitment(conn, "chunk", cid, f)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    return {"source": key, "version": meta.get("version"), "sha256": sha, "counts": counts,
            "chunks": len(chunk_rows), "title": meta.get("title")}


def _detail_fitments(d: dict | None) -> list[Fitment]:
    if not d:
        return []
    models = [m for m in (d.get("models") or []) if isinstance(m, str)] or [None]
    if not d.get("engine") and models == [None]:
        return []
    return [Fitment(make="VAG", engine=d.get("engine") or None, model_code=m) for m in models]


def _insert_fitment(conn, target: str, target_id: int, f: Fitment) -> None:
    conn.execute("INSERT INTO fitments(target, target_id, make, model, model_code, year_from, year_to, engine, gearbox, "
                 "market) VALUES(?,?,?,?,?,?,?,?,?,?)", (target, target_id, f.make, f.model, f.model_code, f.year_from,
                                                         f.year_to, f.engine, f.gearbox, f.market))


def _clear_pack(conn, sid: int) -> None:
    if vec_loaded(conn) and _vec_table_exists(conn):
        conn.execute("DELETE FROM chunks_vec WHERE rowid IN (SELECT id FROM chunks WHERE source_id=?)", (sid,))
    conn.execute("DELETE FROM fitments WHERE target='chunk' AND target_id IN (SELECT id FROM chunks WHERE source_id=?)",
                 (sid,))
    conn.execute("DELETE FROM fitments WHERE target='dtc_detail' AND target_id IN "
                 "(SELECT id FROM dtc_detail WHERE source_id=?)", (sid,))
    conn.execute("DELETE FROM diag_fts WHERE rowid IN (SELECT rowid FROM diag_fts WHERE ref LIKE ?)", (f"{sid}:%",))
    for t in ("chunks", "codes", "pack_rows", "dtc", "obd_dtc", "dtc_detail", "diag_models", "adaptation", "actuator",
              "basic_setting", "coding", "coding_values", "formulas", "strings", "service_procs"):
        conn.execute(f"DELETE FROM {t} WHERE source_id=?", (sid,))


def _pack_typed(conn, sid: int, data: dict, make_of, body) -> None:
    rows = lambda k: [(make_of(k, r), body(k, r)) for r in data.get(k, []) if isinstance(r, list)]  # noqa: E731
    conn.executemany("INSERT INTO dtc(source_id, make, code, text) VALUES(?,?,?,?)",
                     [(sid, mk, b[0], b[1]) for mk, b in rows("dtc") if len(b) >= 2])
    conn.executemany("INSERT INTO obd_dtc(source_id, code, text) VALUES(?,?,?)",
                     [(sid, r[0], r[1]) for r in data.get("obd_dtc", []) if isinstance(r, list) and len(r) >= 2])
    conn.executemany("INSERT INTO diag_models(source_id, make, code, name, year_from, brand) VALUES(?,?,?,?,?,?)",
                     [(sid, mk, b[0], b[1], b[2] if len(b) > 2 else None, b[3] if len(b) > 3 else None)
                      for mk, b in rows("models") if len(b) >= 2])
    fts: list[tuple] = []
    for k in ("adaptation", "actuator", "basic_setting"):
        for mk, b in rows(k):
            if len(b) < 2:
                continue
            rid = conn.execute(f"INSERT INTO {k}(source_id, make, ref, name, uses) VALUES(?,?,?,?,?)",
                               (sid, mk, str(b[0]), str(b[1]), b[2] if len(b) > 2 else None)).lastrowid
            fts.append((k, mk, f"{sid}:{rid}", f"{b[0]} {b[1]}" if k == "basic_setting" else str(b[1])))
    for mk, b in rows("coding"):
        if len(b) >= 2:
            rid = conn.execute("INSERT INTO coding(source_id, make, param, bit) VALUES(?,?,?,?)",
                               (sid, mk, str(b[0]), str(b[1]))).lastrowid
            fts.append(("coding", mk, f"{sid}:{rid}", f"{b[0]} {b[1]}"))
    for mk, b in rows("coding_values"):
        if len(b) >= 4:
            rid = conn.execute("INSERT INTO coding_values(source_id, make, param, bit, byte, value) VALUES(?,?,?,?,?,?)",
                               (sid, mk, str(b[0]), str(b[1]), b[2], str(b[3]))).lastrowid
            fts.append(("coding_values", mk, f"{sid}:{rid}", f"{b[0]} {b[1]} {b[3]}"))
    for mk, b in rows("models"):
        if len(b) >= 2:
            fts.append(("models", mk, f"{sid}:{b[0]}", f"{b[0]} {b[1]} {b[3] if len(b) > 3 and b[3] else ''}".strip()))
    conn.executemany("INSERT INTO diag_fts(kind, make, ref, text) VALUES(?,?,?,?)", fts)
    for k in ("formulas", "strings"):
        conn.executemany(f"INSERT INTO {k}(source_id, make, tag, text) VALUES(?,?,?,?)",
                         ((sid, make_of(k, r), body(k, r)[0], body(k, r)[1]) for r in data.get(k, [])
                          if isinstance(r, list) and len(body(k, r)) >= 2))
    for d in data.get("dtc_detail", []):
        if not isinstance(d, dict) or not d.get("code"):
            continue
        did = conn.execute(
            "INSERT INTO dtc_detail(source_id, make, code, system, model_year, engine, grp, text, monitor, criteria, "
            "threshold, enable, time, mil, procedure, ref) VALUES(?, 'VAG', ?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, d["code"], d.get("system"), str(d.get("model_year") or ""), d.get("engine"), d.get("group"),
             d.get("text"), d.get("monitor"), d.get("criteria"), d.get("threshold"), d.get("enable"), d.get("time"),
             d.get("mil"), d.get("procedure"), d.get("source"))).lastrowid
        for f in _detail_fitments(d):
            _insert_fitment(conn, "dtc_detail", did, f)
    for s in data.get("service", []):
        if isinstance(s, dict):
            conn.execute("INSERT INTO service_procs(source_id, make, slot, title, module_json, steps_json, requires_json, "
                         "warning, models_json, verified, ref) VALUES(?, 'VAG', ?,?,?,?,?,?,?,?,?)",
                         (sid, s.get("slot"), s.get("title"), json.dumps(s.get("module")), json.dumps(s.get("steps")),
                          json.dumps(s.get("requires")), s.get("warning"), json.dumps(s.get("models")),
                          int(bool(s.get("verified"))), s.get("source")))


def export_pack(lib: "Library", source: str = "pack:all") -> tuple[bytes, dict]:
    """Rebuild a pack (gzip JSON) from the store, exactly as imported (P4 extends this for Revline)."""
    with lib._lock:
        r = lib._db.execute("SELECT id, meta_json FROM sources WHERE key=?", (source,)).fetchone()
        if r is None:
            raise KeyError(source)
        info = json.loads(r[1])
        out = {"meta": info["meta"]}
        for k in info["keys"]:
            out[k] = [json.loads(j) for (j,) in lib._db.execute(
                "SELECT json FROM pack_rows WHERE source_id=? AND key=? ORDER BY idx", (r[0], k))]
    raw = gzip.compress(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 9)
    return raw, {**info["meta"], "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


# ---- the linked pack source (folder, address or GitHub release) ----
GITHUB_API = "https://api.github.com"
PACK_TOKEN_USER = "github-pack"


def pack_token() -> str | None:
    """The read-only GitHub token for a private pack repo (Windows Credential Manager), or None."""
    try:
        tok = keyring.get_password("SmolAgent", PACK_TOKEN_USER) or None
    except Exception:  # noqa: BLE001
        return None
    TELEMETRY.add_secret(tok)
    return tok


def set_pack_token(tok: str) -> None:
    if tok:
        TELEMETRY.add_secret(tok)
        keyring.set_password("SmolAgent", PACK_TOKEN_USER, tok)
    else:
        with contextlib.suppress(Exception):
            keyring.delete_password("SmolAgent", PACK_TOKEN_USER)


@dataclass
class PackCheck:
    version: str
    sha256: str
    changed: bool
    url: str = ""
    meta: dict = field(default_factory=dict)


class PackSource:
    """Where the diagnostic pack comes from: a folder (the decode repo's out/packs), an address (any index.json
    URL, e.g. what serve-packs.bat prints) or a GitHub release (owner/repo, tag latest). Only index.json is read
    to check for a new version; the pack is downloaded only when its sha256 changed."""

    def __init__(self, kind: str, where: str, token: str | None = None, get: Callable | None = None,
                 api: str = GITHUB_API) -> None:
        if kind not in ("folder", "address", "github"):
            raise PackError("Choose where the diagnostic pack comes from: a folder, an address or a GitHub release.")
        if not (where or "").strip():
            raise PackError("Enter the pack's folder, address or GitHub repository.")
        self.kind, self.where, self.token, self.api = kind, where.strip(), token, api.rstrip("/")
        self.get = get or requests.get
        self._assets: dict[str, str] = {}

    def _http(self, url: str, binary: bool = False, asset: bool = False):
        headers = {"User-Agent": WEB_UA}
        if self.kind == "github":
            headers["Accept"] = "application/octet-stream" if asset else "application/vnd.github+json"
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
        try:
            r = self.get(url, headers=headers, timeout=60)
        except requests.RequestException as e:
            raise PackError(f"Couldn't reach {url.split('?')[0]}: {_one_line(e)}") from e
        if r.status_code in (401, 403, 404) and self.kind == "github":
            raise PackError(f"GitHub said {r.status_code} for {self.where}: check the repository name and the token "
                            "(a fine-grained token with read access to Contents).")
        if r.status_code >= 400:
            raise PackError(f"{url.split('?')[0]} answered {r.status_code}.")
        return r.content if binary else r.json()

    def _index_and_base(self) -> tuple[dict | None, str]:
        if self.kind == "folder":
            p = Path(self.where)
            if p.is_file():
                return None, str(p)
            idx = p / "index.json"
            if not idx.is_file():
                raise PackError(f"No index.json in {p}. Pick the decode repo's out\\packs folder.")
            return json.loads(idx.read_text("utf-8")), str(p)
        if self.kind == "address":
            if self.where.endswith(".pack"):
                return None, self.where
            return self._http(self.where), self.where.rsplit("/", 1)[0]
        rel = self._http(f"{self.api}/repos/{self.where}/releases/tags/latest")
        self._assets = {a["name"]: a["url"] for a in rel.get("assets", []) if a.get("name") and a.get("url")}
        if "index.json" in self._assets:
            return json.loads(self._http(self._assets["index.json"], binary=True, asset=True)), ""
        return None, ""

    def check(self, have_sha: str | None) -> PackCheck:
        idx, base = self._index_and_base()
        packs = [p for p in (idx or {}).get("packs", []) if p.get("format") == PACK_FORMAT]
        meta = next((p for p in packs if p.get("id") == "all"), packs[0] if packs else {})
        url = meta.get("url") or "revline-all.pack"
        if self.kind == "folder":
            full = base if base.endswith(".pack") else str(Path(base) / url)
        elif self.kind == "address":
            full = base if base.endswith(".pack") else f"{base}/{url}"
        else:
            if url not in self._assets:
                raise PackError(f"The latest release of {self.where} has no {url}.")
            full = self._assets[url]
        sha = meta.get("sha256") or ""
        if not sha and self.kind == "folder":
            sha = _sha256(Path(full))
        changed = not sha or sha != (have_sha or "")
        return PackCheck(str(meta.get("version") or ""), sha, changed, full, meta)

    def fetch(self, check: PackCheck) -> bytes:
        if self.kind == "folder":
            raw = Path(check.url).read_bytes()
        else:
            raw = self._http(check.url, binary=True, asset=self.kind == "github")
        if check.meta.get("size") and len(raw) != int(check.meta["size"]):
            raise PackError(f"The pack download was cut short ({len(raw):,} of {int(check.meta['size']):,} bytes); "
                            "the previous diagnostic data was kept.")
        return raw


# ===== AGENT =====
import keyring  # noqa: E402
import requests  # noqa: E402


class Tool:
    """A store tool: name, description, inputs (v0.3 shape) and forward(**args) -> str. The agent loop wraps it
    as an AgentTool (store_tools)."""
    name = ""
    description = ""
    inputs: dict = {}
    output_type = "string"

    def __init__(self) -> None:
        pass


SYSTEM_PROMPT = """You are a repair-manual assistant. Answer only from the user's PDF manuals using your tools.
1. Decide if the question is a DIAGNOSIS (symptom/fault code) or a HOW-TO (a job to do).
2. Search with 2-3 different phrasings: include part names, component codes, fault codes and synonyms.
3. Before writing steps, open the most relevant pages with read_page.
4. DIAGNOSIS answer: "Likely causes", most likely first, each with the checks to do.
   HOW-TO answer: numbered steps, then tools/parts if the manual lists them.
5. Cite every point as (File.pdf, p.N) using the exact file names from the tools.
6. If the manuals don't cover it, say so and list what you searched for.
7. If you add anything from general knowledge, label it "(general knowledge)".
8. For torques, sizes and capacities use get_spec (values exactly as printed, figure legends included), then
   open the page it cites. open reads any evidence id the tools give you (pg:, fig:, tbl:, spec:, step:, dtc:).
9. For a fault code use lookup_dtc (decoded diagnostic data); the manuals still come first for procedures.
10. Never do arithmetic or unit conversions in your head: use calculate, and engineering for engine formulas
    (airflow, pressure ratio, power, injectors, temperatures, gearing, compression). Show the inputs you used and
    label results "(calculation)"; label assumed inputs as assumptions."""


READ_PAGE_MAX_CHARS = 6000
TRUNCATED_MARK = "\n[…truncated]"


# Search keeps to one area of the car (Stage 10b, T10b.0a, owner 2026-12-06), on the catalogue's zones and systems:
# the area the search words name, else the area of the user's question (follow-ups inherit it). Pages with no area
# are always kept; when nothing in the area matches, every area is shown and the result says so.
NEIGHBOUR_ZONES = {"engine_bay": ("front",), "front": ("engine_bay",)}  # radiator jobs pass the lock carrier


def zone_label(zone: str) -> str:
    return (zone or "").replace("_", " ")


def text_area(library, text: str) -> dict | None:
    """The car area a search or question is about: a catalogued part it names (system and zone), else a zone
    word ("radiator", "rear lid", "bonnet"). {"system", "zone", "part"} or None."""
    text = (text or "")[:2000]
    if not text.strip():
        return None
    got = None
    try:
        got = area_for(library, text)
    except Exception:  # a stand-in library without the catalogue
        got = None
    if got and got.get("zone"):
        return {"system": got.get("system"), "zone": got["zone"], "part": got.get("part")}
    zone, _side = zone_for([text], None)
    return {"system": None, "zone": zone, "part": None} if zone else None


def question_area(library, questions: list[str]) -> dict | None:
    """The area of the newest user message that names one (newest first, at most 3): a follow-up such as "what
    torque for that one?" keeps the area of the question before it."""
    for q in (questions or [])[:3]:
        got = text_area(library, q)
        if got:
            return got
    return None


def _match_area(h, zones: set[str], systems: set[str], also: set[str] = frozenset()) -> bool | None:
    """True when a hit is in the wanted area, False when it is in another, None when its page has no area. A page
    whose main system or one of its extra systems is in `systems` matches; so does one in `also` (the system of
    the part the search names) whatever its zone."""
    hz, hs = getattr(h, "zone", "") or "", getattr(h, "system", "") or ""
    mine = {hs} | set(getattr(h, "systems_extra", None) or [])
    if also and mine & also:
        return True
    if systems:
        if not hs and not mine - {""}:
            return None
        if not mine & systems:
            return False
    if zones:
        if not hz:
            return None if not systems else True
        return hz in zones
    return True


class SearchManualsTool(Tool):
    name = "search_manuals"
    description = ("Search the user's repair manuals. Returns numbered hits as: [n] (File.pdf, p.N) [text|diagram|table|figure] "
                   "[source tier · evidence id] [system · zone] [§ section] snippet. A table hit holds the table as "
                   "Markdown with its caption. Cite pages exactly as written there: (File.pdf, p.N). Results keep to the area of the car the search words (or the question) are "
                   "about; the last line says which and how many pages from other areas were left out. For a job "
                   'step in another area, name it in the query or pass zone (e.g. "front" for the lock carrier on a '
                   'radiator job); zone="all" shows every area.')
    inputs = {
        "query": {"type": "string", "description": "What to look for: part names, component codes, fault codes, synonyms."},
        "k": {"type": "integer", "description": "Max number of hits (default 8).", "nullable": True},
        "zone": {"type": "string", "nullable": True, "description":
                 "Area of the car to keep to: " + ", ".join(CAR_ZONES) + '; "all" for every area. Leave out to use '
                 "the area the search words or the question name."},
        "system": {"type": "string", "nullable": True, "description":
                   'A repair-group system to keep to, as shown on hits (e.g. "Cooling system", "Body front"), or a '
                   "repair group number."},
    }
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def _systems(self, system) -> set[str]:
        if system is None or str(system).strip() == "":
            return set()
        out = set()
        for raw in re.split(r"[,;/|]", str(system)):
            w = raw.strip()
            if not w or w.lower() in ("all", "any"):
                continue
            if w.isdigit() and int(w) in SYSTEM_SEED:
                out.add(SYSTEM_SEED[int(w)][0])
            else:
                hit = next((n for n, _z in SYSTEM_SEED.values() if n.lower() == w.lower()), None)
                out.add(hit or w)
        return out

    def forward(self, query: str, k: int | None = None, zone: str | None = None, system: str | None = None,
                questions: list[str] | None = None) -> str:
        """`questions`: the user's messages, newest first (the loop passes them); their area is used when the
        search words name none."""
        k = int(k or 8)
        everything = str(zone or "").strip().lower() in ("all", "any", "*")
        systems = self._systems(system)
        zones: set[str] = set()
        also: set[str] = set()
        why = "as asked"
        if not everything and zone and str(zone).strip().lower().replace(" ", "_") in CAR_ZONES:
            zones = {str(zone).strip().lower().replace(" ", "_")}
        elif not everything and not systems:
            area = text_area(self.library, query)
            why = "from the search words"
            if area is None and questions:
                area, why = question_area(self.library, questions), "from the question"
            if area:
                zones = {area["zone"], *NEIGHBOUR_ZONES.get(area["zone"], ())}
                also = {area["system"]} if area.get("system") else set()
        if not (zones or systems):
            hits = self.library.search(query, k=k)
            hidden, relaxed = 0, False
        else:
            pool = list(self.library.search(query, k=max(3 * k, 24)))
            verdict = [_match_area(h, zones, systems, also) for h in pool]
            if any(v is True for v in verdict):
                keep = [h for h, v in zip(pool, verdict) if v is not False]
                hidden, relaxed = sum(1 for v in verdict if v is False), False
                if len(keep) < k:  # fill from the area itself (the pool is the top hits over every area)
                    seen = {(h.file, h.page, h.evidence_id) for h in keep}
                    try:
                        more = self.library.search(query, k=k, zones=sorted(zones) or None,
                                                   systems=sorted(systems) or None)
                    except TypeError:
                        more = []
                    keep += [h for h in more if (h.file, h.page, h.evidence_id) not in seen]
                hits = keep[:k]
                for i, h in enumerate(hits, 1):
                    h.rank = i
            else:
                hits, hidden, relaxed = pool[:k], 0, True
        if not hits:
            return f'No matches for "{query}".'
        def area_tag(h) -> str:
            parts = [x for x in (h.system, h.zone) if x]
            extra = getattr(h, "systems_extra", None) or []
            if extra:
                parts.append("also " + ", ".join(extra))
            return f" [{' · '.join(parts)}]" if parts else ""

        def where_tag(h) -> str:  # Docling: the section a chunk sits in, so a table or figure can be cited by it
            hp = (getattr(h, "meta", None) or {}).get("heading_path") or []
            return f" [§ {' > '.join(hp[-3:])}]" if hp else ""

        lines = [f"[{h.rank}] {h.citation or f'({h.file}, p.{h.page})'} [{h.kind}] [{h.tier} · {h.evidence_id}]"
                 + area_tag(h) + where_tag(h) + f" {h.snippet}" for h in hits]
        wanted = ", ".join(sorted(systems) + [zone_label(z) for z in sorted(zones)])
        if relaxed:
            lines.append(f"(Nothing matched in {wanted}, so every area of the car is shown.)")
        elif zones or systems:
            lines.append(f"(Kept to area: {wanted}, {why}." + (
                f" {hidden} page{'s' if hidden != 1 else ''} from other areas left out;" if hidden else "")
                + ' zone="all" shows every area.)')
        return "\n".join(lines)


def _resolve_file(pc: dict[str, int], name: str) -> str | None:
    if name in pc:
        return name
    want = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for key in sorted(pc):
        if key.rsplit("/", 1)[-1].lower() == want:
            return key
    return None


class ReadPageTool(Tool):
    name = "read_page"
    description = ("Read the full text of one manual page (including text recognised from diagrams). "
                   "The first line is the page's citation: (File.pdf, p.N).")
    inputs = {
        "file": {"type": "string", "description": "Exact file name as returned by search_manuals or list_manuals."},
        "page": {"type": "integer", "description": "1-based page number."},
    }
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, file: str, page: int) -> str:
        pc = self.library.page_counts()
        key = _resolve_file(pc, file)
        try:
            if key is None:
                raise KeyError(file)
            text, diagram = self.library.page_text(key, int(page))
        except KeyError:
            known = ", ".join(sorted(pc)) or "(none)"
            return f'No page {page} in "{file}". Known manuals: {known}'
        out = f"({key}, p.{int(page)})\n{text}"
        if diagram.strip():
            out += f"\n[Diagram text]\n{diagram}"
        if len(out) > READ_PAGE_MAX_CHARS:  # keep one huge page from flooding the model's context
            out = out[:READ_PAGE_MAX_CHARS] + TRUNCATED_MARK
        return out


class CatalogueTool(Tool):
    name = "catalogue"
    description = ("Browse the manuals like a book: no arguments for the table of contents; file and section for "
                   "its pages; file and page for what is on that page (figures, parts, steps, specs) and where on the "
                   "car it is (system and zone). Use it to check you are in the right area of the car.")
    inputs = {
        "file": {"type": "string", "description": "A manual's file name (from the table of contents).", "nullable": True},
        "section": {"type": "string", "description": "A section id or title from the table of contents.",
                    "nullable": True},
        "page": {"type": "integer", "description": "A page number in that manual.", "nullable": True},
    }
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, file: str | None = None, section: str | None = None, page: int | None = None) -> str:
        try:
            got = self.library.catalogue(file=file or None, section=section or None,
                                         page=int(page) if page not in (None, "") else None)
        except (KeyError, ValueError) as e:
            return f"Not in the catalogue: {e}. Call catalogue with no arguments for the table of contents."
        area = lambda d: " · ".join(str(x) for x in (d.get("system"), d.get("zone"), d.get("side")) if x)  # noqa: E731
        if "manuals" in got:
            lines = []
            for m in got["manuals"]:
                lines.append(m["file"])
                lines += [f"{'  ' * s['level']}[{s['id']}] {s['title']} (p.{s['pages'][0]}–{s['pages'][1]})"
                          + (f" [{s['system']}]" if s["system"] else "") for s in m["sections"]]
            out = "\n".join(lines) or "No manuals in the library."
        elif "pages" in got:
            out = "\n".join([f"{got['file']}: {got['section']['title']}"] +
                            [f"p.{p['page']} {p['title']} [{area(p)}] figures: {p['figures']}"
                             + (f" ({', '.join(p['kinds'])})" if p["kinds"] else "") for p in got["pages"]])
        else:
            lines = [f"({got['file']}, p.{got['page']}) {got['title']} [{area(got)}]"]
            lines += [f"Figure {f['idx'] + 1}: " + (", ".join(f["parts"]) or "no legend") for f in got["figures"]]
            lines += ["Step: " + t for t in got["steps"]]
            lines += [f"Spec item {sp['item']}: {sp['value']}" for sp in got["specs"]]
            out = "\n".join(lines)
        return out[:READ_PAGE_MAX_CHARS] + (TRUNCATED_MARK if len(out) > READ_PAGE_MAX_CHARS else "")


class OpenEvidenceTool(Tool):
    name = "open"
    description = ("Open one piece of evidence by its id from search_manuals or get_spec: a page (pg:..), a figure "
                   "and its legend (fig:..), a table (tbl:..), a spec (spec:..) or a procedure step (step:..). "
                   "The first line is the citation to use.")
    inputs = {"evidence_id": {"type": "string", "description": "An evidence id such as pg:3:41 or spec:120."}}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, evidence_id: str) -> str:
        try:
            ev = self.library.open_evidence(str(evidence_id))
        except (KeyError, ValueError):
            return f'No evidence "{evidence_id}". Use an id from search_manuals or get_spec.'
        out = f"[{ev['tier']}] {ev['citation']}\n{ev['text']}"
        if len(out) > READ_PAGE_MAX_CHARS:
            out = out[:READ_PAGE_MAX_CHARS] + TRUNCATED_MARK
        return out


class GetSpecTool(Tool):
    name = "get_spec"
    description = ("Look up specification values (torques, sizes, capacities, pressures) exactly as printed in the "
                   "manuals, including values shown only in figure legends. Each line: [tier] (File.pdf, p.N) "
                   "part: value, notes, evidence id. Values marked unchecked weren't found in the page text: open "
                   "the page before using them.")
    inputs = {"query": {"type": "string", "description": "The part or job, e.g. 'brake caliper guide pin bolt'."}}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, query: str) -> str:
        rows = self.library.get_spec(query)
        if not rows:
            return f'No specs found for "{query}". Try search_manuals.'
        return "\n".join(
            f"[{r['tier']}] {r['citation']} {' - '.join(x for x in (r['item'], r['part']) if x)}: {r['value']}"
            + (f" ({' / '.join(ln for ln in (r['notes'] or '').splitlines() if ln)[:160]})" if r["notes"] else "")
            + ("" if r["checked"] else " [unchecked]") + f" {r['evidence_id']}" for r in rows)


class GetTableTool(Tool):
    name = "get_table"
    description = "Read a table found in the manuals, row by row, by its evidence id (tbl:..)."
    inputs = {"evidence_id": {"type": "string", "description": "A table's evidence id, e.g. tbl:12."}}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, evidence_id: str) -> str:
        if not str(evidence_id).startswith("tbl:"):
            return "get_table takes a table id (tbl:..). Use open for other evidence."
        return OpenEvidenceTool(self.library).forward(evidence_id)


class LookupDtcTool(Tool):
    name = "lookup_dtc"
    description = ("Look up a fault code (DTC) in the decoded diagnostic data: the make's text, the generic OBD-II "
                   "text and, for VW, the detail that sets it (criteria, enable conditions, MIL) for the car's engine "
                   "code. Cite it as (Diagnostic data: VAG fault codes).")
    inputs = {"code": {"type": "string", "description": "The fault code, e.g. P0300 or P0171."},
              "engine": {"type": "string", "description": "The car's engine code, e.g. CBFA (optional).",
                         "nullable": True},
              "make": {"type": "string", "description": "The car's make, e.g. VW (optional).", "nullable": True}}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, code: str, engine: str | None = None, make: str | None = None) -> str:
        vehicle = {k: v for k, v in (("engine", engine), ("make", make)) if v}
        got = self.library.lookup_dtc(code, vehicle or None)
        if not (got["texts"] or got["generic"] or got["details"]):
            return f'No fault code "{got["code"]}" in the diagnostic data.'
        out = [f"[technical_reference] {evidence_citation(got['evidence_id'])} {got['evidence_id']}"]
        out += [f"{got['code']} ({t['make']}): {t['text']}" for t in got["texts"][:6]]
        out += [f"{got['code']} (generic OBD-II): {t}" for t in got["generic"][:3]]
        for d in got["details"][:4]:
            out.append(_detail_text({**d, "code": got["code"]}) + (f"\nSource: {d['source']}" if d.get("source") else ""))
        return "\n".join(out)[:READ_PAGE_MAX_CHARS]


class LookupDiagTool(Tool):
    name = "lookup_diag"
    description = ("Find names in the decoded diagnostic data by words: adaptation channels, actuator (output) "
                   "tests, basic settings, coding parameters, coding values, or VIN model codes. Names only: never "
                   "a procedure for writing to the car.")
    inputs = {"kind": {"type": "string", "description": "adaptation | actuator | basic_setting | coding | "
                                                         "coding_values | models"},
              "query": {"type": "string", "description": "Words to look for, e.g. 'throttle valve adaptation'."}}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, kind: str, query: str) -> str:
        try:
            rows = self.library.lookup_diag(kind, query)
        except ValueError as e:
            return str(e)
        if not rows:
            return f'No {kind} names match "{query}".'
        return "\n".join(f"[technical_reference] {evidence_citation(r['evidence_id'])} [{r['make']}] {r['text']} "
                         f"{r['evidence_id']}" for r in rows)


class ListManualsTool(Tool):
    name = "list_manuals"
    description = "List the available manuals and their page counts."
    inputs: dict = {}
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self) -> str:
        pc = self.library.page_counts()
        return "\n".join(f"{f} ({n} pages)" for f, n in pc.items()) or "No manuals indexed."


@dataclass(frozen=True)
class CloudProvider:
    label: str
    prefix: str
    key_user: str
    models_url: str


CLOUD_PROVIDERS: dict[str, CloudProvider] = {
    "anthropic": CloudProvider("Anthropic (Claude)", "anthropic/", "anthropic_api_key",
                               "https://api.anthropic.com/v1/models?limit=1000"),
    "openai": CloudProvider("OpenAI", "openai/", "openai_api_key", "https://api.openai.com/v1/models"),
    "gemini": CloudProvider("Google Gemini", "gemini/", "gemini_api_key",
                            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"),
}
_OPENAI_DENY = ("embedding", "tts", "whisper", "dall-e", "moderation", "realtime", "transcribe", "audio",
                "image", "search")


class CloudError(Exception):
    """A cloud provider problem with a message fit to show the user."""


CLOUD_TIMEOUT_S = 120  # seconds per cloud request: a stuck provider ends in an error instead of a hang


def _exc_chain(e: BaseException, limit: int = 12) -> Iterator[BaseException]:
    """`e`, then the exceptions it was raised from or during."""
    seen: set[int] = set()
    x: BaseException | None = e
    while x is not None and id(x) not in seen and len(seen) < limit:
        seen.add(id(x))
        yield x
        x = x.__cause__ or x.__context__


def is_auth_error(e: BaseException) -> bool:
    """True when a provider rejected the API key (any HTTP 401 in the error chain)."""
    return any(getattr(x, "status_code", None) == 401 or type(x).__name__ == "AuthenticationError"
               for x in _exc_chain(e))


def cloud_key_rejected_text(provider: str) -> str:
    return (f"{CLOUD_PROVIDERS[provider].label} rejected the API key. "
            "Paste a new one under Settings → Cloud and press Test.")


def cloud_key(provider: str) -> str | None:
    try:
        key = keyring.get_password("SmolAgent", CLOUD_PROVIDERS[provider].key_user) or None
    except Exception:  # noqa: BLE001 - keyring backends raise assorted errors
        return None
    TELEMETRY.add_secret(key)  # every key the app holds is redacted from the logs by value
    return key


def set_cloud_key(provider: str, key: str) -> None:
    TELEMETRY.add_secret(key)
    keyring.set_password("SmolAgent", CLOUD_PROVIDERS[provider].key_user, key)


def web_key() -> str | None:
    """The Brave Search API key (Settings → Web extras), or None: DuckDuckGo is used then."""
    try:
        key = keyring.get_password("SmolAgent", "brave_api_key") or None
    except Exception:  # noqa: BLE001
        return None
    TELEMETRY.add_secret(key)
    return key


def set_web_key(key: str) -> None:
    if key:
        TELEMETRY.add_secret(key)
        keyring.set_password("SmolAgent", "brave_api_key", key)
    else:
        with contextlib.suppress(Exception):
            keyring.delete_password("SmolAgent", "brave_api_key")


def list_cloud_models(provider: str, key: str, get: Callable = requests.get, timeout: float = 10) -> list[str]:
    """Model ids the key can use, sorted and de-duplicated."""
    p = CLOUD_PROVIDERS[provider]
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif provider == "openai":
        headers = {"Authorization": f"Bearer {key}"}
    else:
        headers = {"x-goog-api-key": key}
    try:
        r = get(p.models_url, headers=headers, timeout=timeout)
        if r.status_code in (401, 403):
            raise CloudError(f"{p.label} rejected the API key.")
        r.raise_for_status()
        data = r.json()
        if provider == "gemini":
            ids = [m["name"].removeprefix("models/") for m in data.get("models", [])
                   if "generateContent" in m.get("supportedGenerationMethods", [])]
        else:
            ids = [m["id"] for m in data.get("data", [])]
            if provider == "openai":
                ids = [i for i in ids if not any(d in i for d in _OPENAI_DENY)]
    except CloudError:
        raise
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as e:
        why = (str(e).strip().splitlines() or [type(e).__name__])[0]
        raise CloudError(f"Couldn't reach {p.label}: {why}") from e
    return sorted(set(ids))


def build_model(s: Settings, role_name: str, engine_url: str | None = None, can_think: bool = True,
                vision: bool = False) -> "ChatModel":
    """The chat model for one role (Stage 2: a Backend, no LiteLLM). Local roles go to the engine's (or the user's
    Ollama's) native /api/chat with num_ctx and keep_alive -1 on every request; the think switch is sent only when
    `can_think` (the model reports the "thinking" capability). Cloud roles send no think switch (ruling R2)."""
    provider, model, think = role(s, role_name)
    if provider in CLOUD_PROVIDERS:
        key = cloud_key(provider)
        if not key:
            raise CloudError(f"No {CLOUD_PROVIDERS[provider].label} API key set. Add an API key in Settings.")
        return _cloud_model(provider, model, key, role_name)
    base = engine_url if s.provider == "engine" else s.ollama_url
    return ChatModel(OllamaBackend(base, num_ctx=s.num_ctx), model, role=role_name,
                     think=(bool(think) if can_think else None), vision=vision)


def _cloud_model(provider: str, model: str, key: str, role_name: str = "", base: str | None = None) -> "ChatModel":
    """The cloud path of build_model: the provider's own streaming API, every cloud model sees images."""
    return ChatModel(make_backend(provider, base=base, key=key), model, role=role_name, think=None, vision=True)


# ---- structured answers (HTML UI, roadmap Stage 3) ----
ANSWER_STYLE_PROMPT = """
HOW TO ANSWER (Markdown; roadmap v0.4 Stage 4, D2):
- Lead with the answer. Keep it as short as the question allows.
- A job: numbered steps in work order, each citing the page you read, e.g. "1. Undo the two guide bolts
  (Brake_System.pdf, p.40)". Then, when the pages give them: **Tools**, **Parts** (one-time parts marked), a
  **Torque** table (| Fastener | Torque | Source |), **Before you start** and **After the job** checks.
- A diagnosis: the likely causes, most likely first, each with the checks to do and its page.
- A value: the value with its unit and the page, first.
- You may explain, ask one clarifying question when the question is ambiguous (which engine, which side, which
  model year), or disagree with the user when a page says otherwise: say why and cite it.
- Anything not from a page you opened is labelled (general knowledge), (estimate) or (assumption)."""

STRUCTURED_PROMPT = """
OUTPUT FORMAT (required): when you have read the pages, reply with ONE JSON object and nothing else (no prose,
no tool call):
{"kind": "howto" | "diag" | "look",
 "title": "short title", "intro": "one or two sentences", "value": "only for look: the value, e.g. 120 Nm",
 "steps": [{"title": "Undo both guide pins", "text": "what to do, from the page",
            "page": {"file": "<exact file name>", "page": <page number you read>},
            "part": "the part to look at on that page", "chips": ["30 Nm on refit"],
            "detail": [["Where", "..."], ["How", "..."], ["Tool", "..."], ["Watch out", "..."], ["Done when", "..."]],
            "level": "only for diag: Most likely | Check next | Less likely", "checks": ["only for diag"]}],
 "kit": {"tools": [{"name": "Torque wrench 5 to 50 Nm", "steps": [4, 7]}],
         "fasteners": [{"qty": 2, "type": "Guide pin", "note": "30 Nm", "step": 4,
                        "page": {"file": "<file>", "page": <page>}}]}}
Rules: every step cites a page you opened (read_page or open). Torques, sizes and counts only from pages you read.
"detail" lines must come from the pages; leave out any you cannot support. Steps are numbered from 1 in the
order given; kit "steps" and "step" use those numbers. HOW-TO: steps in work order. DIAGNOSIS: steps are the
likely causes, most likely first, each with "checks". LOOK-UP: kind "look", one step with the page."""

ANSWER_KINDS = ("howto", "diag", "look", "check")


def _json_blob(raw) -> dict | None:
    """The JSON object a model answered with: a dict already, or text that holds one (fences ok)."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _match_file(name, counts: dict[str, int]) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    if name in counts:
        return name
    low = {k.lower(): k for k in counts}
    n = name.strip().lower()
    return low.get(n) or low.get(n + ".pdf") or next((k for lk, k in low.items() if Path(lk).stem == Path(n).stem), None)


def _page_ref(ref, counts: dict[str, int]) -> dict | None:
    if not isinstance(ref, dict):
        return None
    f = _match_file(ref.get("file"), counts)
    try:
        p = int(ref.get("page"))
    except (TypeError, ValueError):
        return None
    if f is None or not 1 <= p <= counts[f]:
        return None
    return {"file": f, "page": p}


def _texts(v, limit: int = 12) -> list[str]:
    return [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()][:limit] if isinstance(v, list) else []


def parse_answer(raw, counts: dict[str, int], read: set[tuple[str, int]]) -> dict:
    """The model's final answer as the UI's answer dict (roadmap Stage 3 schema). Invalid pieces are
    dropped, not guessed: a page that doesn't exist is removed; a page the model never opened stays but
    the step is marked unverified. Text that isn't the JSON object becomes a plain look-up answer."""
    obj = _json_blob(raw)
    if obj is None:
        return {"kind": "look", "title": "Answer", "intro": str(raw or "").strip(), "steps": [],
                "kit": {"tools": [], "fasteners": []}, "sources": [], "structured": False}
    steps = []
    for s in obj.get("steps") if isinstance(obj.get("steps"), list) else []:
        if not isinstance(s, dict):
            continue
        title, text = str(s.get("title") or "").strip(), str(s.get("text") or "").strip()
        if not title and not text:
            continue
        page = _page_ref(s.get("page"), counts)
        step = {"title": title or text[:60], "text": text, "page": page,
                "unverified": page is not None and (page["file"], page["page"]) not in read,
                "part": str(s.get("part") or "").strip(), "chips": _texts(s.get("chips"), 4),
                "detail": [[str(h).strip(), str(t).strip()] for h, t in
                           (d for d in (s.get("detail") or []) if isinstance(d, (list, tuple)) and len(d) == 2)
                           if str(h).strip() and str(t).strip()][:8]}
        tier = str(s.get("tier") or "").strip()
        step["tier"] = "manual" if page else (tier if tier in SOURCE_TIERS and tier != "manual" else "general")
        if s.get("level"):
            step["level"] = str(s["level"]).strip()
        if s.get("checks"):
            step["checks"] = _texts(s.get("checks"), 8)
        steps.append(step)
    n = len(steps)
    kit = obj.get("kit") if isinstance(obj.get("kit"), dict) else {}
    tools = []
    for t in kit.get("tools") if isinstance(kit.get("tools"), list) else []:
        if isinstance(t, dict) and str(t.get("name") or "").strip():
            st = sorted({int(x) for x in t.get("steps") or [] if isinstance(x, int) or str(x).isdigit()
                         if 1 <= int(x) <= n}) if isinstance(t.get("steps"), list) else []
            tools.append({"name": str(t["name"]).strip(), "steps": st})
    fasteners = []
    for f in kit.get("fasteners") if isinstance(kit.get("fasteners"), list) else []:
        if not isinstance(f, dict) or not str(f.get("type") or "").strip():
            continue
        try:
            qty = int(f.get("qty") or 1)
        except (TypeError, ValueError):
            qty = 1
        try:
            step = int(f.get("step")) if f.get("step") is not None else None
        except (TypeError, ValueError):
            step = None
        fasteners.append({"qty": max(1, min(qty, 99)), "type": str(f["type"]).strip(),
                          "note": str(f.get("note") or "").strip(),
                          "step": step if step is not None and 1 <= step <= n else None,
                          "page": _page_ref(f.get("page"), counts)})
    parts = []
    for x in kit.get("parts") if isinstance(kit.get("parts"), list) else []:
        if isinstance(x, dict) and str(x.get("name") or "").strip():
            try:
                q = max(1, min(int(x.get("qty") or 1), 999))
            except (TypeError, ValueError):
                q = 1
            parts.append({"name": str(x["name"]).strip(), "qty": q, "note": str(x.get("note") or "").strip(),
                          "page": _page_ref(x.get("page"), counts)})
    torques = []
    for x in kit.get("torques") if isinstance(kit.get("torques"), list) else []:
        if isinstance(x, dict) and str(x.get("fastener") or "").strip() and str(x.get("value") or "").strip():
            try:
                st_n = int(x.get("step")) if x.get("step") is not None else None
            except (TypeError, ValueError):
                st_n = None
            torques.append({"fastener": str(x["fastener"]).strip(), "value": str(x["value"]).strip(),
                            "note": str(x.get("note") or "").strip(),
                            "step": st_n if st_n is not None and 1 <= st_n <= n else None,
                            "page": _page_ref(x.get("page"), counts)})
    job = {k: str(kit.get(k) or "").strip() for k in ("time", "difficulty")}
    job.update({k: _texts(kit.get(k), 12) for k in ("before", "after")})
    kind = obj.get("kind") if obj.get("kind") in ANSWER_KINDS else ("howto" if n > 1 else "look")
    sources, seen = [], set()
    for ref in [s["page"] for s in steps if s["page"]] + [{"file": f, "page": p} for f, p in sorted(read)]:
        key = (ref["file"], ref["page"])
        if key not in seen:
            seen.add(key)
            sources.append(ref)
    out = {"kind": kind, "title": str(obj.get("title") or "Answer").strip(), "intro": str(obj.get("intro") or "").strip(),
           "value": str(obj.get("value") or "").strip(), "steps": steps,
           "kit": {"tools": tools, "fasteners": fasteners, "parts": parts, "torques": torques, **job},
           "sources": sources, "structured": True}
    flow = flow_mermaid(out)
    if flow:
        out["diagram"] = {"kind": "flow", "title": "The job step by step" if kind == "howto" else "Causes to check",
                          "mermaid": flow}
    extra = diagram_mermaid(obj.get("diagram"))
    if extra:
        out["diagram2"] = {"kind": obj["diagram"]["kind"], "mermaid": extra,
                           "title": str(obj["diagram"].get("title") or ("Layout" if obj["diagram"]["kind"] == "layout"
                                                                        else "Wiring")).strip()[:80]}
    return out


def build_agent(library: "Library", model: "ChatModel | None" = None, structured: bool = False,
                harness: str = "own", book: "VisionBook | None" = None,
                data_files: dict | None = None) -> "OwnLoop | StrandsLoop":
    """The agent for an answer: the loop picked in Settings (AGENT_LOOPS; the own loop by default, D1') with the
    store tools, the system prompt (plus the step-card format for the HTML UI) and the completion check (R4: cite
    only pages you opened). Every loop takes the same tools and check and emits the same events."""
    sees = bool(model is not None and getattr(model, "vision", False))
    prompt = SYSTEM_PROMPT + (LOOK_TOOLS_PROMPT if sees else "") + (ANSWER_STYLE_PROMPT if structured else "")
    make = AGENT_LOOPS.get(harness, AGENT_LOOPS["own"])[1]
    book = book if book is not None else VisionBook()
    tools = store_tools(library) + vision_tools(library, book) + calc_tools(book)
    if data_files:  # Stage 6 (T6.2): the chat's attached CSV logs
        tools += data_tools(book, data_files)
    return make(tools, system=prompt, check=answer_check(library, structured))


def answer_check(library: "Library", structured: bool) -> Callable[[str, "LoopContext"], list[str]]:
    """The completion check run when the model stops calling tools: every cited page was opened, and a plain
    answer that used pages cites them."""
    def check(answer: str, ctx: "LoopContext") -> list[str]:
        counts = library.page_counts()
        if not counts:
            return []
        if structured:
            blob = _json_blob(answer)
            if blob is None:
                return []  # not JSON yet: the format pass turns it into step cards
            cites = []
            for st in blob.get("steps") or []:
                ref = _page_ref(st.get("page") if isinstance(st, dict) else None, counts)
                if ref and (ref["file"], ref["page"]) not in cites:
                    cites.append((ref["file"], ref["page"]))
        else:
            cites = find_citations(answer, counts)
        problems = []
        unopened = [c for c in cites if c not in ctx.read]
        if unopened:
            problems.append("open these pages before citing them, or drop the citation: "
                            + ", ".join(f"{f} p.{p}" for f, p in unopened[:6]))
        if not structured and not cites and ctx.read:
            problems.append("cite the manual pages you used, as (File.pdf, p.N)")
        return problems
    return check


SOURCE_TIERS = ("manual", "owner", "calc", "vendor", "reference", "forum", "assumption", "general")  # D8, highest first
SOURCE_TIER_NAMES = {"manual": "Manual", "owner": "Your data", "calc": "Calculation", "vendor": "Maker / vendor",
                     "reference": "Technical reference", "forum": "Forum / anecdote", "assumption": "Assumption",
                     "general": "General practice"}
_PAGE_SCHEMA = {"type": "object", "properties": {"file": {"type": "string"}, "page": {"type": "integer"}}}
ANSWER_SCHEMA = {
    "type": "object", "required": ["kind", "title", "intro", "steps"],
    "properties": {
        "kind": {"type": "string", "enum": ["howto", "diag", "look", "check"]},
        "title": {"type": "string"}, "intro": {"type": "string"}, "value": {"type": "string"},
        "steps": {"type": "array", "items": {
            "type": "object", "required": ["title", "text"],
            "properties": {"title": {"type": "string"}, "text": {"type": "string"}, "page": _PAGE_SCHEMA,
                           "tier": {"type": "string", "enum": list(SOURCE_TIERS)},
                           "part": {"type": "string"}, "chips": {"type": "array", "items": {"type": "string"}},
                           "level": {"type": "string"}, "checks": {"type": "array", "items": {"type": "string"}}}}},
        "kit": {"type": "object", "properties": {
            "tools": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "steps": {"type": "array", "items": {"type": "integer"}}}}},
            "parts": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "qty": {"type": "integer"}, "note": {"type": "string"},
                "page": _PAGE_SCHEMA}}},
            "torques": {"type": "array", "items": {"type": "object", "properties": {
                "fastener": {"type": "string"}, "value": {"type": "string"}, "note": {"type": "string"},
                "step": {"type": "integer"}, "page": _PAGE_SCHEMA}}},
            "time": {"type": "string"}, "difficulty": {"type": "string"},
            "before": {"type": "array", "items": {"type": "string"}},
            "after": {"type": "array", "items": {"type": "string"}}}},
        "diagram": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["layout", "wiring"]}, "title": {"type": "string"},
            "nodes": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "label": {"type": "string"}}}},
            "edges": {"type": "array", "items": {"type": "object", "properties": {
                "from": {"type": "string"}, "to": {"type": "string"}, "label": {"type": "string"}}}}}}}}
FORMAT_PROMPT = """Turn this answer into the step-card JSON object. Keep every value, page and step exactly as the
answer has it; add nothing. Pages are {{"file": "<exact file name>", "page": <number>}}. A step with a page is
tier "manual"; a step from general knowledge is "general"; an estimate or assumption is "assumption".
Put tools, parts, torques, time, difficulty and the before/after checks in "kit" only when the answer gives them
(time and difficulty are estimates). Add "diagram" only when the answer describes how parts connect (layout:
hoses, pipes, lines; wiring: circuits); nodes are parts, edges are connections.
Question: {question}
Answer:
{answer}"""
CARDS_MODES = ("auto", "always", "ask")  # Settings → Chat → Step cards
MAX_DIAGRAM_NODES = 40


def want_cards(answer: str, mode: str) -> bool:
    """Whether an answer gets step cards now (D2): always, never (the owner asks with Make step cards), or Auto:
    answers that read as a job or a diagnosis (two or more numbered steps)."""
    if mode == "always":
        return True
    if mode == "ask":
        return False
    return len(re.findall(r"(?m)^\s{0,3}\d+[.)]\s+\S", answer or "")) >= 2


def text_answer(answer: str, counts: dict[str, int], read: set) -> dict:
    """A free-chat answer kept as Markdown (D2): its citations become the sources; pages cited but not opened are
    listed so the UI can flag them."""
    cites = find_citations(answer, counts) if counts else []
    head = re.search(r"(?m)^\s{0,3}#{1,4}\s+(.+)$", answer or "")
    return {"kind": "text", "title": head.group(1).strip()[:120] if head else "Answer", "intro": "", "value": "",
            "steps": [], "kit": {"tools": [], "fasteners": []},
            "sources": [{"file": f, "page": p} for f, p in cites],
            "unverified": [{"file": f, "page": p} for f, p in cites if (f, p) not in read],
            "markdown": answer or "", "structured": True}


def _mm(text: str, n: int = 60) -> str:
    """Text inside a Mermaid node label."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    t = t if len(t) <= n else t[:n - 1] + "…"
    return t.replace('"', "#quot;").replace("<", "#lt;").replace(">", "#gt;")


def flow_mermaid(data: dict) -> str:
    """The job as a flow (D9), built by code from the steps, so it is always valid: a how-to as a chain in work order,
    a diagnosis as the symptom branching to its causes. Steps without a manual page are drawn dashed."""
    steps = data.get("steps") or []
    if len(steps) < 2 or data.get("kind") not in ("howto", "diag"):
        return ""
    out = ["flowchart TD" if data["kind"] == "howto" else "flowchart LR"]
    if data["kind"] == "diag":
        out.append(f'  q(["{_mm(data.get("title") or "Symptom", 50)}"])')
    for i, st in enumerate(steps, 1):
        label = f"{i}. {st.get('title') or ''}"
        if data["kind"] == "diag" and st.get("level"):
            label = f"{st['level']}: {st.get('title') or ''}"
        out.append(f'  s{i}["{_mm(label)}"]')
        out.append(f'  click s{i} call smolStep({i - 1})')
        if data["kind"] == "howto" and i > 1:
            out.append(f"  s{i - 1} --> s{i}")
        if data["kind"] == "diag":
            out.append(f"  q --> s{i}")
        out.append(f"  class s{i} {'man' if st.get('page') else 'gen'}")
    out += ["  classDef man fill:#fff4ec,stroke:#e8590c,color:#1d1f23",
            "  classDef gen fill:#f4f5f7,stroke:#8a9099,stroke-dasharray:4 3,color:#1d1f23"]
    return "\n".join(out)


def diagram_mermaid(spec) -> str:
    """A layout or wiring diagram the model described (D9) as Mermaid; "" when the spec doesn't hold up (unknown
    ids, too big, nothing connected): the steps and tables still show."""
    if not isinstance(spec, dict) or spec.get("kind") not in ("layout", "wiring"):
        return ""
    nodes = [n for n in spec.get("nodes") or [] if isinstance(n, dict) and str(n.get("id") or "").strip()]
    ids: dict[str, str] = {}
    for n in nodes[:MAX_DIAGRAM_NODES]:
        raw = str(n["id"]).strip()
        if raw not in ids:
            ids[raw] = f"n{len(ids) + 1}"
    edges = [e for e in spec.get("edges") or [] if isinstance(e, dict)
             and str(e.get("from")) in ids and str(e.get("to")) in ids]
    if len(ids) < 2 or not edges or len(nodes) > MAX_DIAGRAM_NODES:
        return ""
    out = ["flowchart LR"]
    for n in nodes:
        out.append(f'  {ids[str(n["id"]).strip()]}["{_mm(n.get("label") or n["id"], 40)}"]')
    for e in edges[:80]:
        lab = _mm(e.get("label") or "", 30)
        out.append(f'  {ids[str(e["from"])]} ---{"|" + lab + "|" if lab else ""} {ids[str(e["to"])]}'
                   if spec["kind"] == "wiring" else
                   f'  {ids[str(e["from"])]} -->{"|" + lab + "|" if lab else ""} {ids[str(e["to"])]}')
    return "\n".join(out)


_PAGE_REF = r"(?:pages?|pp?)\.?\s*(\d+)(?:\s*[-–—]\s*\d+)?"  # p.12 / p 12 / pp. 12-13 / page 12 (first page)
_MORE_PAGES = re.compile(r"\s*[,;]\s*" + _PAGE_REF, re.IGNORECASE)  # "; p.15" after a page reference


def _name_regex(name: str) -> str:
    """A manual name as a regex: "/" in a relative key also matches "\\"; no letter, digit, ".", "/",
    "\\" or "-" may come right before it (so "Brakes.pdf" isn't found inside "sub/Brakes.pdf")."""
    return r"(?<![\w./\\-])" + r"[/\\]".join(re.escape(part) for part in name.split("/"))


def find_citations(answer: str, page_counts: dict[str, int]) -> list[tuple[str, int]]:
    """(file key, page) pairs cited in `answer`, in order, without repeats; pages outside the manual are
    dropped. A manual is recognised by its full relative key, or by its bare file name when no other
    manual has that name. Accepts "(File.pdf, p.12)", "(File.pdf p.12)", "(File.pdf — p.12)",
    "pp. 12-13" (first page) and lists like "p.12; p.15". Where names overlap ("Rear Brakes.pdf" and
    "Brakes.pdf") the longer match wins."""
    by_base: dict[str, list[str]] = {}
    for key in page_counts:
        by_base.setdefault(key.rsplit("/", 1)[-1].lower(), []).append(key)
    names = [(key, key) for key in page_counts]
    names += [(key.rsplit("/", 1)[-1], key) for key in page_counts
              if "/" in key and len(by_base[key.rsplit("/", 1)[-1].lower()]) == 1]
    found: list[tuple[int, int, str, list[int]]] = []  # (start, end, key, pages)
    for name, key in names:
        pat = re.compile(_name_regex(name) + r"[\s,;:—–-]*" + _PAGE_REF, re.IGNORECASE)
        for m in pat.finditer(answer):
            pages, end = [int(m.group(1))], m.end()
            while more := _MORE_PAGES.match(answer, end):
                pages.append(int(more.group(1)))
                end = more.end()
            found.append((m.start(), end, key, pages))
    out: list[tuple[str, int]] = []
    last_end = -1
    for start, end, key, pages in sorted(found, key=lambda f: (f[0], f[0] - f[1])):  # leftmost, then longest
        if start < last_end:
            continue  # inside a longer match
        last_end = end
        for page in pages:
            if 1 <= page <= page_counts[key] and (key, page) not in out:
                out.append((key, page))
    return out


# ===== BACKENDS =====
# Roadmap v0.4 Stage 2: the Backend contract. Every model call goes straight to the engine or provider API (no
# LiteLLM): streamed text, thinking, tool calls, images, JSON-schema output, timings and tokens.
#
# Messages are provider-neutral dicts:
#   {"role": "system" | "user" | "assistant" | "tool", "content": str,
#    "images": [bytes],                                  user / tool: JPEG or PNG bytes
#    "tool_calls": [{"id", "name", "arguments": dict}],  assistant
#    "tool_call_id": str, "name": str,                   tool results
#    "replay": {provider: raw}}                          assistant: blocks a provider needs back verbatim
# Tools are {"name", "description", "parameters": JSON schema}.

BACKEND_RETRIES = 3  # rate limits and transient errors, before any token streamed
BACKEND_TIMEOUT_S = 600  # local generation can be slow; cloud requests use CLOUD_TIMEOUT_S
ANTHROPIC_MAX_TOKENS = 16000
ANTHROPIC_THINK_BUDGET = 8000
CLOUD_URLS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com",
              "gemini": "https://generativelanguage.googleapis.com"}


@dataclass
class Delta:
    """One piece of a streamed reply: kind content | thinking | tool_calls | done."""
    kind: str
    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # done: tokens_in, tokens_out
    timings: dict = field(default_factory=dict)  # done: ttft_s, total_s, load_s, gen_tps, prompt_tps
    replay: dict = field(default_factory=dict)  # done: provider blocks to send back with this assistant turn


class BackendError(Exception):
    """A model request that failed, with a message fit to show (status_code kept for auth checks)."""

    def __init__(self, msg: str, status_code: int | None = None) -> None:
        super().__init__(msg)
        self.status_code = status_code


def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode()


def _mime(data: bytes) -> str:
    return "image/png" if data[:4] == b"\x89PNG" else "image/webp" if data[8:12] == b"WEBP" else "image/jpeg"


def _sse(r) -> Iterator[dict]:
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


class BackendStopped(Exception):
    """Stop was pressed while a request was still waiting for the server (model loading, prompt reading)."""


def _abort_response(r) -> None:
    """Cut a streamed response from another thread: shut its socket down and close it (on Linux a blocked read
    returns at once; on Windows it may not, which is why reads after Stop never wait on it, see _StopLines),
    then close the response. Best effort: test fakes have no socket."""
    raw = getattr(r, "raw", None)
    for path in (("_fp", "fp", "raw", "_sock"), ("_connection", "sock")):
        o = raw
        for a in path:
            o = getattr(o, a, None)
        if o is not None and hasattr(o, "shutdown"):
            with contextlib.suppress(OSError):
                o.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                o.close()
    with contextlib.suppress(Exception):
        r.close()


class _ReadFailed:
    def __init__(self, e: BaseException) -> None:
        self.e = e


class _StopLines:
    """A streamed response whose iter_lines() honours Stop at once on every OS: the lines are read on a helper
    thread and handed over through a queue, so the reader may stay blocked in the socket (Windows) while the
    answer has already ended. Everything else is the response itself."""
    _END = object()

    def __init__(self, r, stop: threading.Event) -> None:
        self._r, self._stop = r, stop

    def __getattr__(self, name: str):
        return getattr(self._r, name)

    def iter_lines(self, *args, **kw) -> Iterator:
        q: queue.Queue = queue.Queue()

        def read() -> None:
            try:
                for line in self._r.iter_lines(*args, **kw):
                    q.put(line)
                    if self._stop.is_set():
                        break
            except BaseException as e:  # noqa: BLE001 - handed to the reading generator
                q.put(_ReadFailed(e))
            finally:
                q.put(self._END)

        threading.Thread(target=read, name="stream-read", daemon=True).start()
        while not self._stop.is_set():
            try:
                item = q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is self._END:
                return
            if isinstance(item, _ReadFailed):
                if self._stop.is_set():
                    return
                raise item.e
            yield item


@contextlib.contextmanager
def _stream_guard(r, stop: threading.Event | None):
    """`with contextlib.closing(r)` that also honours Stop (Stage 3: Stop within 1 s): lines come through
    _StopLines, a watcher cuts the connection as soon as Stop is pressed (so the engine stops generating), and
    the read error that follows is swallowed. After Stop the response is closed on a helper thread, because on
    Windows close() can wait for the blocked read. Without a stop event it is plain closing()."""
    if stop is None:
        with contextlib.closing(r):
            yield r
        return
    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.05):
            if stop.is_set():
                _abort_response(r)
                return
    threading.Thread(target=watch, name="stream-stop", daemon=True).start()
    try:
        yield _StopLines(r, stop)
    except Exception:
        if not stop.is_set():
            raise
    finally:
        done.set()
        if stop.is_set():
            threading.Thread(target=_abort_response, args=(r,), name="stream-close", daemon=True).start()
        else:
            with contextlib.suppress(Exception):
                r.close()


def _err_text(r) -> str:
    try:
        j = r.json()
        err = j.get("error") if isinstance(j, dict) else None
        return (err.get("message") if isinstance(err, dict) else err) or f"HTTP {r.status_code}"
    except ValueError:
        return f"HTTP {r.status_code}"


class Backend:
    """chat(model, messages, tools, think, fmt, options, stop) -> Iterator[Delta]. Subclasses implement _stream;
    the base retries rate limits and transient errors with backoff before the first delta."""
    provider = "local"

    def __init__(self, post: Callable | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self._post = post
        self._sleep = sleep

    @property
    def post(self) -> Callable:
        return self._post or requests.post

    def _post_stoppable(self, url: str, body: dict, headers: dict, timeout: float, stop: threading.Event | None):
        """self.post(), but Stop ends the wait at once (the server may sit silent for a long time while it loads
        the model). The abandoned request finishes on its own thread and its response is closed there."""
        if stop is None:
            return self.post(url, json=body, headers=headers, stream=True, timeout=timeout)
        box: queue.Queue = queue.Queue()
        gone = threading.Event()

        def send() -> None:
            try:
                r = self.post(url, json=body, headers=headers, stream=True, timeout=timeout)
            except BaseException as e:  # noqa: BLE001 - handed to the waiting thread
                box.put((False, e))
                return
            if gone.is_set():
                _abort_response(r)
            else:
                box.put((True, r))
                if gone.is_set():  # Stop landed between the check and the put
                    _abort_response(r)

        threading.Thread(target=send, name="backend-post", daemon=True).start()
        while True:
            if stop.is_set():
                gone.set()
                raise BackendStopped()
            try:
                ok, v = box.get(timeout=0.05)
            except queue.Empty:
                continue
            if ok:
                return v
            raise v

    def _request(self, url: str, body: dict, headers: dict | None = None, timeout: float = BACKEND_TIMEOUT_S,
                 stop: threading.Event | None = None):
        """POST with retries (429, 5xx, connection errors) and backoff 1, 2, 4 s; raises BackendError, or
        BackendStopped when Stop is pressed before the server answers."""
        last: Exception | None = None
        for attempt in range(BACKEND_RETRIES + 1):
            if stop is not None and stop.is_set():
                raise BackendStopped()
            try:
                r = self._post_stoppable(url, body, headers or {}, timeout, stop)
            except requests.RequestException as e:
                last = BackendError(f"Couldn't reach {url.split('?')[0]}: {_one_line(e)}")
            else:
                if r.status_code < 400:
                    return r
                msg = _err_text(r)
                r.close()
                last = BackendError(msg, r.status_code)
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    raise last
            if attempt < BACKEND_RETRIES:
                self._sleep(2 ** attempt)
        raise last  # type: ignore[misc]

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None, think: bool | None = None,
             fmt: dict | None = None, options: dict | None = None,
             stop: threading.Event | None = None) -> Iterator[Delta]:
        try:
            yield from self._stream(model, messages, tools or [], think, fmt, options or {}, stop)
        except BackendStopped:  # Stop before the first byte: the reply simply ends
            return

    def _stream(self, model, messages, tools, think, fmt, options, stop) -> Iterator[Delta]:  # pragma: no cover
        raise NotImplementedError


class OllamaBackend(Backend):
    """Ollama's native /api/chat (the built-in engine or the user's Ollama): think switch, tools, images,
    JSON-schema `format`, num_ctx and keep_alive on every request, the engine's own timings."""
    provider = "local"

    def __init__(self, base: str, num_ctx: int = 32768, keep_alive: int = -1, **kw) -> None:
        super().__init__(**kw)
        self.base, self.num_ctx, self.keep_alive = base.rstrip("/"), num_ctx, keep_alive

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            o: dict = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("images"):
                o["images"] = [_b64(i) for i in m["images"]]
            if m.get("tool_calls"):
                o["tool_calls"] = [{"function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                                   for c in m["tool_calls"]]
            if m["role"] == "tool" and m.get("name"):
                o["tool_name"] = m["name"]
            out.append(o)
        return out

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        body: dict = {"model": model, "messages": self._messages(messages), "stream": True,
                      "keep_alive": self.keep_alive, "options": {"num_ctx": self.num_ctx, **options}}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if think is not None:
            body["think"] = bool(think)
        if fmt:
            body["format"] = fmt
        t0 = time.perf_counter()
        try:
            r = self._request(self.base + "/api/chat", body, stop=stop)
        except BackendError as e:
            if "think" in body and "think" in str(e).lower():  # this model can't think: ask without the switch
                body.pop("think")
                r = self._request(self.base + "/api/chat", body, stop=stop)
            else:
                raise
        ttft = None
        calls: list[dict] = []
        with _stream_guard(r, stop) as r:
            for line in r.iter_lines():
                if stop is not None and stop.is_set():
                    return
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise BackendError(str(d["error"]))
                m = d.get("message") or {}
                if ttft is None and (m.get("content") or m.get("thinking") or m.get("tool_calls")):
                    ttft = time.perf_counter() - t0
                if m.get("thinking"):
                    yield Delta("thinking", m["thinking"])
                if m.get("content"):
                    yield Delta("content", m["content"])
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") or {}
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {"_raw": args}
                    calls.append({"id": c.get("id") or f"call_{len(calls) + 1}", "name": fn.get("name", ""),
                                  "arguments": args or {}})
                if d.get("done"):
                    if calls:
                        yield Delta("tool_calls", tool_calls=calls)
                    pe, ge = _perf_ns(d.get("prompt_eval_duration")), _perf_ns(d.get("eval_duration"))
                    tin, tout = d.get("prompt_eval_count"), d.get("eval_count")
                    yield Delta("done", usage={"tokens_in": tin, "tokens_out": tout},
                                timings={"ttft_s": ttft, "total_s": time.perf_counter() - t0,
                                         "load_s": _perf_ns(d.get("load_duration")),
                                         "prompt_tps": tin / pe if tin and pe else None,
                                         "gen_tps": tout / ge if tout and ge else None})
                    return
        if calls:
            yield Delta("tool_calls", tool_calls=calls)
        yield Delta("done", timings={"ttft_s": ttft, "total_s": time.perf_counter() - t0})


def _openai_reasoning_model(model: str) -> bool:
    return bool(re.match(r"^(o\d|gpt-5)", model or ""))


class OpenAIBackend(Backend):
    """OpenAI chat completions, streamed: tools, images, JSON schema, reasoning effort for reasoning models."""
    provider = "openai"

    def __init__(self, key: str, base: str | None = None, **kw) -> None:
        super().__init__(**kw)
        self.key, self.base = key, (base or CLOUD_URLS["openai"]).rstrip("/")

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        pending_images: list[bytes] = []
        for m in messages:
            if m["role"] != "tool" and pending_images:  # tool images go in a user message after the tool results
                out.append({"role": "user", "content": [{"type": "text", "text": "Images from the tool results:"}]
                            + [{"type": "image_url", "image_url": {"url": f"data:{_mime(i)};base64,{_b64(i)}"}}
                               for i in pending_images]})
                pending_images = []
            if m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": m.get("content") or ""})
                pending_images += m.get("images") or []
            elif m["role"] == "assistant":
                o: dict = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    o["tool_calls"] = [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                                       for c in m["tool_calls"]]
                out.append(o)
            elif m.get("images"):
                out.append({"role": m["role"], "content": [{"type": "text", "text": m.get("content") or ""}]
                            + [{"type": "image_url", "image_url": {"url": f"data:{_mime(i)};base64,{_b64(i)}"}}
                               for i in m["images"]]})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        if pending_images:
            out.append({"role": "user", "content": [{"type": "text", "text": "Images from the tool results:"}]
                        + [{"type": "image_url", "image_url": {"url": f"data:{_mime(i)};base64,{_b64(i)}"}}
                           for i in pending_images]})
        return out

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        body: dict = {"model": model, "stream": True, "stream_options": {"include_usage": True},
                      "messages": self._messages(messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if fmt:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": fmt}}
        if think is not None and _openai_reasoning_model(model):
            body["reasoning_effort"] = "high" if think else "low"
        if "temperature" in options and not _openai_reasoning_model(model):
            body["temperature"] = options["temperature"]
        t0, ttft, usage = time.perf_counter(), None, {}
        acc: dict[int, dict] = {}
        r = self._request(self.base + "/v1/chat/completions", body, {"Authorization": f"Bearer {self.key}"},
                          CLOUD_TIMEOUT_S, stop=stop)
        with _stream_guard(r, stop) as r:
            for ev in _sse(r):
                if stop is not None and stop.is_set():
                    return
                for ch in ev.get("choices") or []:
                    dl = ch.get("delta") or {}
                    if ttft is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls")):
                        ttft = time.perf_counter() - t0
                    if dl.get("reasoning_content"):
                        yield Delta("thinking", dl["reasoning_content"])
                    if dl.get("content"):
                        yield Delta("content", dl["content"])
                    for tc in dl.get("tool_calls") or []:
                        a = acc.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        a["id"] = tc.get("id") or a["id"]
                        fn = tc.get("function") or {}
                        a["name"] = fn.get("name") or a["name"]
                        a["args"] += fn.get("arguments") or ""
                if ev.get("usage"):
                    usage = {"tokens_in": ev["usage"].get("prompt_tokens"),
                             "tokens_out": ev["usage"].get("completion_tokens")}
        if acc:
            calls = []
            for i in sorted(acc):
                a = acc[i]
                try:
                    args = json.loads(a["args"] or "{}")
                except ValueError:
                    args = {"_raw": a["args"]}
                calls.append({"id": a["id"] or f"call_{i + 1}", "name": a["name"], "arguments": args})
            yield Delta("tool_calls", tool_calls=calls)
        yield Delta("done", usage=usage, timings={"ttft_s": ttft, "total_s": time.perf_counter() - t0})


class AnthropicBackend(Backend):
    """Anthropic messages, streamed: tools, images (also inside tool results), extended thinking (its signed
    blocks are sent back with the tool results, as the API requires)."""
    provider = "anthropic"

    def __init__(self, key: str, base: str | None = None, **kw) -> None:
        super().__init__(**kw)
        self.key, self.base = key, (base or CLOUD_URLS["anthropic"]).rstrip("/")

    @staticmethod
    def _image(i: bytes) -> dict:
        return {"type": "image", "source": {"type": "base64", "media_type": _mime(i), "data": _b64(i)}}

    def _messages(self, messages: list[dict]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                         "content": [{"type": "text", "text": m.get("content") or "(empty)"}]
                         + [self._image(i) for i in m.get("images") or []]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) and all(
                        b.get("type") == "tool_result" for b in out[-1]["content"]):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant":
                blocks = list((m.get("replay") or {}).get("anthropic") or [])
                if not blocks:
                    if m.get("content"):
                        blocks.append({"type": "text", "text": m["content"]})
                    blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c.get("arguments") or {}}
                               for c in m.get("tool_calls") or []]
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no text)"}]})
            else:
                content = [{"type": "text", "text": m.get("content") or ""}] + [self._image(i) for i in m.get("images") or []]
                out.append({"role": "user", "content": content})
        return system, out

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        system, msgs = self._messages(messages)
        body: dict = {"model": model, "stream": True, "max_tokens": ANTHROPIC_MAX_TOKENS, "messages": msgs}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                              "input_schema": t.get("parameters") or {"type": "object", "properties": {}}}
                             for t in tools]
        if think:
            body["thinking"] = {"type": "enabled", "budget_tokens": ANTHROPIC_THINK_BUDGET}
        elif "temperature" in options:
            body["temperature"] = options["temperature"]
        if fmt:  # no schema switch on this API: the instruction travels with the request
            body["system"] = (body.get("system", "") + "\n\nReply with one JSON object that matches this schema, "
                              "nothing else:\n" + json.dumps(fmt)).strip()
        t0, ttft, usage = time.perf_counter(), None, {}
        blocks: dict[int, dict] = {}
        r = self._request(self.base + "/v1/messages", body, {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                          CLOUD_TIMEOUT_S, stop=stop)
        with _stream_guard(r, stop) as r:
            for ev in _sse(r):
                if stop is not None and stop.is_set():
                    return
                t = ev.get("type")
                if t == "message_start":
                    usage["tokens_in"] = ((ev.get("message") or {}).get("usage") or {}).get("input_tokens")
                elif t == "content_block_start":
                    cb = dict(ev.get("content_block") or {})
                    if cb.get("type") == "tool_use":
                        cb["_json"] = ""
                    blocks[ev.get("index", len(blocks))] = cb
                elif t == "content_block_delta":
                    b = blocks.setdefault(ev.get("index", 0), {"type": "text", "text": ""})
                    dl = ev.get("delta") or {}
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if dl.get("type") == "text_delta":
                        b["text"] = b.get("text", "") + dl.get("text", "")
                        yield Delta("content", dl.get("text", ""))
                    elif dl.get("type") == "thinking_delta":
                        b["thinking"] = b.get("thinking", "") + dl.get("thinking", "")
                        yield Delta("thinking", dl.get("thinking", ""))
                    elif dl.get("type") == "signature_delta":
                        b["signature"] = b.get("signature", "") + dl.get("signature", "")
                    elif dl.get("type") == "input_json_delta":
                        b["_json"] = b.get("_json", "") + dl.get("partial_json", "")
                elif t == "message_delta":
                    usage["tokens_out"] = (ev.get("usage") or {}).get("output_tokens")
                elif t == "error":
                    raise BackendError((ev.get("error") or {}).get("message", "stream error"))
        replay, calls = [], []
        for i in sorted(blocks):
            b = blocks[i]
            if b.get("type") == "tool_use":
                try:
                    b["input"] = json.loads(b.pop("_json") or "{}")
                except ValueError:
                    b["input"] = {}
                calls.append({"id": b.get("id", f"call_{i}"), "name": b.get("name", ""), "arguments": b["input"]})
            replay.append({k: v for k, v in b.items() if not k.startswith("_")})
        if calls:
            yield Delta("tool_calls", tool_calls=calls)
        yield Delta("done", usage=usage, timings={"ttft_s": ttft, "total_s": time.perf_counter() - t0},
                    replay={"anthropic": replay})


class GeminiBackend(Backend):
    """Gemini streamGenerateContent: function calling (thought signatures sent back), images, thoughts, JSON."""
    provider = "gemini"

    def __init__(self, key: str, base: str | None = None, **kw) -> None:
        super().__init__(**kw)
        self.key, self.base = key, (base or CLOUD_URLS["gemini"]).rstrip("/")

    @staticmethod
    def _messages(messages: list[dict]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                parts = list((m.get("replay") or {}).get("gemini") or [])
                if not parts:
                    if m.get("content"):
                        parts.append({"text": m["content"]})
                    parts += [{"functionCall": {"name": c["name"], "args": c.get("arguments") or {}}}
                              for c in m.get("tool_calls") or []]
                out.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif m["role"] == "tool":
                part = {"functionResponse": {"name": m.get("name", ""), "response": {"result": m.get("content") or ""}}}
                extra = [{"inlineData": {"mimeType": _mime(i), "data": _b64(i)}} for i in m.get("images") or []]
                if out and out[-1]["role"] == "user" and all("functionResponse" in p or "inlineData" in p
                                                              for p in out[-1]["parts"]):
                    out[-1]["parts"] += [part] + extra
                else:
                    out.append({"role": "user", "parts": [part] + extra})
            else:
                out.append({"role": "user", "parts": [{"text": m.get("content") or ""}]
                            + [{"inlineData": {"mimeType": _mime(i), "data": _b64(i)}} for i in m.get("images") or []]})
        return system, out

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        system, contents = self._messages(messages)
        cfg: dict = {}
        if "temperature" in options:
            cfg["temperature"] = options["temperature"]
        if think is not None:
            cfg["thinkingConfig"] = {"includeThoughts": bool(think)}
        if fmt:
            cfg["responseMimeType"] = "application/json"
            cfg["responseSchema"] = fmt
        body: dict = {"contents": contents, "generationConfig": cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [{"name": t["name"], "description": t.get("description", ""),
                                                        "parameters": t.get("parameters")} for t in tools]}]
        t0, ttft, usage = time.perf_counter(), None, {}
        parts_out: list[dict] = []
        calls: list[dict] = []
        r = self._request(f"{self.base}/v1beta/models/{model}:streamGenerateContent?alt=sse", body,
                          {"x-goog-api-key": self.key}, CLOUD_TIMEOUT_S, stop=stop)
        with _stream_guard(r, stop) as r:
            for ev in _sse(r):
                if stop is not None and stop.is_set():
                    return
                for c in ev.get("candidates") or []:
                    for p in (c.get("content") or {}).get("parts") or []:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts_out.append(p)
                        if p.get("functionCall"):
                            fc = p["functionCall"]
                            calls.append({"id": f"call_{len(calls) + 1}", "name": fc.get("name", ""),
                                          "arguments": fc.get("args") or {}})
                        elif p.get("thought") and p.get("text"):
                            yield Delta("thinking", p["text"])
                        elif p.get("text"):
                            yield Delta("content", p["text"])
                u = ev.get("usageMetadata") or {}
                if u:
                    usage = {"tokens_in": u.get("promptTokenCount"),
                             "tokens_out": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)}
        if calls:
            yield Delta("tool_calls", tool_calls=calls)
        yield Delta("done", usage=usage, timings={"ttft_s": ttft, "total_s": time.perf_counter() - t0},
                    replay={"gemini": [p for p in parts_out if not (p.get("thought") and not p.get("thoughtSignature"))]})


@dataclass(eq=False)
class ChatModel:
    """A model to talk to: a Backend plus the model name, its role, the think switch and whether it sees images.
    Every request is written to the Models log (Stage 1 fields, plus time to first token)."""
    backend: Backend
    model: str
    role: str = ""
    think: bool | None = None
    vision: bool = False
    options: dict = field(default_factory=dict)

    @property
    def provider(self) -> str:
        return self.backend.provider

    @property
    def model_id(self) -> str:
        return self.model

    def chat(self, messages: list[dict], tools: list[dict] | None = None, fmt: dict | None = None,
             stop: threading.Event | None = None, think: bool | None = None, purpose: str = "") -> Iterator[Delta]:
        think = self.think if think is None else think
        rec: dict = {"model": self.model, "provider": self.provider, "role": self.role or None,
                     "options": {"think": think, **self.options}, "tools": [t["name"] for t in tools or []],
                     "structured": bool(fmt), "purpose": purpose or None}
        log_on = TELEMETRY.on("models", "error")
        detail = log_on and TELEMETRY.on("models", "detail")
        if detail:
            rec["messages"] = [{"role": m["role"], "content": m.get("content") or "",
                                **({"images": f"{len(m['images'])} image(s)"} if m.get("images") else {}),
                                **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})} for m in messages]
        text, thinking, calls = [], [], []
        t0 = time.perf_counter()
        try:
            for d in self.backend.chat(self.model, messages, tools, think, fmt, self.options, stop):
                if d.kind == "content":
                    text.append(d.text)
                elif d.kind == "thinking":
                    thinking.append(d.text)
                elif d.kind == "tool_calls":
                    calls = d.tool_calls
                elif d.kind == "done":
                    rec.update(seconds=round(time.perf_counter() - t0, 3), **{k: v for k, v in d.usage.items()},
                               **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.timings.items()})
                yield d
        except Exception as e:
            if log_on:
                TELEMETRY.error("request", f"{self.model} failed: {_one_line(e)}", e, stream="models",
                                seconds=round(time.perf_counter() - t0, 3), **rec)
            raise
        if log_on:
            reply = "".join(text)
            rec["tool_calls"] = [{"name": c["name"], "arguments": c["arguments"] if detail else
                                  _cut(json.dumps(c["arguments"], ensure_ascii=False, default=str), 500)} for c in calls]
            if detail:
                rec.update(reply=reply, thinking="".join(thinking) or None)
            else:
                rec["reply_preview"] = _cut(reply, LOG_PREVIEW)
            tout = rec.get("tokens_out")
            names = ", ".join(c["name"] for c in calls)
            TELEMETRY.model("request", f"{self.model}: {tout if tout is not None else '?'} tokens in "
                            f"{time.perf_counter() - t0:.1f} s" + (f", called {names}" if names else ""), **rec)

    def complete(self, prompt: str, system: str = "", fmt: dict | None = None, think: bool | None = None,
                 purpose: str = "") -> str:
        """One plain request (no tools): the reply's text."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return "".join(d.text for d in self.chat(msgs, None, fmt, think=think, purpose=purpose) if d.kind == "content")


def make_backend(provider: str, base: str | None = None, key: str | None = None, num_ctx: int = 32768,
                 **kw) -> Backend:
    """The Backend for a provider id: local (the engine or the user's Ollama), openai, anthropic, gemini."""
    if provider in ("local", "engine", "ollama"):
        if not base:
            raise BackendError("No local engine address.")
        return OllamaBackend(base, num_ctx=num_ctx, **kw)
    if not key:
        raise CloudError(f"No {CLOUD_PROVIDERS[provider].label} API key set. Add an API key in Settings.")
    cls = {"openai": OpenAIBackend, "anthropic": AnthropicBackend, "gemini": GeminiBackend}[provider]
    return cls(key, base, **kw)


# ===== LOOP =====
# Roadmap v0.4 Stage 2: the app's own agent loop behind the AgentLoop contract. Core, the tools and the council
# never import a harness library; an adapter (this loop, or Strands as the bake-off challenger) turns
# (messages, model, tools, budget) into LoopEvents.

LOOP_PARALLEL_TOOLS = 4
LOOP_TOOL_TIMEOUT_S = 90
LOOP_KEEP_TOOL_RESULTS = 5  # older tool results are pruned to a preview (the Models log keeps the originals)
LOOP_PRUNED_PREVIEW = 240
LOOP_SPILL_CHARS = 8000  # a longer tool result goes to storage; the model gets a preview and a locator
LOOP_REPEAT_NUDGE = 3
LOOP_MAX_CHECK_ROUNDS = 2  # completion-check reminders before an answer is shown with its failures marked
LOOP_HARD_TURNS = 200  # a safety stop if a model loops without spending budget
LOOP_STOP_GRACE_S = 0.5  # Stop: how long running tools get to finish before the loop stops waiting for them


@dataclass
class ToolResult:
    text: str
    images: list[bytes] = field(default_factory=list)
    refs: list[dict] = field(default_factory=list)  # what was opened: {"file", "page"} for manual pages


@dataclass
class AgentTool:
    """A tool the loop offers: name, description, JSON-schema parameters and run(args, ctx) -> ToolResult.
    Aliases are old names that still work (search_manuals -> search) but aren't offered to the model."""
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, "LoopContext"], ToolResult]
    aliases: tuple[str, ...] = ()
    needs_vision: bool = False
    needs_web: bool = False
    timeout_s: float = LOOP_TOOL_TIMEOUT_S

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class LoopEvent:
    """thinking | delta | tool_start | tool_end | notice | budget | usage | stats | answer | error"""
    kind: str
    text: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class Budget:
    """D3: max tool calls per answer (None = unlimited), max time per answer, repeat-call nudge threshold."""
    max_tool_calls: int | None = 25
    max_seconds: float | None = None
    repeat_nudge: int = LOOP_REPEAT_NUDGE
    max_images: int = 4  # Stage 5: tool images kept visible to the model (older ones become a placeholder)


@dataclass
class LoopContext:
    stop: threading.Event
    spills: dict[str, str] = field(default_factory=dict)
    read: set = field(default_factory=set)  # (file, page) opened during this answer
    calls: list[dict] = field(default_factory=list)  # every tool call: name, arguments, seconds, ok
    questions: list[str] = field(default_factory=list)  # the user's messages, newest first (search keeps to their area)


def user_questions(messages: list[dict], n: int = 3) -> list[str]:
    """The text of the last `n` user messages, newest first."""
    out = []
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        out.append(str(c or ""))
        if len(out) >= n:
            break
    return out


def tool_summary(name: str, text: str) -> str:
    """A few words on a tool's result for the tool timeline (Stage 3): "8 hits", "2,140 characters"."""
    text = text or ""
    base = name.split("__")[-1]
    if base in ("search", "search_manuals"):
        n = len(re.findall(r"(?m)^\[\d+\] ", text))
        kept = re.search(r"\(Kept to area: (.+?), (?:from|as asked)", text)
        return (f"{n} hit{'s' if n != 1 else ''}" + (f" · {kept.group(1)}" if kept else "")) if n else "no matches"
    first = text.strip().split("\n", 1)[0]
    if first.startswith(("No ", "Unknown tool", "The tool")):
        return _cut(first, 90)
    if base in ("read_page", "open", "get_table", "read_more"):
        return f"{len(text):,} characters"
    lines = [x for x in text.splitlines() if x.strip()]
    return f"{len(lines)} line{'s' if len(lines) != 1 else ''}" if len(lines) > 1 else _cut(first, 90)


def _inputs_schema(inputs: dict) -> dict:
    """A JSON schema from v0.3-style tool inputs ({"query": {"type": "string", "nullable": True}})."""
    props, req = {}, []
    for k, v in (inputs or {}).items():
        props[k] = {"type": v.get("type", "string"), "description": v.get("description", "")}
        if not v.get("nullable"):
            req.append(k)
    return {"type": "object", "properties": props, "required": req}


def store_tools(library: "Library") -> list[AgentTool]:
    """The knowledge-store tools under their Stage 2 names, with the v0.3 names as aliases."""
    def wrap(t, name: str | None = None, aliases: tuple = (), refs: Callable[[dict], list[dict]] | None = None):
        def run(args: dict, ctx: LoopContext) -> ToolResult:
            clean = {k: v for k, v in args.items() if k in t.inputs}
            if isinstance(t, SearchManualsTool):
                clean["questions"] = list(getattr(ctx, "questions", None) or [])
            text = t.forward(**clean)
            return ToolResult(str(text), refs=refs(args) if refs else [])
        return AgentTool(name or t.name, t.description, _inputs_schema(t.inputs), run, aliases)

    counts = lambda: library.page_counts()  # noqa: E731

    def page_refs(args: dict) -> list[dict]:
        ref = _page_ref({"file": args.get("file"), "page": args.get("page")}, counts())
        return [ref] if ref else []

    def evidence_refs(args: dict) -> list[dict]:
        ev = str(args.get("evidence_id", ""))
        if not ev.startswith("pg:"):
            return []
        try:
            got = library.open_evidence(ev)
        except (KeyError, ValueError):
            return []
        return [{"file": got["file"], "page": got["page"]}] if got.get("file") in counts() else []

    tools = [wrap(SearchManualsTool(library), "search", ("search_manuals",)),
             wrap(ReadPageTool(library), "read_page", (), page_refs),
             wrap(ListManualsTool(library), "list_sources", ("list_manuals",))]
    if hasattr(library, "open_evidence"):
        tools += [wrap(OpenEvidenceTool(library), "open", (), evidence_refs), wrap(GetSpecTool(library)),
                  wrap(GetTableTool(library)), wrap(LookupDtcTool(library)), wrap(LookupDiagTool(library))]
    if hasattr(library, "catalogue"):
        tools.append(wrap(CatalogueTool(library)))
    return tools


_TOOL_CALL_TEXT = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def text_tool_calls(text: str, names: set[str]) -> list[dict]:
    """Tool calls a model wrote as text instead of calling (<tool_call>{...}</tool_call>, or a bare JSON object
    with name and arguments): the fallback for models whose template doesn't produce native calls."""
    found = [m.group(1) for m in _TOOL_CALL_TEXT.finditer(text or "")]
    if not found:
        blob = (text or "").strip()
        if blob.startswith("{") and blob.endswith("}"):
            found = [blob]
    calls = []
    for raw in found:
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("name") in names and isinstance(obj.get("arguments", {}), dict):
            calls.append({"id": f"text_{len(calls) + 1}", "name": obj["name"], "arguments": obj.get("arguments") or {}})
    return calls


class OwnLoop:
    """The default AgentLoop adapter (D1'). One turn: request -> stream -> schedule tools -> execute (in parallel,
    each with its own timeout) -> settle results in call order. Runs until the model stops calling tools and its
    answer passes the completion check, inside the budget (D3: reminders at 50 % and 80 %, then tools off and a
    write-up). Old tool results are pruned and long ones spilled; Stop is checked between every step."""
    name = "own"

    def __init__(self, tools: list[AgentTool], system: str = "", check: Callable[[str, LoopContext], list[str]] | None = None,
                 parallel: int = LOOP_PARALLEL_TOOLS) -> None:
        self.tools = {t.name: t for t in tools}
        self.alias = {a: t.name for t in tools for a in t.aliases}
        self.system, self.check, self.parallel = system, check, parallel

    # -- context management --
    @staticmethod
    def prune(messages: list[dict], keep: int = LOOP_KEEP_TOOL_RESULTS) -> None:
        """Shorten tool results older than the last `keep` and drop their images (in place)."""
        tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        for i in tool_idx[:-keep] if keep else tool_idx:
            m = messages[i]
            if m.get("pruned"):
                continue
            text = m.get("content") or ""
            if len(text) > LOOP_PRUNED_PREVIEW:
                m["content"] = text[:LOOP_PRUNED_PREVIEW] + " […pruned: call the tool again for the full result]"
            if m.get("images"):
                m["content"] += f" [{len(m['images'])} image(s) removed]"
                m["images"] = []
            m["pruned"] = True

    def _spill(self, ctx: LoopContext, text: str) -> str:
        if len(text) <= LOOP_SPILL_CHARS:
            return text
        key = f"spill:{len(ctx.spills) + 1}"
        ctx.spills[key] = text
        return (text[:LOOP_SPILL_CHARS] + f"\n[…{len(text) - LOOP_SPILL_CHARS:,} more characters: "
                f'call read_more with locator "{key}" and part 2]')

    def _read_more(self) -> AgentTool:
        def run(args: dict, ctx: LoopContext) -> ToolResult:
            text = ctx.spills.get(str(args.get("locator", "")))
            if text is None:
                return ToolResult(f'No stored result "{args.get("locator")}".')
            part = max(1, int(args.get("part") or 2))
            piece = text[(part - 1) * LOOP_SPILL_CHARS:part * LOOP_SPILL_CHARS]
            more = len(text) > part * LOOP_SPILL_CHARS
            return ToolResult((piece or "(nothing more)") + (f"\n[more: part {part + 1}]" if more else ""))
        return AgentTool("read_more", "Read the rest of a long tool result that was cut, by its locator.",
                         {"type": "object", "properties": {"locator": {"type": "string"}, "part": {"type": "integer"}},
                          "required": ["locator"]}, run)

    # -- the loop --
    def _execute(self, call: dict, ctx: LoopContext) -> tuple[ToolResult, float, bool]:
        name = self.alias.get(call["name"], call["name"])
        tool = self.tools.get(name) or (self._read_more() if name == "read_more" else None)
        t0 = time.perf_counter()
        if tool is None:
            return ToolResult(f'Unknown tool "{call["name"]}". Tools: {", ".join(sorted(self.tools))}.'), 0.0, False
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        if "_raw" in args:
            return ToolResult(f'The arguments for {name} weren\'t valid JSON: {str(args["_raw"])[:200]}'), 0.0, False
        try:
            res = tool.run(args, ctx)
            ok = True
        except TypeError as e:
            res, ok = ToolResult(f"{name}: wrong arguments ({_one_line(e)})."), False
        except Exception as e:  # a tool failure is a tool result, not the end of the answer
            res, ok = ToolResult(f"{name} failed: {type(e).__name__}: {_one_line(e)}"), False
        return res, time.perf_counter() - t0, ok

    def run(self, model: "ChatModel", messages: list[dict], budget: Budget | None = None,
            stop: threading.Event | None = None, tools_on: bool = True) -> Iterator[LoopEvent]:
        """`messages` is the conversation so far plus the new user message; it is extended in place with this
        turn's assistant and tool messages (the session keeps it)."""
        budget = budget or Budget()
        ctx = LoopContext(stop=stop or threading.Event(), questions=user_questions(messages))
        msgs = messages
        if self.system and not (msgs and msgs[0]["role"] == "system"):
            msgs.insert(0, {"role": "system", "content": self.system})
        specs = [t.spec() for t in self.tools.values() if not (t.needs_vision and not model.vision)]
        if specs:
            specs.append(self._read_more().spec())
        names = {s["name"] for s in specs} | set(self.alias)
        t0 = time.perf_counter()
        stats = {"requests": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0, "ttft_s": None, "adapter": self.name}
        warned: set[int] = set()
        repeats: dict[str, int] = {}
        checks = 0
        limit_hit = False
        answer = ""
        for _turn in range(LOOP_HARD_TURNS):
            if ctx.stop.is_set():
                yield LoopEvent("answer", answer, {"stopped": True, "read": ctx.read, "calls": ctx.calls})
                return
            used, elapsed = stats["tool_calls"], time.perf_counter() - t0
            frac = max((used / budget.max_tool_calls) if budget.max_tool_calls else 0,
                       (elapsed / budget.max_seconds) if budget.max_seconds else 0)
            over = frac >= 1
            reminders = []
            for mark in (50, 80):
                if frac * 100 >= mark and mark not in warned and not over:
                    warned.add(mark)
                    reminders.append(f"Budget: {mark} % used ({used} tool calls"
                                     + (f" of {budget.max_tool_calls}" if budget.max_tool_calls else "")
                                     + f", {elapsed:.0f} s). Start wrapping up: finish what you need and answer.")
            if over and not limit_hit:
                limit_hit = True
                reminders.append(LOOP_BUDGET_TEXT)
                yield LoopEvent("budget", "limit", {"tool_calls": used, "seconds": round(elapsed, 1)})
            if reminders:
                msgs.append({"role": "user", "content": "[System reminder] " + " ".join(reminders)})
            self.prune(msgs)
            enforce_image_budget(msgs, budget.max_images)
            offer = specs if tools_on and not over else None
            text, thinking, calls, done = [], [], [], None
            try:
                for d in model.chat(msgs, offer, stop=ctx.stop, purpose="agent"):
                    if d.kind == "content":
                        text.append(d.text)
                        yield LoopEvent("delta", d.text)
                    elif d.kind == "thinking":
                        thinking.append(d.text)
                        yield LoopEvent("thinking", d.text)
                    elif d.kind == "tool_calls":
                        calls = d.tool_calls
                    elif d.kind == "done":
                        done = d
            except Exception as e:
                if ctx.stop.is_set():  # Stop cut the stream: keep what was written
                    yield LoopEvent("answer", "".join(text) or answer, {"stopped": True, "read": ctx.read,
                                                                        "calls": ctx.calls})
                    return
                yield LoopEvent("error", _one_line(e), {"exception": e})
                return
            stats["requests"] += 1
            if done is not None:
                stats["tokens_in"] += done.usage.get("tokens_in") or 0
                stats["tokens_out"] += done.usage.get("tokens_out") or 0
                if stats["ttft_s"] is None:
                    stats["ttft_s"] = done.timings.get("ttft_s")
                yield LoopEvent("usage", "", {**done.usage, **done.timings})
            if ctx.stop.is_set():
                yield LoopEvent("answer", "".join(text) or answer, {"stopped": True, "read": ctx.read, "calls": ctx.calls})
                return
            content = "".join(text)
            if not calls and offer:
                calls = text_tool_calls(content, names)
                if calls:
                    content = ""
            msgs.append({"role": "assistant", "content": content, "tool_calls": calls,
                         "replay": done.replay if done is not None else {}})
            if not calls:
                answer = content
                problems = self.check(answer, ctx) if self.check else []
                if problems and checks < LOOP_MAX_CHECK_ROUNDS and not over and not ctx.stop.is_set():
                    checks += 1
                    yield LoopEvent("notice", "completion check: " + "; ".join(problems))
                    msgs.append({"role": "user", "content": "[System reminder] Before finishing, fix this: "
                                 + "; ".join(problems)})
                    continue
                stats["seconds"] = round(time.perf_counter() - t0, 2)
                yield LoopEvent("stats", "", stats)
                yield LoopEvent("answer", answer, {"read": ctx.read, "calls": ctx.calls, "problems": problems,
                                                   "budget_hit": limit_hit})
                return
            # schedule and run the turn's tools in parallel, then settle results in call order
            for c in calls:
                yield LoopEvent("tool_start", c["name"], {"id": c["id"], "arguments": c.get("arguments")})
            results: dict[str, tuple[ToolResult, float, bool]] = {}
            from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

            pool = ThreadPoolExecutor(max_workers=max(1, min(self.parallel, len(calls))), thread_name_prefix="tool")
            start = time.perf_counter()
            futs = {pool.submit(contextvars.copy_context().run, self._execute, c, ctx): c for c in calls}
            limit = {f: (self.tools.get(self.alias.get(c["name"], c["name"])) or self._read_more()).timeout_s
                     for f, c in futs.items()}  # each tool has its own time limit
            pending, stop_seen = set(futs), None
            while pending:
                now = time.perf_counter()
                for f in [f for f in pending if now - start > limit[f]]:
                    pending.discard(f)
                    f.cancel()
                    results[futs[f]["id"]] = (ToolResult("The tool took too long and was stopped."), limit[f], False)
                if ctx.stop.is_set():  # cooperative Stop: a short grace period, then stop waiting
                    stop_seen = stop_seen or now
                    if now - stop_seen > LOOP_STOP_GRACE_S:
                        break
                if not pending:
                    break
                done_now, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for f in done_now:
                    results[futs[f]["id"]] = f.result()
            for f in pending:
                f.cancel()
                results[futs[f]["id"]] = (ToolResult("The tool was stopped."), time.perf_counter() - start, False)
            pool.shutdown(wait=False, cancel_futures=True)
            for c in calls:
                res, secs, ok = results[c["id"]]
                stats["tool_calls"] += 1
                key = json.dumps([self.alias.get(c["name"], c["name"]), c.get("arguments")], sort_keys=True, default=str)
                repeats[key] = repeats.get(key, 0) + 1
                for r in res.refs:
                    ctx.read.add((r["file"], r["page"]))
                ctx.calls.append({"name": c["name"], "arguments": c.get("arguments"), "seconds": round(secs, 3),
                                  "ok": ok})
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                             "content": self._spill(ctx, res.text), "images": res.images if model.vision else []})
                yield LoopEvent("tool_end", c["name"], {"id": c["id"], "seconds": round(secs, 3), "ok": ok,
                                                        "preview": res.text[:200], "refs": res.refs,
                                                        "summary": tool_summary(c["name"], res.text)})
            nudges = [k for k, n in repeats.items() if n == budget.repeat_nudge]
            if nudges:
                msgs.append({"role": "user", "content": "[System reminder] You made the same tool call "
                             f"{budget.repeat_nudge} times with the same arguments. Change approach or answer with "
                             "what you have."})
        yield LoopEvent("error", "The model kept calling tools without finishing.", {})


def compact_history(messages: list[dict]) -> list[dict]:
    """What a session keeps after a turn: tool results shortened and images dropped, thinking never kept (it isn't
    in the messages), system message dropped (the loop adds the current one)."""
    out = []
    for m in messages:
        if m["role"] == "system":
            continue
        m = dict(m)
        if m["role"] == "tool":
            text = m.get("content") or ""
            m["content"] = text if len(text) <= 1500 else text[:1500] + " […]"
            m["images"] = []
        if m["role"] == "user" and m.get("images"):
            m["content"] = (m.get("content") or "") + f" [{len(m['images'])} photo(s) attached earlier]"
            m["images"] = []
        out.append(m)
    return out


# ---- Strands challenger adapter (Stage 2 bake-off) ----
STRANDS_MAX_TOKENS = 8192  # reply cap for Strands' cloud providers (Anthropic requires one)
LOOP_BUDGET_TEXT = ("Budget reached: tools are off now. Write up what you found, with its sources, and say what is "
                    "left to check.")
_STRANDS: "SimpleNamespace | None" = None


def _img_format(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if b[:4] == b"GIF8":
        return "gif"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    return "png"


def to_strands_messages(messages: list[dict]) -> list[dict]:
    """Provider-neutral messages -> Strands (Bedrock-style) messages. The system message is dropped (it goes in
    `system_prompt`); tool results become toolResult blocks in a user message; consecutive turns of one role are
    merged into one message."""
    out: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        imgs = [{"image": {"format": _img_format(b), "source": {"bytes": b}}} for b in m.get("images") or []]
        if role == "tool":
            body = [{"text": m.get("content") or "(empty)"}] + imgs
            add("user", [{"toolResult": {"toolUseId": m.get("tool_call_id") or "", "status": "success",
                                         "content": body}}])
        elif role == "assistant":
            blocks = [{"text": m["content"]}] if m.get("content") else []
            blocks += [{"toolUse": {"toolUseId": c["id"], "name": c["name"],
                                    "input": c["arguments"] if isinstance(c.get("arguments"), dict) else {}}}
                       for c in m.get("tool_calls") or []]
            add("assistant", blocks or [{"text": "(no reply)"}])
        else:
            text = m.get("content") or ""
            add("user", ([{"text": text}] if text or not imgs else []) + imgs)
    return out


def from_strands_messages(smsgs: list[dict]) -> list[dict]:
    """Strands messages -> provider-neutral messages (the inverse of to_strands_messages; reasoning is dropped)."""
    out: list[dict] = []
    names: dict[str, str] = {}
    for m in smsgs:
        texts, imgs, calls = [], [], []
        for b in m.get("content") or []:
            if "text" in b:
                texts.append(b["text"])
            elif "image" in b:
                data = (b["image"].get("source") or {}).get("bytes")
                if data:
                    imgs.append(data)
            elif "toolUse" in b:
                tu = b["toolUse"]
                names[tu["toolUseId"]] = tu["name"]
                calls.append({"id": tu["toolUseId"], "name": tu["name"], "arguments": tu.get("input") or {}})
            elif "toolResult" in b:
                tr = b["toolResult"]
                parts = tr.get("content") or []
                text = "\n".join(c["text"] if "text" in c else json.dumps(c["json"], default=str)
                                 for c in parts if "text" in c or "json" in c)
                pics = [(c["image"].get("source") or {}).get("bytes") for c in parts if "image" in c]
                out.append({"role": "tool", "tool_call_id": tr.get("toolUseId", ""),
                            "name": names.get(tr.get("toolUseId", ""), ""), "content": text,
                            "images": [p for p in pics if p]})
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": "".join(texts), "tool_calls": calls})
        elif texts or imgs:
            out.append({"role": "user", "content": "\n".join(texts), "images": imgs})
    return out


def _strands_text(message: dict | None) -> str:
    return "".join(b.get("text", "") for b in (message or {}).get("content") or [] if "text" in b)


def _strands_image_budget(smsgs: list[dict], budget: int) -> None:
    """enforce_image_budget on Strands messages: the newest `budget` tool-result images stay."""
    seen = 0
    for m in reversed(smsgs):
        if m.get("role") != "user":
            continue
        for b in reversed(m.get("content") or []):
            tr = b.get("toolResult") if isinstance(b, dict) else None
            if not tr:
                continue
            new, gone = [], 0
            for c in tr.get("content") or []:
                if "image" in c:
                    if seen >= budget:
                        gone += 1
                        continue
                    seen += 1
                new.append(c)
            if gone:
                new.append({"text": f"[{gone} image(s) hidden: only the last {budget} stay visible]"})
                tr["content"] = new


def _prune_strands(smsgs: list[dict], done: set, keep: int = LOOP_KEEP_TOOL_RESULTS) -> None:
    """The own loop's prune on Strands messages: tool results older than the last `keep` are shortened and lose
    their images (in place; `done` holds the ids already pruned)."""
    results = [b["toolResult"] for m in smsgs if m["role"] == "user"
               for b in m.get("content") or [] if "toolResult" in b]
    for tr in results[:-keep] if keep else results:
        tid = tr.get("toolUseId")
        if tid in done:
            continue
        done.add(tid)
        new, dropped = [], 0
        for c in tr.get("content") or []:
            if "image" in c:
                dropped += 1
                continue
            if "text" in c and len(c["text"]) > LOOP_PRUNED_PREVIEW:
                c = {"text": c["text"][:LOOP_PRUNED_PREVIEW] + " […pruned: call the tool again for the full result]"}
            new.append(c)
        if dropped:
            new.append({"text": f"[{dropped} image(s) removed]"})
        tr["content"] = new or [{"text": "(pruned)"}]


def _strands_kit() -> "SimpleNamespace":
    """Strands' classes and the app's two model classes for it, imported on first use (the own loop never pays
    the import)."""
    global _STRANDS
    if _STRANDS is not None:
        return _STRANDS
    from strands import Agent
    from strands.agent.conversation_manager import NullConversationManager
    from strands.hooks import (AfterModelCallEvent, AfterToolCallEvent, BeforeModelCallEvent, BeforeToolCallEvent,
                               HookProvider)
    from strands.models import Model
    from strands.models.ollama import OllamaModel
    from strands.tools.tools import PythonAgentTool

    class ThinkingOllama(OllamaModel):
        """Strands' Ollama provider plus the `think` switch (num_ctx and keep_alive go in its own config)."""

        def __init__(self, host: str, think: bool | None = None, **config: Any) -> None:
            super().__init__(host, **config)
            self._think = think

        def format_request(self, *a: Any, **k: Any) -> dict:
            req = super().format_request(*a, **k)
            if self._think is not None:
                req["think"] = self._think
            return req

    class AppModel(Model):
        """A Strands model that talks through the app's own ChatModel (its backends and Models log). Used for
        models with no Strands provider mapping (the test fakes) and for a harness-only comparison."""

        def __init__(self, chat: "ChatModel") -> None:
            self.chat = chat
            self.config = {"model_id": chat.model}

        def update_config(self, **config: Any) -> None:
            self.config.update(config)

        def get_config(self) -> dict:
            return self.config

        async def structured_output(self, output_model: Any, prompt: Any, system_prompt: str | None = None,
                                    **kwargs: Any):  # pragma: no cover - the app's format pass is used instead
            raise NotImplementedError("structured output goes through the app's format pass")
            yield {}

        async def stream(self, messages: list, tool_specs: list | None = None, system_prompt: str | None = None,
                         **kwargs: Any):
            msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) \
                + from_strands_messages(messages)
            tools = [{"name": s["name"], "description": s.get("description", ""),
                      "parameters": (s.get("inputSchema") or {}).get("json") or {}} for s in tool_specs or []]
            yield {"messageStart": {"role": "assistant"}}
            open_kind, calls, usage, t0 = None, [], {}, time.perf_counter()
            for d in self.chat.chat(msgs, tools or None, stop=kwargs.get("cancel_signal"), purpose="agent"):
                if d.kind in ("thinking", "content") and d.text:
                    kind = "reasoning" if d.kind == "thinking" else "text"
                    if open_kind != kind:
                        if open_kind:
                            yield {"contentBlockStop": {}}
                        yield {"contentBlockStart": {"start": {}}}
                        open_kind = kind
                    delta = {"reasoningContent": {"text": d.text}} if kind == "reasoning" else {"text": d.text}
                    yield {"contentBlockDelta": {"delta": delta}}
                elif d.kind == "tool_calls":
                    calls = d.tool_calls
                elif d.kind == "done":
                    usage = d.usage
            if open_kind:
                yield {"contentBlockStop": {}}
            for c in calls:
                yield {"contentBlockStart": {"start": {"toolUse": {"name": c["name"], "toolUseId": c["id"]}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(c.get("arguments") or {})}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use" if calls else "end_turn"}}
            tin, tout = usage.get("tokens_in") or 0, usage.get("tokens_out") or 0
            yield {"metadata": {"usage": {"inputTokens": tin, "outputTokens": tout, "totalTokens": tin + tout},
                                "metrics": {"latencyMs": int((time.perf_counter() - t0) * 1000)}}}

    class Hooks(HookProvider):
        def __init__(self, callbacks: list) -> None:
            self.callbacks = callbacks

        def register_hooks(self, registry: Any, **kwargs: Any) -> None:
            for event, fn in self.callbacks:
                registry.add_callback(event, fn)

    _STRANDS = SimpleNamespace(Agent=Agent, Null=NullConversationManager, Hooks=Hooks, Tool=PythonAgentTool,
                               BeforeTool=BeforeToolCallEvent, AfterTool=AfterToolCallEvent,
                               BeforeModel=BeforeModelCallEvent, AfterModel=AfterModelCallEvent,
                               ThinkingOllama=ThinkingOllama, AppModel=AppModel)
    return _STRANDS


def strands_model(model: "ChatModel", native: bool = True) -> tuple[Any, bool]:
    """The Strands model for one of the app's models: Strands' own providers (Ollama with think + num_ctx, OpenAI,
    Anthropic, Gemini; Stage 2 step 5), or the app's backends through AppModel when `native` is off or the backend
    has no mapping. Returns (model, native?)."""
    k = _strands_kit()
    b = model.backend
    if native and isinstance(b, OllamaBackend):
        return k.ThinkingOllama(b.base, think=model.think, model_id=model.model, keep_alive=b.keep_alive,
                                options={"num_ctx": b.num_ctx, **model.options}), True
    if native and isinstance(b, OpenAIBackend):
        from strands.models.openai import OpenAIModel
        return OpenAIModel(client_args={"api_key": b.key, "base_url": b.base + "/v1", "timeout": CLOUD_TIMEOUT_S},
                           model_id=model.model, params=dict(model.options)), True
    if native and isinstance(b, AnthropicBackend):
        from strands.models.anthropic import AnthropicModel
        return AnthropicModel(client_args={"api_key": b.key, "base_url": b.base, "timeout": CLOUD_TIMEOUT_S},
                              model_id=model.model, max_tokens=STRANDS_MAX_TOKENS, params=dict(model.options)), True
    if native and isinstance(b, GeminiBackend):
        from strands.models.gemini import GeminiModel
        return GeminiModel(client_args={"api_key": b.key, "http_options": {"base_url": b.base,
                                                                           "timeout": CLOUD_TIMEOUT_S * 1000}},
                           model_id=model.model, params=dict(model.options)), True
    return k.AppModel(model), False


class StrandsLoop:
    """The challenger AgentLoop adapter (Stage 2 step 5): Strands' Agent runs the same tools, with the same
    contract events, budgets (50/80 % reminders, then tools off and a write-up), repeat nudge, completion check,
    pruning, spill + read_more, per-tool timeouts and Stop. Model calls go to Strands' own providers and are written
    to the Models log from its hooks. Picked in Settings (`harness`); the bake-off decides the default."""
    name = "strands"

    def __init__(self, tools: list[AgentTool], system: str = "", check: Callable[[str, LoopContext], list[str]] | None = None,
                 parallel: int = LOOP_PARALLEL_TOOLS, native: bool = True) -> None:
        self._own = OwnLoop(tools, system, check, parallel)
        self.tools, self.alias, self.system, self.check = self._own.tools, self._own.alias, system, check
        self.native = native

    def run(self, model: "ChatModel", messages: list[dict], budget: Budget | None = None,
            stop: threading.Event | None = None, tools_on: bool = True) -> Iterator[LoopEvent]:
        budget = budget or Budget()
        ctx = LoopContext(stop=stop or threading.Event(), questions=user_questions(messages))
        try:
            k = _strands_kit()
            smodel, native = strands_model(model, self.native)
        except Exception as e:  # noqa: BLE001 - an install problem is an answer error, not a crash
            yield LoopEvent("error", f"Strands isn't available: {_one_line(e)}", {"exception": e})
            return
        if self.system and not (messages and messages[0]["role"] == "system"):
            messages.insert(0, {"role": "system", "content": self.system})
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        own, lock, q = self._own, threading.Lock(), queue.Queue()
        st: dict = {"attempted": 0, "used": 0, "over": False, "writeup": False, "warned": set(), "repeats": {},
                    "t0": time.perf_counter(), "usage": {}, "call_t0": None, "ttft": None, "results": {},
                    "pruned": set()}
        stats = {"requests": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0, "ttft_s": None, "adapter": self.name}

        def frac() -> tuple[float, float]:
            el = time.perf_counter() - st["t0"]
            return max((st["used"] / budget.max_tool_calls) if budget.max_tool_calls else 0,
                       (el / budget.max_seconds) if budget.max_seconds else 0), el

        def make(tool: AgentTool):
            def fn(tool_use: dict, **_: Any) -> dict:
                args = tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {}
                call = {"id": tool_use["toolUseId"], "name": tool.name, "arguments": args}
                from concurrent.futures import ThreadPoolExecutor
                from concurrent.futures import TimeoutError as FutTimeout
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool")
                try:  # each tool has its own time limit, as in the own loop
                    res, secs, ok = pool.submit(contextvars.copy_context().run, own._execute, call,
                                                ctx).result(timeout=tool.timeout_s)
                except FutTimeout:
                    res, secs, ok = ToolResult("The tool took too long and was stopped."), tool.timeout_s, False
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
                with lock:
                    for r in res.refs:
                        ctx.read.add((r["file"], r["page"]))
                    ctx.calls.append({"name": tool_use["name"], "arguments": args, "seconds": round(secs, 3), "ok": ok})
                    st["results"][call["id"]] = (res, secs, ok)
                    text = own._spill(ctx, res.text)
                body = [{"text": text}] + ([{"image": {"format": _img_format(b), "source": {"bytes": b}}}
                                            for b in res.images] if model.vision else [])
                return {"toolUseId": call["id"], "status": "success" if ok else "error", "content": body}
            return fn

        offered = [t for t in self.tools.values() if not (t.needs_vision and not model.vision)]
        if offered:
            offered.append(own._read_more())
        stools = {t.name: k.Tool(t.name, {"name": t.name, "description": t.description,
                                          "inputSchema": {"json": t.parameters}}, make(t)) for t in offered}

        def before_tool(ev: Any) -> None:
            name = ev.tool_use["name"]
            if ev.selected_tool is None and self.alias.get(name) in stools:  # v0.3 names still work
                ev.selected_tool = stools[self.alias[name]]
            with lock:
                st["attempted"] += 1
                over = (bool(budget.max_tool_calls) and st["attempted"] > budget.max_tool_calls) or frac()[0] >= 1
                first = over and not st["over"]
                st["over"] = st["over"] or over
            if over:
                ev.cancel_tool = LOOP_BUDGET_TEXT
                if first:
                    q.put(LoopEvent("budget", "limit", {"tool_calls": st["used"],
                                                        "seconds": round(frac()[1], 1)}))
                    ev.agent.cancel(after_current_tools=True)
                return
            q.put(LoopEvent("tool_start", name, {"id": ev.tool_use["toolUseId"], "arguments": ev.tool_use.get("input")}))

        def after_tool(ev: Any) -> None:
            if ev.cancel_message is not None:
                return
            name, tid = ev.tool_use["name"], ev.tool_use["toolUseId"]
            notes = []
            with lock:
                st["used"] += 1
                stats["tool_calls"] += 1
                key = json.dumps([self.alias.get(name, name), ev.tool_use.get("input")], sort_keys=True, default=str)
                n = st["repeats"][key] = st["repeats"].get(key, 0) + 1
                f, el = frac()
                for mark in (50, 80):
                    if f * 100 >= mark and mark not in st["warned"] and f < 1:
                        st["warned"].add(mark)
                        notes.append(f"Budget: {mark} % used ({st['used']} tool calls"
                                     + (f" of {budget.max_tool_calls}" if budget.max_tool_calls else "")
                                     + f", {el:.0f} s). Start wrapping up: finish what you need and answer.")
                if n == budget.repeat_nudge:
                    notes.append(f"You made the same tool call {budget.repeat_nudge} times with the same arguments. "
                                 "Change approach or answer with what you have.")
                res, secs, ok = st["results"].get(tid, (None, ev.duration or 0.0, ev.exception is None))
            if notes and isinstance(ev.result, dict):  # reminders ride on the tool result: never between a call and it
                r = dict(ev.result)
                r["content"] = list(r.get("content") or []) + [{"text": "[System reminder] " + " ".join(notes)}]
                ev.result = r
            text = res.text if res is not None else _strands_text({"content": (ev.result or {}).get("content")})
            q.put(LoopEvent("tool_end", name, {"id": tid, "seconds": round(secs, 3), "ok": ok, "preview": text[:200],
                                               "refs": res.refs if res is not None else [],
                                               "summary": tool_summary(name, text)}))

        def before_model(ev: Any) -> None:
            _prune_strands(ev.agent.messages, st["pruned"])
            _strands_image_budget(ev.agent.messages, budget.max_images)
            f, el = frac()
            if budget.max_seconds and el >= budget.max_seconds and not st["writeup"] and not st["over"]:
                st["over"] = True
                q.put(LoopEvent("budget", "limit", {"tool_calls": st["used"], "seconds": round(el, 1)}))
                ev.cancel = LOOP_BUDGET_TEXT
                return
            st.update(call_t0=time.perf_counter(), ttft=None, usage={})

        def after_model(ev: Any) -> None:
            secs = time.perf_counter() - (st["call_t0"] or time.perf_counter())
            u = st["usage"]
            with lock:
                stats["requests"] += 1
                stats["tokens_in"] += u.get("tokens_in") or 0
                stats["tokens_out"] += u.get("tokens_out") or 0
                if stats["ttft_s"] is None:
                    stats["ttft_s"] = st["ttft"]
            q.put(LoopEvent("usage", "", {**u, "ttft_s": st["ttft"], "seconds": round(secs, 3)}))
            if not native or not TELEMETRY.on("models", "error"):
                return  # AppModel requests are logged by ChatModel itself
            rec = {"model": model.model, "provider": model.provider, "role": model.role or None, "adapter": self.name,
                   "options": {"think": model.think, **model.options}, "seconds": round(secs, 3),
                   "ttft_s": round(st["ttft"], 3) if st["ttft"] is not None else None, **u}
            if ev.exception is not None:
                TELEMETRY.error("request", f"{model.model} failed: {_one_line(ev.exception)}", ev.exception,
                                stream="models", **rec)
                return
            msg = ev.stop_response.message if ev.stop_response else {}
            calls = [b["toolUse"] for b in msg.get("content") or [] if "toolUse" in b]
            reply = _strands_text(msg)
            detail = TELEMETRY.on("models", "detail")
            rec["tool_calls"] = [{"name": c["name"], "arguments": c.get("input") if detail else
                                  _cut(json.dumps(c.get("input"), ensure_ascii=False, default=str), 500)} for c in calls]
            if detail:
                rec["messages"] = [{"role": m["role"], "content": m.get("content") or "",
                                    **({"images": f"{len(m['images'])} image(s)"} if m.get("images") else {}),
                                    **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})}
                                   for m in from_strands_messages(ev.agent.messages)]
                rec["reply"] = reply
            else:
                rec["reply_preview"] = _cut(reply, LOG_PREVIEW)
            tout = u.get("tokens_out")
            TELEMETRY.model("request", f"{model.model}: {tout if tout is not None else '?'} tokens in {secs:.1f} s"
                            + (f", called {', '.join(c['name'] for c in calls)}" if calls else ""), **rec)

        def on_event(**kw: Any) -> None:
            if kw.get("data") or kw.get("reasoningText"):
                if st["ttft"] is None and st["call_t0"] is not None:
                    st["ttft"] = time.perf_counter() - st["call_t0"]
                q.put(LoopEvent("delta", kw["data"]) if kw.get("data") else LoopEvent("thinking", kw["reasoningText"]))
            raw = kw.get("event")
            if isinstance(raw, dict) and "metadata" in raw:
                u = raw["metadata"].get("usage") or {}
                st["usage"] = {"tokens_in": u.get("inputTokens"), "tokens_out": u.get("outputTokens")}

        model_hooks = [(k.BeforeModel, before_model), (k.AfterModel, after_model)]

        def agent_for(msgs: list, tools: list) -> Any:
            return k.Agent(model=smodel, messages=msgs, tools=tools, system_prompt=system or None,
                           callback_handler=on_event, conversation_manager=k.Null(),
                           hooks=[k.Hooks(model_hooks + ([(k.BeforeTool, before_tool), (k.AfterTool, after_tool)]
                                                         if tools else []))])

        def invoke(agent: Any, prompt: Any):
            def work() -> None:
                try:
                    q.put(("result", agent(prompt, cancel_signal=ctx.stop, limits={"turns": LOOP_HARD_TURNS})))
                except BaseException as e:  # noqa: BLE001 - handed to the consumer
                    q.put(("exc", e))
            threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True,
                             name="strands-agent").start()
            while True:
                item = q.get()
                if isinstance(item, LoopEvent):
                    yield item
                else:
                    return item

        history, last = messages[:-1], messages[-1]
        pre = to_strands_messages(history)
        start = len(pre)
        agent = agent_for(pre, list(stools.values()) if tools_on else [])
        prompt: Any = (to_strands_messages([last]) or [{"content": [{"text": ""}]}])[0]["content"]
        checks, answer, problems = 0, "", []
        try:
            while True:
                kind, res = yield from invoke(agent, prompt)
                if kind == "exc":
                    yield LoopEvent("error", _one_line(res), {"exception": res})
                    return
                answer = _strands_text(res.message)
                if ctx.stop.is_set():
                    yield LoopEvent("answer", answer, {"stopped": True, "read": ctx.read, "calls": ctx.calls})
                    return
                if st["over"] and not st["writeup"]:
                    st["writeup"] = True  # tools off: one more request without them for the write-up
                    agent = agent_for(agent.messages, [])
                    prompt = "[System reminder] " + LOOP_BUDGET_TEXT
                    continue
                if str(res.stop_reason).startswith("limit"):
                    yield LoopEvent("error", "The model kept calling tools without finishing.", {})
                    return
                problems = self.check(answer, ctx) if self.check else []
                if problems and checks < LOOP_MAX_CHECK_ROUNDS and not st["over"]:
                    checks += 1
                    yield LoopEvent("notice", "completion check: " + "; ".join(problems))
                    prompt = "[System reminder] Before finishing, fix this: " + "; ".join(problems)
                    continue
                break
        finally:  # the session keeps this turn, whatever happened
            messages.extend(from_strands_messages(agent.messages[start + 1:]))
        stats["seconds"] = round(time.perf_counter() - st["t0"], 2)
        yield LoopEvent("stats", "", stats)
        yield LoopEvent("answer", answer, {"read": ctx.read, "calls": ctx.calls, "problems": problems,
                                           "budget_hit": st["over"]})


# The agent loops the app can run, by Settings `harness` id: (label, factory). Every factory takes
# (tools, system=, check=) and returns an object with .run(model, messages, budget, stop, tools_on) -> LoopEvents.
AGENT_LOOPS: dict[str, tuple[str, Callable[..., Any]]] = {
    "own": ("Own loop", OwnLoop),
    "strands": ("Strands", StrandsLoop),
    "strands-app": ("Strands on the app's backends", lambda tools, **kw: StrandsLoop(tools, native=False, **kw)),
}


# ===== ENGINE =====
import shutil  # noqa: E402
import socket  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import requests  # noqa: E402

ENGINE_PINNED = "v0.40.9"  # tested Ollama tag
ENGINE_EXE = "smolagent-engine.exe"
ENGINE_ASSET = "ollama-windows-amd64.zip"
ENGINE_ROCM_ASSET = "ollama-windows-amd64-rocm.zip"
ENGINE_FALLBACK_PORTS = range(11436, 11461)
ENGINE_VERIFY_TEXT = "Verifying the engine…"
ENGINE_UNPACK_TEXT = "Unpacking the engine…"
EXTERNAL_OLLAMA_PORT = 11434  # the user's own Ollama; never touched


class EngineError(Exception):
    pass


class EngineStartError(EngineError):
    """The engine process failed to start or become ready; carries the engine.log tail for the UI."""

    def __init__(self, headline: str, tail: str, log_path: Path):
        super().__init__(f"{headline}\n{tail}" if tail else headline)
        self.headline, self.tail, self.log_path = headline, tail, log_path


def has_amd_gpu() -> bool:
    """True if Windows reports an AMD/Radeon video controller. False elsewhere or on error."""
    if sys.platform != "win32":
        return False
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    low = out.lower()
    return "amd" in low or "radeon" in low


@dataclass(frozen=True)
class GpuInfo:
    uuid: str
    name: str
    vram_mb: int
    pcie_gen: str
    pcie_width: str
    display: bool


GPU_QUERY = ["nvidia-smi", "--query-gpu=uuid,name,memory.total,pcie.link.gen.max,pcie.link.width.current,display_active",
             "--format=csv,noheader,nounits"]


def detect_gpus(run: Callable = subprocess.run) -> list[GpuInfo]:
    """NVIDIA GPUs in nvidia-smi order. Missing binary, failure or timeout means no GPUs."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        r = run(GPU_QUERY, capture_output=True, text=True, timeout=10, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    out: list[GpuInfo] = []
    for line in (r.stdout or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6 or not parts[0]:
            continue
        try:
            vram = int(float(parts[2]))
        except ValueError:
            vram = 0
        def _val(v: str) -> str:
            return "?" if v.startswith("[") or not v else v
        out.append(GpuInfo(parts[0], parts[1], vram, _val(parts[3]), _val(parts[4]),
                           parts[5].lower() == "enabled"))
    return out


GPU_LIVE_QUERY = ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,utilization.gpu,temperature.gpu",
                  "--format=csv,noheader,nounits"]
_gpu_live_cache: dict = {"t": 0.0, "rows": []}


def gpu_live(run: Callable = subprocess.run, now: Callable[[], float] = time.monotonic) -> list[dict]:
    """Live VRAM / load / temperature per NVIDIA GPU (roadmap Stage 12); nvidia-smi at most once a second."""
    if now() - _gpu_live_cache["t"] < 1.0:
        return _gpu_live_cache["rows"]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    rows: list[dict] = []
    try:
        r = run(GPU_LIVE_QUERY, capture_output=True, text=True, timeout=5, creationflags=flags)
        if r.returncode == 0:
            for line in (r.stdout or "").splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) < 5 or not p[0]:
                    continue
                num = lambda v: float(v) if re.fullmatch(r"\d+(\.\d+)?", v) else 0.0  # noqa: E731
                rows.append({"uuid": p[0], "used_mb": num(p[1]), "total_mb": num(p[2]), "util": num(p[3]),
                             "temp": num(p[4])})
    except (OSError, subprocess.SubprocessError):
        rows = []
    _gpu_live_cache.update(t=now(), rows=rows)
    return rows


@dataclass
class GpuChoice:
    visible: str | None  # CUDA_VISIBLE_DEVICES value; None = leave to the engine
    settings: Settings
    notices: list[str]


def resolve_gpus(s: Settings, detected: list[GpuInfo]) -> GpuChoice:
    """Which GPUs the engine may use. Pure: returns a new Settings, never edits `s` or shares its lists."""
    out = replace(s, gpus=None if s.gpus is None else list(s.gpus), gpus_known=list(s.gpus_known))
    notices: list[str] = []
    if s.cpu_only:  # explicit choice wins, even when no NVIDIA GPU was detected
        return GpuChoice("-1", out, notices)
    if not detected:
        return GpuChoice(None, out, notices)
    if s.gpus == []:
        return GpuChoice("-1", out, notices)
    uuids = [g.uuid for g in detected]
    if s.gpus is None:
        out.gpus, out.gpus_known = list(uuids), list(uuids)
        notices.append(f"Using all {len(detected)} GPUs: {', '.join(g.name for g in detected)}.")
    elif not any(u in uuids for u in out.gpus):
        out.gpus, out.gpus_known = list(uuids), list(uuids)
        notices.append(f"Your saved GPUs aren't in this PC. Using all {len(detected)} GPUs.")
    else:
        for g in detected:
            if g.uuid not in out.gpus_known:
                out.gpus_known.append(g.uuid)
                out.gpus.append(g.uuid)
                notices.append(f"New GPU found: {g.name}. In use. Change in Settings → GPUs.")
    return GpuChoice(",".join(u for u in uuids if u in out.gpus), out, notices)


def _kernel32():
    """Private kernel32 handle with typed signatures (never touches the shared windll.kernel32)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


def _kill_on_close_job(log: Callable[[str], None] = lambda m: None):
    """Windows Job Object that kills its processes when our handle closes. None elsewhere/on failure (logged)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = _kernel32()
        job = k32.CreateJobObjectW(None, None)
        if not job:
            log(f"job object: CreateJobObjectW failed (error {ctypes.get_last_error()})")
            return None
        info = EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        # 9 = JobObjectExtendedLimitInformation
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            log(f"job object: SetInformationJobObject failed (error {ctypes.get_last_error()})")
            k32.CloseHandle(job)
            return None
        return job
    except Exception as e:
        log(f"job object: setup raised {e!r}")
        return None


def _assign_to_job(job, proc: "subprocess.Popen", log: Callable[[str], None] = lambda m: None) -> bool:
    if job is None or sys.platform != "win32":
        return False
    try:
        import ctypes
        if not _kernel32().AssignProcessToJobObject(job, int(proc._handle)):
            log(f"job object: AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
            return False
        return True
    except Exception as e:
        log(f"job object: assign raised {e!r}")
        return False


def _close_job(job) -> None:
    if job is not None and sys.platform == "win32":
        try:
            _kernel32().CloseHandle(job)
        except Exception:
            pass


class Engine:
    """Our own headless, renamed copy of Ollama on its own port and models folder."""

    def __init__(self, home: Path, settings: Settings,
                 base_url: str = "https://github.com/ollama/ollama/releases/download"):
        self.home = Path(home)
        self.settings = settings
        self.base_url = base_url.rstrip("/")
        self.root = self.home / "engine"
        self._proc: subprocess.Popen | None = None
        self._log = None
        self._job = None
        self.url: str | None = None
        self.gpu_visible: str | None = None  # CUDA_VISIBLE_DEVICES value, set by Core before start
        self._lock = threading.RLock()  # start, stop and the install swap run one at a time
        self._abort = threading.Event()  # set by stop(): a start() still waiting for readiness gives up

    # ---- install ----
    def _current_path(self) -> Path:
        return self.root / "current.json"

    def _current(self) -> dict | None:
        try:
            d = json.loads(self._current_path().read_text(encoding="utf-8"))
            return d if isinstance(d, dict) and d.get("version") and d.get("exe") else None
        except (OSError, ValueError):
            return None

    def installed_version(self) -> str | None:
        cur = self._current()
        return cur["version"] if cur else None

    def is_installed(self, version: str | None = None) -> bool:
        """True when current.json names `version` (any version if None) and its exe exists."""
        cur = self._current()
        return bool(cur) and version in (None, cur["version"]) and (self.root / cur["exe"]).is_file()

    def latest_version(self) -> str:
        try:
            r = requests.head("https://github.com/ollama/ollama/releases/latest",
                              allow_redirects=True, timeout=15)
            r.raise_for_status()
        except requests.RequestException as e:
            raise EngineError(f"Could not check the latest engine version: {e}") from e
        return r.url.rstrip("/").rsplit("/", 1)[-1]

    def _download(self, url: str, dest: Path, name: str,
                  progress: Callable[[str, int, int], None] | None) -> None:
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(url, headers=headers, stream=True, timeout=30) as r:
            if r.status_code == 416 and have:  # .part is already complete
                total = have
            else:
                r.raise_for_status()
                if r.status_code == 206:
                    total = have + int(r.headers.get("Content-Length") or 0)
                else:  # server ignored Range: start over
                    have = 0
                    total = int(r.headers.get("Content-Length") or 0)
                with open(part, "ab" if have else "wb") as f:
                    done = have
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(name, done, total or done)
                total = done
        if progress:
            progress(name, total, total)
        os.replace(part, dest)

    @staticmethod
    def _parse_sums(text: str) -> dict[str, str]:
        out = {}
        for line in text.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                out[parts[1].strip().lstrip("*").removeprefix("./")] = parts[0].lower()
        return out

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def install(self, version: str = ENGINE_PINNED,
                progress: Callable[[str, int, int], None] | None = None,
                phase: Callable[[str], None] | None = None) -> str:
        """Download, verify and switch to `version`; a no-op when it is already installed. The new files
        are unpacked beside the live ones and swapped in, so a live version folder is never deleted
        while the engine runs from it: a running engine is stopped only for the swap, then restarted.
        progress(asset, done, total) reports the download; phase(text) reports ENGINE_VERIFY_TEXT and
        ENGINE_UNPACK_TEXT. A zip already in _dl that matches its checksum is not downloaded again."""
        if self.is_installed(version):
            return version
        say = phase or (lambda text: None)
        assets = [ENGINE_ASSET] + ([ENGINE_ROCM_ASSET] if has_amd_gpu() else [])
        dl = self.root / "_dl"
        try:
            dl.mkdir(parents=True, exist_ok=True)
            r = requests.get(f"{self.base_url}/{version}/sha256sum.txt", timeout=30)
            r.raise_for_status()
            sums = self._parse_sums(r.text)
            for asset in assets:
                if asset not in sums:
                    raise EngineError(f"No checksum listed for {asset}")
                dest = dl / asset
                if dest.exists():  # left by an install that was interrupted after its download
                    say(ENGINE_VERIFY_TEXT)
                    if self._sha256(dest) == sums[asset]:
                        if progress:
                            size = dest.stat().st_size
                            progress(asset, size, size)
                        continue
                    dest.unlink()  # e.g. another version's zip
                self._download(f"{self.base_url}/{version}/{asset}", dest, asset, progress)
                say(ENGINE_VERIFY_TEXT)
                if self._sha256(dest) != sums[asset]:
                    dest.unlink(missing_ok=True)
                    dest.with_name(dest.name + ".part").unlink(missing_ok=True)
                    raise EngineError(f"Checksum mismatch for {asset}")
        except requests.RequestException as e:  # before OSError: RequestException subclasses it
            raise EngineError(f"Engine download failed: {e}") from e
        except EngineError:
            shutil.rmtree(dl, ignore_errors=True)
            raise
        except OSError as e:
            raise EngineError(f"Engine download failed: {e}") from e
        say(ENGINE_UNPACK_TEXT)
        try:
            self._swap_in(version, self._unpack(version, [dl / a for a in assets]))
        except (OSError, zipfile.BadZipFile) as e:
            raise EngineError(f"Engine install failed: {e}") from e
        return version

    def _unpack(self, version: str, zips: list[Path]) -> Path:
        """Extract into a new temp folder beside the version folders (never into a live one)."""
        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"_new_{version}_", dir=self.root))
        try:
            base = staging.resolve()
            for zp in zips:
                with zipfile.ZipFile(zp) as z:
                    for member in z.namelist():
                        if not (staging / member).resolve().is_relative_to(base):
                            raise EngineError(f"Unsafe path in {zp.name}: {member}")
                    z.extractall(staging)
            if not (staging / "ollama.exe").exists():
                raise EngineError("ollama.exe missing from engine archive")
            os.replace(staging / "ollama.exe", staging / ENGINE_EXE)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return staging

    def _swap_in(self, version: str, staging: Path) -> None:
        """Make `staging` the folder for `version`, point current.json at it and prune the rest.
        Windows can't replace or delete the files of a running engine, so it is stopped for this
        (seconds) and restarted afterwards, on the new version, or on the old one if the swap failed."""
        vdir = self.root / version
        with self._lock:
            was_running = self.running()
            self._stop_locked()
            failed = False
            try:
                aside = None
                if vdir.exists():  # a damaged copy of this version: move it out of the way first
                    aside = Path(tempfile.mkdtemp(prefix=f"_old_{version}_", dir=self.root)) / version
                    os.replace(vdir, aside)
                try:
                    os.replace(staging, vdir)
                except OSError:
                    if aside is not None:
                        os.replace(aside, vdir)
                    raise
                tmp = self._current_path().with_suffix(".tmp")
                exe = str((vdir / ENGINE_EXE).relative_to(self.root))
                tmp.write_text(json.dumps({"version": version, "exe": exe}), encoding="utf-8")
                os.replace(tmp, self._current_path())
                for p in self.root.iterdir():
                    if p.is_dir() and p.name != version:
                        shutil.rmtree(p, ignore_errors=True)
            except BaseException:
                failed = True
                shutil.rmtree(staging, ignore_errors=True)
                raise
            finally:
                if was_running:
                    try:
                        self.start()
                    except EngineError:
                        if not failed:  # a failed swap is the error to report, not the restart
                            raise

    # ---- run ----
    def command(self) -> list[str]:
        cur = self._current()
        if not cur:
            raise EngineError("Engine is not installed")
        return [str(self.root / cur["exe"]), "serve"]

    def models_dir(self) -> Path:
        return Path(self.settings.engine_models_dir) if self.settings.engine_models_dir else self.home / "models"

    def env(self, port: int) -> dict[str, str]:
        e = dict(os.environ)
        e.update({
            "OLLAMA_HOST": f"127.0.0.1:{port}",
            "OLLAMA_MODELS": str(self.models_dir()),
            "OLLAMA_CONTEXT_LENGTH": str(self.settings.num_ctx),
            "OLLAMA_KEEP_ALIVE": "10m",
        })
        if self.settings.engine_models_dir:
            # Possibly the user's own Ollama folder: `serve` would prune blobs it thinks are unused
            # (e.g. one the user's Ollama is still pulling).
            e["OLLAMA_NOPRUNE"] = "1"
        if self.gpu_visible is not None:
            e["CUDA_VISIBLE_DEVICES"] = self.gpu_visible
            if self.gpu_visible == "-1":
                e["HIP_VISIBLE_DEVICES"] = "-1"
        if self.settings.kv_cache == "q8_0":
            e["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
            e["OLLAMA_FLASH_ATTENTION"] = "1"
        return e

    @staticmethod
    def _bindable(port: int) -> bool:
        with socket.socket() as s:
            if sys.platform != "win32":  # ignore TIME_WAIT leftovers; a live listener still conflicts
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    def pick_port(self) -> int:
        want = self.settings.engine_port
        if want != EXTERNAL_OLLAMA_PORT and self._bindable(want):
            return want
        for p in ENGINE_FALLBACK_PORTS:
            if p != EXTERNAL_OLLAMA_PORT and self._bindable(p):
                return p
        raise EngineError("No free port for the engine (tried 11436-11460)")

    def log_path(self) -> Path:
        return self.home / "logs" / "engine.log"

    def _log_tail(self, n: int = 20) -> str:
        try:
            lines = self.log_path().read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-n:])

    def _start_error(self, headline: str) -> EngineStartError:
        return EngineStartError(headline, self._log_tail(), self.log_path())

    def running(self) -> bool:
        p = self._proc  # read once: another thread may clear it
        return p is not None and p.poll() is None

    def start(self, timeout: float = 60) -> str:
        """Start the engine and wait until it answers. Thread-safe: concurrent callers share one process
        and get the same URL. A stop() from another thread cancels a start that is still waiting."""
        with self._lock:
            if self.running() and self.url:
                return self.url
            self._stop_locked()  # release handles left by a previous (possibly crashed) run
            port = self.pick_port()
            models = self.models_dir()
            models.mkdir(parents=True, exist_ok=True)
            (self.home / "logs").mkdir(parents=True, exist_ok=True)
            cmd = [a.replace("{port}", str(port)) for a in self.command()]
            self._log = open(self.log_path(), "ab")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            try:
                proc = subprocess.Popen(cmd, env=self.env(port), stdout=self._log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, creationflags=flags)
            except OSError as e:
                self._close_log()
                raise self._start_error(f"Could not start the engine: {e}") from e
            self._proc = proc
            self._job = _kill_on_close_job(self._log_line)
            _assign_to_job(self._job, proc, self._log_line)
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + timeout
            while True:
                if proc.poll() is not None:
                    code = proc.returncode
                    self._stop_locked()
                    raise self._start_error(f"Engine exited early (code {code}).")
                if self._abort.is_set():
                    self._stop_locked()
                    raise EngineError("Engine start was cancelled.")
                try:
                    if requests.get(base + "/api/version", timeout=2).ok:
                        self.url = base
                        return base
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    self._stop_locked()
                    raise self._start_error(f"Engine did not become ready in {timeout:g}s.")
                time.sleep(0.2)

    def _log_line(self, msg: str) -> None:
        if self._log:
            try:
                self._log.write(f"[smolagent] {msg}\n".encode())
                self._log.flush()
            except (OSError, ValueError):
                pass

    def _close_log(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    def stop(self) -> None:
        self._abort.set()  # a start() waiting for readiness gives up and releases the lock
        try:
            with self._lock:
                was = self._proc is not None and self._proc.poll() is None
                self._stop_locked()
            if was:
                TELEMETRY.app("engine", "Engine stopped")
        finally:
            self._abort.clear()

    def _stop_locked(self) -> None:
        p = self._proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self._proc = None
        self.url = None
        self._close_log()
        _close_job(self._job)
        self._job = None


# ===== MODELS =====
import logging  # noqa: E402
from html.parser import HTMLParser  # noqa: E402

_mlog = logging.getLogger("smolagent.models")

NO_TOOLS_WARNING = "This model can't call tools, so SmolAgent can't search with it."
SEARCH_FALLBACK = "Search isn't available right now. Type a model name below."
LIBRARY_SEARCH_URL = "https://ollama.com/search"
_BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_SIZE_RE = re.compile(r"^e?\d+(\.\d+)?[bm]$", re.I)


class ModelError(Exception):
    pass


@dataclass
class ModelInfo:
    name: str
    size_bytes: int
    tools: bool | None
    quant: str = ""  # e.g. Q4_K_M, as the backend reports it


@dataclass
class LibraryModel:
    name: str
    description: str
    capabilities: list[str]
    sizes: list[str]


@dataclass
class PullProgress:
    status: str
    completed: int
    total: int


class _SearchParser(HTMLParser):
    """Reads ollama.com/search cards: <li> holding <a href="/library/NAME">, a
    <p> description, and badge <span class="... rounded-md ...">: size tags look
    like "8b"; any other badge text is a capability (tools, vision, ...)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.models: list[LibraryModel] = []
        self._cur: LibraryModel | None = None
        self._in_p = False
        self._in_badge = False
        self._text = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a":
            m = re.fullmatch(r"/library/([^/?#]+)", a.get("href") or "")
            if m:
                self._cur = LibraryModel(m.group(1), "", [], [])
                self.models.append(self._cur)
        elif self._cur is not None:
            if tag == "p":
                self._in_p, self._text = True, ""
            elif tag == "span" and "rounded-md" in (a.get("class") or ""):
                self._in_badge, self._text = True, ""

    def handle_data(self, data):
        if self._in_p or self._in_badge:
            self._text += data

    def handle_endtag(self, tag):
        c = self._cur
        if c is None:
            return
        if tag == "p" and self._in_p:
            self._in_p = False
            if not c.description:
                c.description = " ".join(self._text.split())
        elif tag == "span" and self._in_badge:
            self._in_badge = False
            t = self._text.strip().lower()
            if t:
                lst = c.sizes if _SIZE_RE.match(t) else c.capabilities
                if t not in lst:
                    lst.append(t)
        elif tag == "a":
            self._cur = None


def parse_library_search(html: str) -> list[LibraryModel]:
    """Parse an ollama.com search page; [] when the markup is not recognised."""
    try:
        p = _SearchParser()
        p.feed(html)
        p.close()
    except Exception:
        _mlog.debug("library search parse failed", exc_info=True)
        return []
    seen: set[str] = set()
    out = []
    for m in p.models:
        if m.name not in seen:
            seen.add(m.name)
            out.append(m)
    return out


# ---- the user's own model folder (GGUF files) ----
_GGUF_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # value type -> bytes
_GGUF_FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
                    18: "Q6_K", 32: "BF16"}
_QUANT_RE = re.compile(r"(?i)(?<![a-z0-9])((?:ud-)?i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32)(?![a-z0-9])")
_SHARD_RE = re.compile(r"(?i)-(\d{5})-of-(\d{5})$")
_HELPER_RE = re.compile(r"(?i)(^|[-_. ])(mtp|dflash\d*|draft|mmproj|embedding|encoder|reranker)([-_. ]|$)")
_HELPER_ARCH = re.compile(r"(?i)clip|dflash|bert|t5|encoder|embedding")


@dataclass
class LocalModel:
    """One chat model found in the user's model folder."""
    name: str  # the name the engine will know it by, made from the file name
    files: list[Path]  # every part, in order, then the vision projector
    size_bytes: int  # all parts, without the projector
    quant: str
    vision: bool
    error: str = ""  # why it can't be used (a part is missing)


def gguf_header(path: Path) -> dict:
    """The general.* and split.* values of a GGUF file, plus "chat": it has a tokenizer. {} when it isn't GGUF.
    Stops at the tokenizer, so a 60 GB file is read in a millisecond."""
    out: dict = {}

    def num(f, fmt: str) -> int:
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def text(f) -> str:
        n = num(f, "<Q")
        if n > 1 << 24:
            raise ValueError("string too long")
        return f.read(n).decode("utf-8", "replace")

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF" or num(f, "<I") < 2:
                return {}
            num(f, "<Q")
            for _ in range(min(num(f, "<Q"), 10_000)):
                key, kind = text(f), num(f, "<I")
                if key.startswith("tokenizer."):
                    out["chat"] = True
                    break
                if kind == 8:
                    val: object = text(f)
                elif kind == 9:
                    val, item, n = None, num(f, "<I"), num(f, "<Q")
                    if item == 8:
                        for _ in range(n):
                            text(f)
                    else:
                        f.seek(_GGUF_SCALAR[item] * n, 1)
                else:
                    val = int.from_bytes(f.read(_GGUF_SCALAR[kind]), "little")
                if key.startswith(("general.", "split.")):
                    out[key] = val
    except (OSError, ValueError, KeyError, struct.error):
        return {}
    return out


def _model_slug(text: str) -> str:
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9._-]+", "-", text.lower())).strip("-._")


def scan_model_folder(folder: str | Path) -> list[LocalModel]:
    """Chat models (GGUF) in `folder` and its subfolders. Parts of a split model are one entry; helper files
    (vision projectors, draft models, encoders, image models) aren't listed. The same model in two places is
    listed once. The files are only read, never changed."""
    paths = sorted((Path(d) / n for d, _, names in os.walk(folder) for n in names if n.lower().endswith(".gguf")),
                   key=lambda p: (len(p.parts), str(p).lower()))
    projectors: dict[Path, list[Path]] = {}
    for p in paths:
        if "mmproj" in p.name.lower():
            projectors.setdefault(p.parent, []).append(p)
    found: list[LocalModel] = []
    for p in paths:
        shard = _SHARD_RE.search(p.stem)
        stem = p.stem[:shard.start()] if shard else p.stem
        if (shard and int(shard[1]) != 1) or _HELPER_RE.search(stem):
            continue
        head = gguf_header(p)
        if (not head.get("chat") or head.get("general.type", "model") != "model"
                or _HELPER_ARCH.search(str(head.get("general.architecture") or ""))):
            continue
        parts, error = [p], ""
        if shard:
            parts = [p.with_name(f"{stem}-{i:05d}-of-{shard[2]}{p.suffix}") for i in range(1, int(shard[2]) + 1)]
            gone = [i for i, x in enumerate(parts, 1) if not x.is_file()]
            if gone:
                error = f"Part {gone[0]} of {len(parts)} is missing from the folder."
                parts = [x for x in parts if x.is_file()]
        try:
            size = sum(x.stat().st_size for x in parts)
        except OSError:
            continue
        q = _QUANT_RE.search(stem)
        quant = q[1].upper() if q else _GGUF_FILE_TYPES.get(head.get("general.file_type"), "")
        base = _model_slug(stem[:q.start()] + "-" + stem[q.end():] if q else stem) or "model"
        eye = None
        for m in projectors.get(p.parent, []):  # the projector named after this model, or one with no model name
            own = _model_slug(_QUANT_RE.sub("", re.sub(r"(?i)mmproj", "", m.stem)))
            if own in base and (eye is None or len(own) > eye[0]):
                eye = (len(own), m)
        found.append(LocalModel(f"{base}:{quant.lower() or 'latest'}", parts + ([eye[1]] if eye else []), size, quant,
                                eye is not None, error))
    out: dict[str, LocalModel] = {}
    for m in found:
        name, n = m.name, 2
        while name in out and out[name].size_bytes != m.size_bytes:  # same file name, another model
            name, n = f"{m.name}-{n}", n + 1
        if name not in out or (out[name].error and not m.error) or (m.vision and not out[name].vision and not m.error):
            m.name = name
            out[name] = m
    return sorted(out.values(), key=lambda m: m.name)


class Models:
    """Model manager for any Ollama-compatible base URL."""

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def capabilities(self, name: str) -> list[str]:
        r = requests.post(f"{self.base}/api/show", json={"model": name}, timeout=10)
        r.raise_for_status()
        return list(r.json().get("capabilities") or [])

    def installed(self) -> list[ModelInfo]:
        r = requests.get(f"{self.base}/api/tags", timeout=10)
        r.raise_for_status()
        out = []
        for m in r.json().get("models", []):
            name = m.get("name") or m.get("model") or ""
            try:
                tools: bool | None = "tools" in self.capabilities(name)
            except Exception:
                _mlog.debug("show failed for %s", name, exc_info=True)
                tools = None
            out.append(ModelInfo(name, int(m.get("size") or 0), tools,
                                 str((m.get("details") or {}).get("quantization_level") or "")))
        return out

    def pull(self, name: str, cancel: threading.Event | None = None) -> Iterator[PullProgress]:
        TELEMETRY.app("model", f"Downloading {name}")
        t0 = time.perf_counter()
        ok = False
        try:
            yield from self._pull(name, cancel)
            ok = True
        except Exception as e:
            TELEMETRY.error("model", f"Download of {name} failed: {_one_line(e)}", e)
            raise
        finally:
            if ok:
                TELEMETRY.app("model", f"Downloaded {name} in {time.perf_counter() - t0:.0f} s")

    def _pull(self, name: str, cancel: threading.Event | None = None) -> Iterator[PullProgress]:
        r = requests.post(f"{self.base}/api/pull", json={"model": name}, stream=True,
                          timeout=(10, None))
        try:
            r.raise_for_status()
            done = total = 0
            if cancel is not None and cancel.is_set():
                yield PullProgress("cancelled", done, total)
                return
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("error"):
                    raise ModelError(str(d["error"]))
                done, total = int(d.get("completed") or 0), int(d.get("total") or 0)
                yield PullProgress(str(d.get("status", "")), done, total)
                if cancel is not None and cancel.is_set():
                    yield PullProgress("cancelled", done, total)
                    return
        finally:
            r.close()

    def add_local(self, m: LocalModel, store: Path | None) -> Iterator[PullProgress]:
        """Make a model from the user's folder known to the backend. `store` is the backend's models folder, when
        known: on the same drive the files are linked into it, so nothing is copied; otherwise they are copied.
        The user's own files are never changed, and deleting the model in the app leaves them where they are."""
        if m.error:
            raise ModelError(m.error)
        total, done, digests = sum(f.stat().st_size for f in m.files), 0, []
        TELEMETRY.app("model", f"Adding {m.name} from the model folder")
        for f in m.files:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                while chunk := fh.read(8 << 20):
                    h.update(chunk)
                    done += len(chunk)
                    yield PullProgress("checking the file", done, total)
            digests.append(h.hexdigest())
        made: list[Path] = []  # added to the store by this call: taken out again if the backend refuses the model
        try:
            for f, digest in zip(m.files, digests):
                url = f"{self.base}/api/blobs/sha256:{digest}"
                if requests.head(url, timeout=30).status_code == 200:
                    continue
                blob = store / "blobs" / f"sha256-{digest}" if store else None
                if blob and not blob.exists():
                    made.append(blob)
                    try:
                        blob.parent.mkdir(parents=True, exist_ok=True)
                        os.link(f, blob)
                        if requests.head(url, timeout=30).status_code == 200:
                            continue
                        blob.unlink()  # not the folder this backend uses
                        made.remove(blob)
                    except OSError:  # another drive, or one without links
                        pass
                size = f.stat().st_size
                if blob and shutil.disk_usage(blob.parent).free < size + (2 << 30):
                    raise ModelError(f"Not enough space: {f.name} has to be copied to {store} ({size / 1e9:.0f} GB). "
                                     "Put the engine's models folder on the same drive as your model folder "
                                     "(Settings → Engine) and nothing is copied.")
                yield PullProgress("copying to the engine", total, total)
                with open(f, "rb") as fh:
                    requests.post(url, data=fh, timeout=(10, None)).raise_for_status()
            r = requests.post(f"{self.base}/api/create", stream=True, timeout=(10, None),
                              json={"model": m.name, "files": {f.name: f"sha256:{d}" for f, d in zip(m.files, digests)}})
            with contextlib.closing(r):
                last = {}
                for line in r.iter_lines():
                    if line:
                        last = json.loads(line)
                        if last.get("error"):
                            raise ModelError(str(last["error"]))
                        yield PullProgress(str(last.get("status", "")), total, total)
                r.raise_for_status()
            if last.get("status") != "success":
                raise ModelError("The engine didn't finish adding the model.")
        except Exception as e:
            for blob in made:
                with contextlib.suppress(OSError):
                    blob.unlink()
            TELEMETRY.error("model", f"Adding {m.name} failed: {_one_line(e)}", e)
            raise
        TELEMETRY.app("model", f"Added {m.name} from the model folder")

    def delete(self, name: str) -> None:
        r = requests.delete(f"{self.base}/api/delete", json={"model": name}, timeout=10)
        r.raise_for_status()
        TELEMETRY.app("model", f"Deleted {name}")

    def search_library(self, query: str, timeout: float = 10) -> list[LibraryModel]:
        try:
            r = requests.get(LIBRARY_SEARCH_URL, params={"q": query, "c": "tools"},
                             headers={"User-Agent": _BROWSER_UA}, timeout=timeout)
            r.raise_for_status()
            return parse_library_search(r.text)
        except Exception:
            _mlog.debug("library search failed", exc_info=True)
            return []

    def load(self, name: str, num_ctx: int) -> float:
        """Load `name` and pin it (keep_alive -1). Returns the load time in seconds."""
        t0 = time.perf_counter()
        TELEMETRY.app("model", f"Loading {name} (context {num_ctx:,})", lvl="detail", base=self.base)
        try:
            r = requests.post(f"{self.base}/api/generate",
                              json={"model": name, "keep_alive": -1, "options": {"num_ctx": num_ctx}},
                              timeout=(10, 600))
            d = self._generate_json(r)
        except Exception as e:
            TELEMETRY.error("model", f"Loading {name} failed: {_one_line(e)}", e, base=self.base)
            raise
        ns = d.get("load_duration")
        secs = float(ns) / 1e9 if isinstance(ns, (int, float)) and ns > 0 else time.perf_counter() - t0
        TELEMETRY.app("model", f"Loaded {name} in {secs:.1f} s", model=name, seconds=round(secs, 2),
                      num_ctx=num_ctx, base=self.base)  # (Ollama may omit load_duration for an empty-prompt load)
        return secs

    def unload(self, name: str) -> None:
        r = requests.post(f"{self.base}/api/generate", json={"model": name, "keep_alive": 0},
                          timeout=(10, 600))
        self._generate_json(r)
        TELEMETRY.app("model", f"Unloaded {name}", model=name, base=self.base)

    @staticmethod
    def _generate_json(r) -> dict:
        try:
            d = r.json()
        except ValueError:
            d = {}
        if isinstance(d, dict) and d.get("error"):
            raise ModelError(str(d["error"]))
        r.raise_for_status()
        return d if isinstance(d, dict) else {}

    def loaded(self) -> list[Loaded]:
        r = requests.get(f"{self.base}/api/ps", timeout=10)
        r.raise_for_status()
        return [Loaded(m.get("name") or m.get("model") or "", int(m.get("size") or 0),
                       int(m.get("size_vram") or 0)) for m in r.json().get("models", [])]


NOTICE_NO_FIT = ("Thorough and Quick don't both fit in VRAM and swapping is off. "
                 "Pick preset A or C in Settings, or turn swapping on.")
SLOW_LOAD_S = 20
SLOW_NOTICE_PREFIX = "Loading took "


def slow_load_notice(seconds: float) -> str:
    """The one wording of the slow-load hint (preload, ask-time swap and Settings all use it)."""
    return (f"{SLOW_NOTICE_PREFIX}{seconds:.0f} s. If your models are on a slow drive, turn Model swapping "
            "off in Settings.")


@dataclass(frozen=True)
class Loaded:
    name: str
    size: int
    size_vram: int


@dataclass
class SlotReport:
    load_s: dict[str, float]
    both_fit: bool
    resident: list[str]
    notices: list[str]


@dataclass
class Ensure:
    model: str
    load_s: float | None
    fallback: bool


class RoleSlots:
    """Keeps the Thorough and Quick models loaded, or swaps them when they don't fit together."""

    def __init__(self, models: Models, num_ctx: int, gpu: bool):
        self.models, self.num_ctx, self.gpu = models, num_ctx, gpu

    def _fits(self, loaded: dict[str, Loaded], names: list[str]) -> bool:
        return all(n in loaded and (not self.gpu or loaded[n].size_vram >= loaded[n].size)
                   for n in names)

    def preload(self, thorough: str | None, quick: str | None, swapping: bool,
                on_load: Callable[[str], None] | None = None) -> SlotReport:
        """Load both role models; on_load(name) is called right before each load (for the banner)."""
        def load(n: str) -> float:
            if on_load is not None:
                on_load(n)
            return self.models.load(n, self.num_ctx)

        names: list[str] = []
        for n in (thorough, quick):
            if n is not None and n not in names:
                names.append(n)
        load_s = {n: load(n) for n in names}
        notices: list[str] = []
        both_fit, resident = True, list(names)
        # One distinct local model: nothing to fit against (ruling R11).
        present = {m.name: m for m in self.models.loaded()} if len(names) > 1 else {}
        if present:
            TELEMETRY.app("placement", "Loaded models and their VRAM", lvl="detail",
                          models={n: {"size_gb": round(m.size / 1e9, 1), "vram_gb": round(m.size_vram / 1e9, 1)}
                                  for n, m in present.items()})
        if len(names) > 1 and not self._fits(present, names):
            TELEMETRY.app("placement", f"{' and '.join(names)} don't both fit in VRAM: keeping {thorough} only"
                          + ("" if swapping else " (swapping is off)"))
            both_fit = False
            for n in names:
                self.models.unload(n)
            load_s[thorough] = load(thorough)
            resident = [thorough]
            if not swapping:
                notices.append(NOTICE_NO_FIT)
        if swapping and any(s > SLOW_LOAD_S for s in load_s.values()):
            notices.append(slow_load_notice(max(load_s.values())))
        return SlotReport(load_s, both_fit, resident, notices)

    def ensure(self, want: str, other: str | None, swapping: bool, both_fit: bool) -> Ensure:
        present = {m.name: m for m in self.models.loaded()}
        if want in present:  # gpu=False: presence is enough
            TELEMETRY.app("placement", f"{want} is already loaded", lvl="detail")
            return Ensure(want, None, False)
        if not swapping:
            if other is not None and other in present:
                TELEMETRY.app("placement", f"{want} isn't loaded and swapping is off: {other} answers instead")
                return Ensure(other, None, True)  # never load mid-chat
            TELEMETRY.app("placement", f"{want} isn't loaded: the engine loads it with the request", lvl="detail")
            return Ensure(want, None, False)  # Ollama loads it on the chat request
        if not both_fit and other is not None and other != want and other in present:
            TELEMETRY.app("placement", f"Swapping: unloading {other} to load {want}")
            self.models.unload(other)
        return Ensure(want, self.models.load(want, self.num_ctx), False)


# ===== CORE =====
from dataclasses import field, replace  # noqa: E402

import contextvars  # noqa: E402


def log_loop_event(ev: "LoopEvent") -> None:
    """Tool calls and their results from an agent run, into the Models log."""
    if ev.kind == "tool_start" and TELEMETRY.on("models"):
        TELEMETRY.model("tool", f"Tool call: {ev.text}", tool=ev.text, arguments=ev.data.get("arguments"))
    elif ev.kind == "tool_end" and TELEMETRY.on("models"):
        TELEMETRY.emit("models", "info" if ev.data.get("ok") else "warning", "tool",
                       f"Tool result: {ev.text} ({ev.data.get('seconds', 0):.2f} s)",
                       {"tool": ev.text, "seconds": ev.data.get("seconds"), "ok": ev.data.get("ok"),
                        "result": _cut(ev.data.get("preview") or "", LOG_PREVIEW)})
    elif ev.kind == "notice" and TELEMETRY.on("models"):
        TELEMETRY.model("loop", ev.text)


MAX_THUMBNAILS = 6
PAGE_ZOOM = 1.5
EMPTY_LIBRARY_TEXT = "No manuals indexed yet. Add your PDF folder in the Library tab."
NO_ENGINE_TEXT = "Engine isn't installed. Click Install engine in Settings."
ENGINE_STOPPED_TEXT = "Engine isn't running. Click Start engine in Settings."
ENGINE_STARTING_TEXT = "Starting the engine…"
ENGINE_BUSY_TEXT = "Engine is already {job}."  # job: installing | updating | starting
STATUS_TIMEOUT = 2  # seconds; every network call in status() is bounded by this


@dataclass
class Event:
    kind: str  # "step" | "answer" | "error" | Stage 3: "who" | "delta" | "thinking" | "tool" | "meter"
    text: str
    pages: list[tuple[str, int, Path]] = field(default_factory=list)
    header: str = ""  # "answer" events: who answered, e.g. "Thorough · qwen3:8b · thinking on"
    data: dict | None = None  # "answer" events with structured=True: the parse_answer() dict; Stage 3 live events:
    # delta / thinking (text), tool ({phase, id, name, label, seconds, ok, summary}), meter (budget use), step (data
    # {"tool": True} on lines the tool timeline already shows)
    live: dict | None = None  # "answer" events: footer stats, thinking, stopped, budget_hit (Stage 3)


@dataclass
class Status:
    ok: bool
    text: str


def _store_page(library, file: str, page: int) -> dict | None:
    """The page's store record, or None for a stand-in library or a page imported without extras."""
    fn = getattr(library, "page_record", None)
    if fn is None:
        return None
    try:
        return fn(file, page)
    except (KeyError, OSError, sqlite3.Error):
        return None


class _PageSource:
    """One manual page for the markup and point-and-ask services: from the store (no PDF opened), or from the
    PDF for a stand-in library or a page imported before the store kept extras."""

    def __init__(self, library, file: str, page: int) -> None:
        self.rec = _store_page(library, file, page)
        self._doc = None
        if self.rec is None:
            import pymupdf as fitz

            self._doc = fitz.open(library.pdf_path(file))
            self.pdf_page = self._doc[page - 1]
            self.tag = _file_tag(library.pdf_path(file))
        else:
            self.tag = self.rec["render_sha"][:12]

    def __enter__(self) -> "_PageSource":
        return self

    def __exit__(self, *exc) -> None:
        if self._doc is not None:
            self._doc.close()

    def figures(self) -> list[Figure]:
        return list(self.rec["figures"]) if self.rec else figure_boxes(self.pdf_page)

    def legend(self, figs: list[Figure]) -> list[LegendItem]:
        if self.rec:
            return [LegendItem(i["n"], i["name"], list(i.get("notes") or []), i.get("torque_nm"))
                    for i in self.rec["meta"].get("legend", [])]
        return parse_legend(self.pdf_page, figs)

    def lines(self) -> list[list]:
        return self.rec["lines"] if self.rec else _page_lines(self.pdf_page)

    def crop(self, i: int, fig: Figure) -> tuple[np.ndarray, bytes, float]:
        """Greyscale array and PNG of figure `i` at LOCATE_DPI, plus pixels per PDF point."""
        if self.rec and i < len(self.rec["crops"]) and self.rec["crops"][i] is not None:
            from PIL import Image

            png = self.rec["crops"][i].read_bytes()
            gray = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
            return gray, png, LOCATE_DPI / 72
        return _figure_crop(self.pdf_page, fig)


def render_page(library: "Library", file: str, page: int) -> Path:
    """PNG of one manual page (zoom 1.5), cached under data_dir()/page_cache. Made from the store's render
    when there is one (no PDF opened)."""
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rec = _store_page(library, file, page)
    if rec is not None:
        out = cache / f"{rec['render_sha'][:16]}_z{PAGE_ZOOM}.png"
        if not out.exists():
            from PIL import Image

            im = Image.open(rec["render"])
            scale = PAGE_ZOOM * 72 / PAGE_RENDER_DPI
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            im.save(tmp, "PNG")
            os.replace(tmp, out)
        return out
    out = cache / f"{hashlib.sha256(file.encode('utf-8')).hexdigest()[:12]}_{page}.png"
    if out.exists():
        return out
    import pymupdf as fitz

    with fitz.open(library.pdf_path(file)) as doc:
        png = doc[page - 1].get_pixmap(matrix=fitz.Matrix(PAGE_ZOOM, PAGE_ZOOM)).tobytes("png")
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(png)
    os.replace(tmp, out)
    return out

# ---- page service (HTML UI): sharp renders, figure boxes, legends ----
UNIT_DPI = 110  # page coordinates sent to the UI are in 110-dpi pixels (A4 = 910 x 1287), whatever the render dpi
FIG_MIN_PT = 60  # images smaller than this (logos, note icons) are not figures
_ITEM_RE = re.compile(r"^(\d{1,2})\s*[-–]\s*(\S.*)$")
_CODE_RE = re.compile(r"\b([A-Z]\d{2}\s?-\s?\d{4,5})\b")
_NM_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*Nm\b")
_CHECKBOX = {"❑", "q", "", "□"}


def _file_tag(path: Path) -> str:
    st = path.stat()
    return hashlib.sha256(f"{path.name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]


def render_page_jpeg(library: "Library", file: str, page: int, dpi: int = 200) -> Path:
    """Greyscale JPEG of one manual page at `dpi`, lightly sharpened (line drawings stay crisp when the
    viewer zooms in). From the store's render when there is one; otherwise rendered from the PDF and cached
    under data_dir()/page_cache (the key includes the PDF's size and mtime)."""
    from PIL import Image
    import pymupdf as fitz

    dpi = max(72, min(int(dpi), 300))
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rec = _store_page(library, file, page)
    if rec is not None:  # the render made at import; other sizes are made from it, never from the PDF
        if dpi == PAGE_RENDER_DPI:
            return rec["render"]
        out = cache / f"{rec['render_sha'][:16]}_{dpi}.jpg"
        if not out.exists():
            im = Image.open(rec["render"])
            scale = dpi / PAGE_RENDER_DPI
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            im.save(tmp, "JPEG", quality=85, optimize=True)
            os.replace(tmp, out)
        return out
    pdf = library.pdf_path(file)
    out = cache / f"{_file_tag(pdf)}_{page}_{dpi}.jpg"
    if out.exists():
        return out
    with fitz.open(pdf) as doc:
        data, _w, _h = _render_jpeg_bytes(doc[page - 1], dpi)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return out


def _render_jpeg_bytes(pdf_page, dpi: int = 200) -> tuple[bytes, int, int]:
    """Greyscale JPEG of a PDF page at `dpi`, lightly sharpened: the viewer's page image."""
    from PIL import Image, ImageFilter

    pix = pdf_page.get_pixmap(dpi=dpi)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85, optimize=True)
    return buf.getvalue(), im.width, im.height


@dataclass
class Figure:
    x: float
    y: float
    w: float
    h: float
    code: str = ""


@dataclass
class LegendItem:
    n: int
    name: str
    notes: list[str] = field(default_factory=list)
    torque_nm: float | None = None
    y: float | None = None  # centre of the item's line in PDF points: ties it to its figure (figure_for_y)


def figure_boxes(pdf_page, ocr: Callable[[bytes], list[str]] | None = None) -> list[Figure]:
    """Figures on a page in PDF points: raster images at least FIG_MIN_PT on both sides, overlapping
    boxes merged, sorted top to bottom. With `ocr`, the figure code printed in the figure's
    bottom-right corner (e.g. N46-10100) is read from the image."""
    import pymupdf as fitz

    boxes: list[list[float]] = []
    for im in pdf_page.get_image_info():
        x0, y0, x1, y1 = im["bbox"]
        if x1 - x0 < FIG_MIN_PT or y1 - y0 < FIG_MIN_PT:
            continue
        for b in boxes:
            if not (x1 < b[0] or x0 > b[2] or y1 < b[1] or y0 > b[3]):
                b[:] = [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]
                break
        else:
            boxes.append([x0, y0, x1, y1])
    boxes.sort(key=lambda b: (round(b[1]), b[0]))
    out = []
    for x0, y0, x1, y1 in boxes:
        code = ""
        if ocr is not None:
            corner = fitz.Rect(x0 + (x1 - x0) * 0.55, y0 + (y1 - y0) * 0.78, x1, y1)
            try:
                png = pdf_page.get_pixmap(dpi=300, clip=corner).tobytes("png")
                m = _CODE_RE.search(" ".join(ocr(png)).replace(" ", ""))
                code = m.group(1).replace(" ", "") if m else ""
            except Exception:  # OCR is a nicety: a figure without a code is still a figure
                code = ""
        out.append(Figure(x0, y0, x1 - x0, y1 - y0, code))
    return out


def figure_for_y(figures: list[Figure], y: float | None) -> int | None:
    """Index of the figure a line at height `y` belongs to: the figure whose vertical span holds it, else the
    nearest figure ending above it (a legend or step printed under its figure), else the nearest one."""
    if not figures or y is None:
        return None
    for i, f in enumerate(figures):
        if f.y <= y <= f.y + f.h:
            return i
    above = [(y - (f.y + f.h), i) for i, f in enumerate(figures) if f.y + f.h <= y]
    if above:
        return min(above)[1]
    return min((abs(f.y - y), i) for i, f in enumerate(figures))[1]


def step_lines_y(steps: list[str], lines: list[list]) -> list[float | None]:
    """The height (centre, PDF points) of the line where each step starts, matched on its first 24 characters;
    None for a step not found on the page."""
    starts = [(_STEP_MARK.sub("", str(ln[4]), count=1).strip(), (float(ln[1]) + float(ln[3])) / 2) for ln in lines]
    out: list[float | None] = []
    for st in steps:
        key = (st or "").strip()[:24]
        hit = next((y for text, y in starts if key and text and (text.startswith(key) or key.startswith(text[:24])
                                                                and len(text) >= 8)), None)
        out.append(hit)
    return out


def parse_legend(pdf_page, figures: list[Figure] | None = None) -> list[LegendItem]:
    """Numbered parts lists such as '1 - Cover Plate' with their checkbox notes ('❑ 12 Nm').
    Only lines left of the first figure (the legend column) start items; notes may run full width."""
    lines = []
    for b in pdf_page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            text = "".join(s["text"] for s in ln["spans"]).strip()
            if text:
                lines.append(((ln["bbox"][1] + ln["bbox"][3]) / 2, ln["bbox"][0], text))
    lines.sort()
    rows: list[list] = []  # lines whose centres are within 4 pt form one row, read left to right
    for ln in lines:
        if rows and ln[0] - rows[-1][0][0] < 4:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    lines = [ln for row in rows for ln in sorted(row, key=lambda t: t[1])]
    fig_left = min((f.x for f in figures or []), default=pdf_page.rect.width)
    below = lambda y: any(f.y + f.h <= y for f in figures or [])  # noqa: E731  (a legend printed under a figure)
    items: list[LegendItem] = []
    note_open = False
    for y, x, text in lines:
        m = _ITEM_RE.match(text)
        if m and (x < fig_left or below(y)) and len(m.group(2)) <= 80:
            n = int(m.group(1))
            if items and n <= items[-1].n:  # numbering restarted: another figure's list, a second list or body text
                if n == 1 and figures and figure_for_y(figures, y) != figure_for_y(figures, items[-1].y):
                    pass  # the next figure's legend: keep both lists
                elif n == 1:
                    items = []
                else:
                    continue
            items.append(LegendItem(n, m.group(2).strip(), y=round(y, 2)))
            note_open = False
            continue
        if not items:
            continue
        if text in _CHECKBOX:
            items[-1].notes.append("")
            note_open = True
            continue
        if text[:1] in _CHECKBOX and text[1:2] == " ":
            items[-1].notes.append(text[2:].strip())
            note_open = True
            continue
        if note_open and items[-1].notes:
            prev = items[-1].notes[-1]
            if prev.endswith(("\u2010", "\u00ad")) or (prev.endswith("-") and prev[-2:-1].isalpha()):
                items[-1].notes[-1] = prev[:-1] + text  # word broken across lines ("with‐ out")
            else:
                items[-1].notes[-1] = (prev + " " + text).strip()
    for it in items:
        it.notes = [n for n in it.notes if n]
        for n in it.notes:
            t = _NM_RE.search(n)
            if t:
                it.torque_nm = float(t.group(1).replace(",", "."))
                break
    return items


def page_meta(library: "Library", file: str, page: int, ocr: Callable[[bytes], list[str]] | None = ocr_png) -> dict:
    """{w, h, title, figures, legend} for one page, coordinates in UNIT_DPI pixels. Cached as JSON next to
    the renders (computing it OCRs each figure's corner once). The store keeps it from import."""
    import pymupdf as fitz

    rec = _store_page(library, file, page)
    if rec is not None:
        return rec["meta"]
    pdf = library.pdf_path(file)
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{_file_tag(pdf)}_{page}.meta2.json"
    if out.exists():
        try:
            return json.loads(out.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    with fitz.open(pdf) as doc:
        p = doc[page - 1]
        figs = figure_boxes(p, ocr)
        meta = _meta_dict(p, figs, parse_legend(p, figs))
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(meta), "utf-8")
    os.replace(tmp, out)
    return meta



def _page_title(p) -> str:
    """The page's heading: the first line set in 12 pt or larger below the running header."""
    for b in p.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans and max(s["size"] for s in spans) >= 12 and 70 < ln["bbox"][1] < p.rect.height * 0.92:
                return "".join(s["text"] for s in spans).strip()
    return ""


def _page_lines(p) -> list[list]:
    """Text lines as [x0, y0, x1, y1, text] in PDF points, in reading order of the text layer."""
    return [[*[round(v, 2) for v in ln["bbox"]], "".join(sp["text"] for sp in ln["spans"])]
            for b in p.get_text("dict")["blocks"] for ln in b.get("lines", [])
            if "".join(sp["text"] for sp in ln["spans"]).strip()]


def _meta_dict(p, figs: list[Figure], legend: list[LegendItem], lines: list[list] | None = None) -> dict:
    """{w, h, title, figures, legend, lines} for one page in UNIT_DPI pixels (the page service's answer)."""
    k = UNIT_DPI / 72
    lines = _page_lines(p) if lines is None else lines
    return {
        "w": round(p.rect.width * k), "h": round(p.rect.height * k), "title": _page_title(p),
        "figures": [{"x": round(f.x * k), "y": round(f.y * k), "w": round(f.w * k), "h": round(f.h * k),
                     "code": f.code} for f in figs],
        "legend": [asdict(i) for i in legend],
        # text lines [x, y, w, h]: the viewer frames a figure together with the instructions beside it
        "lines": [[round(x0 * k), round(y0 * k), round((x1 - x0) * k), round((y1 - y0) * k)]
                  for x0, y0, x1, y1, _t in lines],
    }


_ACTION_WORDS = frozenset({"remove", "removing", "install", "installing", "the", "and", "from", "with", "move",
                           "pull", "take", "off", "out", "check", "tighten", "loosen", "replace", "fit", "disconnect",
                           "connect", "unclip", "lift", "lower", "position", "service", "new", "old", "into", "onto",
                           "for", "car", "vehicle", "see", "page", "then", "all"})


def _name_score(part: str, name: str) -> float:
    """How well a legend name matches the part a step is about (0..1): the share of the legend name's words the
    step names, with verbs and filler ignored. Common hardware words (bolt, nut, lock, ...) only count on their own
    when the step names nothing else: "Remove the lock carrier" doesn't match a legend item "Lock"."""
    stem = lambda t: t[:-1] if t.endswith("s") and not t.endswith("ss") else t  # noqa: E731
    a = {stem(t) for t in _tokens(part) if len(t) > 2} - _ACTION_WORDS
    b = {stem(t) for t in _tokens(name) if len(t) > 2}
    shared = a & b
    if not a or not b or not shared:
        return 0.0
    if shared <= COMMON_PART_WORDS and a - COMMON_PART_WORDS:
        return 0.3  # only a common word in common, while the step names something else
    weight = lambda ws: sum(0.25 if w in COMMON_PART_WORDS else 1.0 for w in ws)  # noqa: E731
    return weight(shared) / weight(b)


PICK_MIN_SCORE = 0.5


def area_parts(library: "Library", text: str) -> list[dict]:
    """Catalogued parts a text names, longest name first, each with its area: [{"part", "system", "zone",
    "side"}]. A name inside a longer one that matched ("lock" in "lock carrier") doesn't count."""
    norm = " " + " ".join(normalise_part(w) or w for w in re.findall(r"[\w-]+", (text or "").lower())) + " "
    with library._lock:
        rows = library._db.execute("SELECT name, system, zone, side FROM parts WHERE zone IS NOT NULL").fetchall()
    out = []
    for name, system, zone, side in sorted(rows, key=lambda r: -len(r[0])):
        if name in COMMON_PART_WORDS:  # "bolt", "lock" on their own are everywhere: they name no area
            continue
        if f" {name} " in norm:
            out.append({"part": name, "system": system, "zone": zone, "side": side})
            norm = norm.replace(f" {name} ", " | ")
    return out


def area_for(library: "Library", text: str) -> dict | None:
    """The car area a text is about, from the longest catalogued part name it contains:
    {"system", "zone", "side", "part"}; None when it names no known part (or the part has no area)."""
    got = area_parts(library, text)
    return got[0] if got else None


def pick_figure(library: "Library", file: str, page: int | None, part: str, step_text: str = "") -> dict | None:
    """The manual figure for a step, from the catalogue (catalogue v2). Tiers, first hit wins: the figure the
    step's own line belongs to (step) → the step's own page (page) → the step's procedure (procedure) → pages the
    procedure points to, e.g. "see page 24" (cross_ref) → the same section (section) → for a manual without
    bookmarks, pages within 8 of the step's (nearby) → the same system and zone anywhere in the library (area). Outside cross-references, a figure from another zone than the step's is never returned; no match
    means no figure. Returns {file, page, figure, item, legend, why} or None."""
    text = " ".join(t for t in (part, step_text) if t)
    with library._lock:
        db = library._db
        src = db.execute("SELECT id FROM sources WHERE key=? AND kind='manual'", (file,)).fetchone()
        sid = src[0] if src else None
        here = db.execute("SELECT zone, system FROM pages WHERE source_id=? AND page=?",
                          (sid, page)).fetchone() if sid and page else None
        zone = here[0] if here and here[0] else None
        system = here[1] if here else None
        if zone is None:
            a = area_for(library, text)
            zone, system = (a["zone"], a["system"]) if a else (None, system)
        proc = db.execute("SELECT id, section_id FROM procedures WHERE source_id=? AND page_from<=? AND page_to>=? "
                          "ORDER BY page_from DESC, id LIMIT 1", (sid, page, page)).fetchone() if sid and page else None
        tiers: list[tuple[str, list]] = []
        fig_cols = "f.id, f.source_id, s.key, f.page, f.idx, f.zone"
        if sid and page:
            tiers.append(("page", db.execute(
                f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.source_id=? AND f.page=? "
                "ORDER BY f.idx", (sid, page)).fetchall()))
        if proc:
            want = (step_text or "").strip()[:24]
            st = db.execute("SELECT figure_id FROM steps WHERE procedure_id=? AND page=? AND substr(text,1,?)=?",
                            (proc[0], page, len(want), want)).fetchone() if want else None
            if st and st[0]:
                tiers.append(("step", db.execute(f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id "
                                                 "WHERE f.id=?", (st[0],)).fetchall()))
            tiers.append(("procedure", db.execute(
                f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.procedure_id=? "
                "ORDER BY f.page, f.idx", (proc[0],)).fetchall()))
        if sid:
            refs = step_refs(step_text) + [r for (rj,) in (db.execute(
                "SELECT refs_json FROM steps WHERE procedure_id=?", (proc[0],)).fetchall() if proc else [])
                for r in json.loads(rj or "[]")]
            ref_pages = []
            for r in refs:
                if "page" in r:
                    lab = db.execute("SELECT page FROM pages WHERE source_id=? AND label=?",
                                     (sid, str(r["page"]))).fetchone()
                    ref_pages.append(lab[0] if lab else r["page"])
            if ref_pages:
                marks = ",".join("?" * len(ref_pages))
                tiers.append(("cross_ref", db.execute(
                    f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.source_id=? "
                    f"AND f.page IN ({marks}) ORDER BY f.page, f.idx", (sid, *ref_pages)).fetchall()))
            if proc and proc[1]:
                tiers.append(("section", db.execute(
                    f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.section_id=? "
                    "ORDER BY f.page, f.idx", (proc[1],)).fetchall()))
        if sid and page and not (proc and proc[1]):  # no bookmarks: the overview pages just before (as v0.3 did)
            tiers.append(("nearby", db.execute(
                f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.source_id=? "
                "AND f.page BETWEEN ? AND ? ORDER BY ABS(f.page-?), f.idx", (sid, max(1, page - 8), page + 8, page)
            ).fetchall()))
        if zone and system:
            tiers.append(("area", db.execute(
                f"SELECT {fig_cols} FROM figures f JOIN sources s ON s.id=f.source_id WHERE f.zone=? AND f.system=? "
                "ORDER BY s.key=? DESC, f.page, f.idx", (zone, system, file)).fetchall()))
        order = ("step", "page", "procedure", "cross_ref", "section", "nearby", "area")
        tiers.sort(key=lambda t: order.index(t[0]))
        for why, figs in tiers:
            best = None
            for fid, _sid, key, pg, idx, fzone in figs:
                if why != "cross_ref" and zone and fzone and fzone != zone:
                    continue  # never another area of the car
                items = db.execute("SELECT item, part, notes_json, torque_nm FROM legend_items WHERE figure_id=? "
                                   "ORDER BY id", (fid,)).fetchall()
                legend = [{"n": int(i) if str(i).isdigit() else i, "name": p, "notes": json.loads(nj or "[]"),
                           "torque_nm": t} for i, p, nj, t in items]
                for item in legend:
                    sc = _name_score(text, item["name"])
                    if sc >= PICK_MIN_SCORE and (best is None or sc > best[0]):
                        best = (sc, {"file": key, "page": pg, "figure": idx, "item": item, "legend": legend,
                                     "why": why})
            if best:
                return best[1]
    return None


def find_figure(library: "Library", file: str, part: str, near: int | None = None, max_pages: int = 12,
                ocr: Callable[[bytes], list[str]] | None = ocr_png) -> dict | None:
    """The manual figure that best shows `part` (roadmap Stage 6): pages of `file` that the search finds for the
    part, plus the overview pages just before `near`, scored by how well a legend item names the part.
    Returns {file, page, figure, item, legend} or None. Never invents: no matching legend item, no figure."""
    if not part.strip() or file not in library.page_counts():
        return None
    n = library.page_counts()[file]
    pages: list[int] = [p for p in range(near, max(0, near - 8), -1) if 1 <= p <= n] if near else []
    for h in library.search(part, k=16, **({"kinds": list(CHUNK_KINDS)} if isinstance(library, Library) else {})):
        if h.file == file and h.page not in pages:
            pages.append(h.page)
    code_re = re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]{1,5}(?:-[A-Z0-9]{1,4})?\b")
    with contextlib.ExitStack() as stack:
        doc = None

        def page_text(pg: int) -> str:  # the text layer, from the store (the PDF only for a stand-in library)
            nonlocal doc
            if hasattr(library, "page_text"):
                try:
                    return library.page_text(file, pg)[0]
                except KeyError:
                    return ""
            if doc is None:
                import pymupdf as fitz

                doc = stack.enter_context(fitz.open(library.pdf_path(file)))
            return doc[pg - 1].get_text()

        def codes(pg: int) -> list[str]:  # variant codes such as FN3, FNR-G, C60 printed on a page
            text = re.sub(r"\b([A-Z]{2,})\s(\d)\b", r"\1\2", page_text(pg))  # "FN 3" -> "FN3"
            return [c for c in code_re.findall(text) if not re.fullmatch(r"[A-Z]\d", c)]  # "P1" = link debris

        want: set[str] = set()
        if near:  # the variant the step's page is about: its most frequent code(s)
            from collections import Counter

            cnt = Counter()
            for pg in range(near, max(0, near - 5), -1):  # a procedure's later pages inherit its heading's variant
                cnt = Counter(codes(pg))
                if cnt:
                    break
            if cnt:
                top = max(cnt.values())
                want = {c for c, v in cnt.items() if v == top}
        page_codes = {p: set(codes(p)) for p in pages[:max_pages]}
    best = None
    for p in pages[:max_pages]:
        try:
            meta = page_meta(library, file, p, ocr)
        except Exception:
            continue
        if not meta["figures"] or not meta["legend"]:
            continue
        same_variant = 0.3 if want and (want & page_codes[p]) else 0.0  # e.g. the FN3 overview for an FN3 job
        closeness = 0.05 / (1 + abs((near or p) - p))
        for item in meta["legend"]:
            score = _name_score(part, item["name"])
            if score < 0.5:
                continue
            score += same_variant + closeness
            if best is None or score > best[0]:
                best = (score, {"file": file, "page": p, "figure": 0, "item": item, "legend": meta["legend"]})
    return best[1] if best else None


# ---- markup placement (roadmap Stage 7) ----
LOCATE_DPI = 300  # figure crops are analysed at this resolution
_DIGITS_RE = re.compile(r"^\d{1,2}$")


def ocr_boxes(png: bytes) -> list[tuple[str, float, float, float, float]]:
    """OCR a PNG and return (text, x0, y0, x1, y1) per text box in image pixels (RapidOCR)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(png)
    out = []
    for box, text, _score in result or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        if text.strip():
            out.append((text.strip(), min(xs), min(ys), max(xs), max(ys)))
    return out


def _dark(gray: np.ndarray) -> np.ndarray:
    return gray < 110


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary erosion with a (2r+1)² square: a pixel survives only when its whole neighbourhood is set."""
    out = mask.copy()
    h, w = mask.shape
    pad = np.pad(mask, r, constant_values=False)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= pad[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


def _components(mask: np.ndarray, max_n: int = 400) -> list[tuple[int, int, int, int, int]]:
    """Connected components (4-neighbour) of a small binary mask as (x0, y0, x1, y1, area)."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    comps = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        x0 = x1 = sx
        y0 = y1 = sy
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        comps.append((x0, y0, x1, y1, area))
        if len(comps) >= max_n:
            break
    return comps


def find_arrows(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Solid black arrowheads in a line drawing: blobs that survive an erosion which removes thin lines,
    small and compact. Boxes in image pixels."""
    solid = _erode(_dark(gray), 3)
    h, w = gray.shape
    lo, hi = max(10, min(h, w) // 40), max(20, min(h, w) // 8)
    out = []
    for x0, y0, x1, y1, area in _components(solid):
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (lo <= max(bw, bh) <= hi) or min(bw, bh) < 3:
            continue
        fill = area / (bw * bh)
        if 0.25 <= fill <= 0.8 and max(bw, bh) / min(bw, bh) <= 3.5:
            out.append((x0, y0, x1 + 1, y1 + 1, area))
    out.sort(key=lambda a: -a[4])
    return [a[:4] for a in out]


def _arcs(dark: np.ndarray, x: float, y: float, r: float) -> int:
    """Separate dark arcs on a circle of radius r around (x, y): 2 on a line, 3 or more at a junction."""
    h, w = dark.shape
    a = np.radians(np.arange(0, 360, 5))
    xs, ys = np.round(x + r * np.cos(a)).astype(int), np.round(y + r * np.sin(a)).astype(int)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    on = np.zeros(len(a), dtype=bool)
    on[ok] = dark[ys[ok], xs[ok]]
    if on.all():
        return 1
    return int(np.sum(on & ~np.roll(on, 1)))


def follow_leader(gray: np.ndarray, box: tuple[float, float, float, float],
                  others: list[tuple[float, float, float, float]] = ()) -> tuple[float, float, float, float] | None:
    """From a legend number's text box, walk its leader line (straight or bent) to the part it points at.
    `others` are the other text boxes (blanked so the walk never jumps to a neighbouring number).
    Returns (x, y, dx, dy): where the line meets the part and the direction it was heading, or None."""
    dark = _dark(gray).copy()
    h, w = dark.shape
    for ox0, oy0, ox1, oy1 in list(others) + [box]:
        dark[max(0, int(oy0) - 2):int(oy1) + 3, max(0, int(ox0) - 2):int(ox1) + 3] = False
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach = max(x1 - x0, y1 - y0) * 1.6 + 12
    ys, xs = np.nonzero(dark[max(0, int(cy - reach)):int(cy + reach) + 1, max(0, int(cx - reach)):int(cx + reach) + 1])
    if not len(xs):
        return None
    xs, ys = xs + max(0, int(cx - reach)), ys + max(0, int(cy - reach))
    d = np.hypot(xs - cx, ys - cy)
    i = int(np.argmin(d))
    px, py = float(xs[i]), float(ys[i])
    vx, vy = (px - cx) / (d[i] or 1), (py - cy) / (d[i] or 1)

    def is_dark(x: float, y: float) -> bool:
        xi, yi = int(round(x)), int(round(y))
        return 0 <= xi < w and 0 <= yi < h and bool(dark[yi, xi])

    travelled, limit = 0.0, np.hypot(w, h) * 0.45
    angles = np.radians(np.arange(-60, 61, 10))
    while travelled < limit:
        hits = []
        for L in (2, 3, 4, 5, 6):
            for a in angles:
                ca, sa = np.cos(a), np.sin(a)
                dx, dy = vx * ca - vy * sa, vx * sa + vy * ca
                if is_dark(px + dx * L, py + dy * L):
                    hits.append((L, abs(a), a, dx, dy))
            if hits:
                break
        if not hits:
            break
        if travelled > 25 and _arcs(dark, px, py, 7) >= 3:  # a junction: the leader has met the part's outline
            break
        L, _, _, dx, dy = min(hits)
        px, py = px + dx * L, py + dy * L
        nx, ny = 0.7 * vx + 0.3 * dx, 0.7 * vy + 0.3 * dy
        n = np.hypot(nx, ny) or 1
        vx, vy = nx / n, ny / n
        travelled += L
    if travelled < 15:
        return None
    return px, py, vx, vy


def _figure_crop(pdf_page, fig: Figure, dpi: int = LOCATE_DPI) -> tuple[np.ndarray, bytes, float]:
    """Greyscale array and PNG of a figure at `dpi`, plus pixels per PDF point."""
    import pymupdf as fitz

    clip = fitz.Rect(fig.x, fig.y, fig.x + fig.w, fig.y + fig.h)
    pix = pdf_page.get_pixmap(dpi=dpi, clip=clip, colorspace=fitz.csGRAY)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return gray, pix.tobytes("png"), dpi / 72


def _step_tokens(text: str) -> set[str]:
    stem = lambda t: t[:-1] if t.endswith("s") else t  # noqa: E731
    return {stem(t) for t in _tokens(text) if len(t) > 2 and t not in ("the", "and", "remove", "from", "with")}


def _pick_figure(lines_or_page, figs: list[Figure], text: str) -> int:
    """The figure whose surrounding instruction lines share the most words with the step. Takes the page's
    text lines [x0, y0, x1, y1, text] (or a PDF page)."""
    if len(figs) < 2:
        return 0
    want = _step_tokens(text)
    raw = lines_or_page if isinstance(lines_or_page, list) else _page_lines(lines_or_page)
    lines = [((x0, y0, x1, y1), t) for x0, y0, x1, y1, t in raw]
    best = (-1.0, 0)
    for i, f in enumerate(figs):
        near = " ".join(t for (x0, y0, x1, y1), t in lines  # VW pages: the instruction sits just above its figure
                        if f.y - 60 <= (y0 + y1) / 2 <= f.y + f.h * 0.5 and (x1 <= f.x + 10 or y1 <= f.y))
        got = len(want & _step_tokens(near)) - i * 0.01  # ties: the upper figure
        if got > best[0]:
            best = (got, i)
    return best[1]


VISION_PROMPT = ("Find: {part}. This is a line drawing from a car repair manual. Reply with JSON only: "
                 '{{"x": left, "y": top, "w": width, "h": height}} as fractions 0..1 of the image size, '
                 'or {{"found": false}} if the part is not in the drawing.')


def vision_box(base: str, model: str, png: bytes, part: str, post: Callable = requests.post,
               timeout: float = 60) -> list[float] | None:
    """One vision call: the part's box in image pixels, or None. Fractions or 0..1000 coordinates accepted."""
    import base64

    from PIL import Image

    w, h = Image.open(io.BytesIO(png)).size
    prompt = VISION_PROMPT.format(part=part[:80])
    t0 = time.perf_counter()
    try:
        r = post(base + "/api/generate", json={"model": model, "prompt": prompt,
                                               "images": [base64.b64encode(png).decode()], "format": "json",
                                               "stream": False, "keep_alive": -1, "options": {"temperature": 0}},
                 timeout=timeout)
        r.raise_for_status()
        d = r.json()
    except Exception as e:
        TELEMETRY.error("request", f"{model} (find a part) failed: {_one_line(e)}", e, stream="models",
                        model=model, provider="local", purpose="locate part", part=part[:80])
        raise
    got = _json_blob(d.get("response", ""))
    if TELEMETRY.on("models"):
        rec = {"model": model, "provider": "local", "purpose": "locate part", "part": part[:80],
               "image": f"[image {w}×{h}, {len(png) // 1024} KB]", "seconds": round(time.perf_counter() - t0, 3),
               "tokens_in": d.get("prompt_eval_count"), "tokens_out": d.get("eval_count"), "reply_preview": got}
        if TELEMETRY.on("models", "detail"):
            rec.update(prompt=prompt, reply=d.get("response", ""))
        TELEMETRY.model("request", f"{model}: looked for \"{part[:40]}\" in a figure", **rec)
    if not got or got.get("found") is False or not all(isinstance(got.get(k), (int, float)) for k in "xywh"):
        return None
    x, y, bw, bh = (float(got[k]) for k in "xywh")
    scale = 1000.0 if max(x, y, bw, bh) > 1.5 else 1.0  # Qwen-VL style 0..1000 grids
    if max(x, y, bw, bh) > 1000:
        return None
    return [x / scale * w, y / scale * h, bw / scale * w, bh / scale * h]


def locate_part(library: "Library", file: str, page: int, part: str = "", text: str = "", item: int | None = None,
                figure: int | None = None, ocr_boxes_fn: Callable | None = ocr_boxes,
                vision: Callable[[bytes, str], list[float] | None] | None = None) -> dict | None:
    """Where on a page the orange ring goes for a step (roadmap Stage 7, ruling D2).
    Tries, in order: the vision model's box for the part; solid arrows when the step says "-arrow(s)-";
    the legend number of the part followed along its leader line; the figure inset by 8 %.
    Returns {"figure", "box": [x, y, w, h] in UNIT_DPI pixels, "how", "item"} or None (no figure)."""
    key = hashlib.sha256(json.dumps([part, text, item, figure, vision is not None]).encode()).hexdigest()[:12]
    k = UNIT_DPI / 72
    with _PageSource(library, file, page) as src:
        cache = data_dir() / "page_cache" / f"{src.tag}_{page}_loc_{key}.json"
        if cache.exists():
            try:
                return json.loads(cache.read_text("utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        figs = src.figures()
        if not figs:
            return None
        legend = src.legend(figs)
        n = item
        if n is None and part.strip():
            scored = sorted(((_name_score(part, li.name), li.n) for li in legend), reverse=True)
            n = scored[0][1] if scored and scored[0][0] >= 0.5 else None
        fi = figure if figure is not None and 0 <= figure < len(figs) else (
            0 if n is not None else _pick_figure(src.lines(), figs, text or part))
        fig = figs[fi]
        gray, png, s = src.crop(fi, fig)
        out = None

        def unit(bx: float, by: float, bw: float, bh: float) -> list[int]:  # crop pixels -> UNIT_DPI page
            return [round((fig.x + bx / s) * k), round((fig.y + by / s) * k), round(bw / s * k), round(bh / s * k)]

        if vision is not None and part.strip():
            try:
                b = vision(png, part)
            except Exception:
                b = None
            gh, gw = gray.shape
            if b and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
                bx, by, bw, bh = b
                if 0 <= bx < gw and 0 <= by < gh and 4 <= bw <= gw and 4 <= bh <= gh:
                    out = {"how": "vision", "box": unit(bx, by, min(bw, gw - bx), min(bh, gh - by))}
        if out is None and re.search(r"-\s*arrows?\s*-|\barrows?\b", text, re.I):
            want = 2 if re.search(r"arrows|both|two", text, re.I) else 1
            arrows = find_arrows(gray)[:want]
            if arrows:
                x0, y0 = min(a[0] for a in arrows), min(a[1] for a in arrows)
                x1, y1 = max(a[2] for a in arrows), max(a[3] for a in arrows)
                pad = max(gray.shape) * 0.05
                out = {"how": "arrows", "box": unit(max(0, x0 - pad), max(0, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)}
        if out is None and n is not None and ocr_boxes_fn is not None:
            try:
                boxes = ocr_boxes_fn(png)
            except Exception:
                boxes = []
            labels = [b for b in boxes if _DIGITS_RE.match(b[0]) and int(b[0]) == n]
            if labels:
                bx = labels[0][1:]
                end = follow_leader(gray, bx, [b[1:] for b in boxes if b[1:] != bx])
                r = max(gray.shape) * 0.08
                if end is not None:  # the part sits just past the end of its leader line
                    cx, cy = end[0] + end[2] * r * 0.6, end[1] + end[3] * r * 0.6
                else:
                    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                out = {"how": "leader" if end is not None else "label",
                       "box": unit(max(0, cx - r), max(0, cy - r), 2 * r, 2 * r)}
        if out is None:
            out = {"how": "figure", "box": unit(gray.shape[1] * 0.08, gray.shape[0] * 0.08,
                                                gray.shape[1] * 0.84, gray.shape[0] * 0.84)}
    out.update(figure=fi, item=n)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(out), "utf-8")
        os.replace(tmp, cache)
    except OSError:
        pass
    return out


# ---- vision tools (roadmap Stage 5): models see pages, figures and photos, and mark parts ----
IMAGE_BUDGET_DEFAULT = 4  # Settings → Chat → Images per answer: images kept visible to the model in one answer
VIEW_DPI = 150  # view_page and view_figure renders; zoom goes up to ZOOM_DPI
ZOOM_DPI = 300
VIEW_MAX_PX = 1600  # longest side of any image sent to a model
LOOK_TOOLS_PROMPT = """
Looking at pages: you can see images. view_page shows a whole manual page, view_figure one figure with its legend,
zoom a part of any image you have (values printed only in a figure, small callouts). Every image has an id (image1,
image2, ...); coordinates are 0-1000 across and down that image. When you name a part the user should find, ring it
with mark_part on the image where you saw it (a manual figure, or the user's photo), with a short label. Only the
last few images stay visible; call view_* or zoom again for an older one."""


@dataclass
class VisionImage:
    id: str
    kind: str  # "page" (a manual page or a crop of it) | "photo" (the user's attachment)
    box: list[float]  # page: [x, y, w, h] in UNIT_DPI page pixels; photo: [x, y, w, h] as fractions of the photo
    file: str = ""
    page: int = 0
    photo: str = ""  # attachment id
    path: str = ""  # photo file


class VisionBook:
    """The images one answer has shown the model, by id, and the marks it placed (Stage 5). Ids carry on from the
    images in the question (image1 = the first photo ...), so "image 2" in the prompt and image2 in a tool match."""

    def __init__(self, preset: list[dict] | None = None) -> None:
        self.images: dict[str, VisionImage] = {}
        self.marks: list[dict] = []
        self.calcs: list[dict] = []  # Stage 6: calculate / engineering / analyze calls with inputs and outputs
        self.charts: list[dict] = []  # Stage 6 (T6.2): charts for the answer (log_chart)
        self.tables: list[dict] = []  # Stage 6: tables for the answer (analyze, T6.3)
        self._lock = threading.Lock()
        for d in preset or []:
            self.add(**d)

    def add(self, **kw) -> VisionImage:
        with self._lock:
            img = VisionImage(id=f"image{len(self.images) + 1}", **kw)
            self.images[img.id] = img
            return img

    def add_calc(self, tool: str, args: dict, text: str, result: dict | None = None) -> None:
        with self._lock:
            if len(self.calcs) < 60:
                self.calcs.append({"tool": tool, "args": json.loads(json.dumps(args, default=str)), "text": text[:2000],
                                   "result": json.loads(json.dumps(result or {}, default=str))})

    def get(self, ref: str) -> VisionImage | None:
        ref = re.sub(r"\s+", "", str(ref or "").lower())
        return self.images.get(ref if ref.startswith("image") else f"image{ref}")


def _fit(im, longest: int = VIEW_MAX_PX):
    if max(im.size) > longest:
        im.thumbnail((longest, longest))
    return im


def _page_image(library: "Library", file: str, page: int, dpi: int):
    from PIL import Image

    return Image.open(render_page_jpeg(library, file, page, dpi)).convert("RGB")


def _check_page(library: "Library", file: str, page) -> tuple[str, int]:
    counts = library.page_counts()
    if file not in counts:
        raise ValueError(f"No manual called {file!r}. Use the exact file name from search results.")
    try:
        page = int(page)
    except (TypeError, ValueError):
        raise ValueError("page must be a number") from None
    if not 1 <= page <= counts[file]:
        raise ValueError(f"{file} has pages 1-{counts[file]}.")
    return file, page


def _box1000(args: dict) -> tuple[float, float, float, float]:
    """x, y, w, h from 0..1000 arguments, clamped to the image."""
    try:
        x, y, w, h = (float(args.get(k)) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError):
        raise ValueError("give x, y, w and h, each 0-1000 of the image") from None
    x, y = min(max(x, 0), 999), min(max(y, 0), 999)
    w, h = min(max(w, 1), 1000 - x), min(max(h, 1), 1000 - y)
    return x / 1000, y / 1000, w / 1000, h / 1000


def vision_tools(library: "Library", book: VisionBook) -> list[AgentTool]:
    """view_page, view_figure, zoom and mark_part: offered to vision models only (AgentTool.needs_vision)."""
    from PIL import Image

    k = UNIT_DPI / 72

    def page_crop(file: str, page: int, box: list[float], dpi: int):
        """A crop of a page; box in UNIT_DPI pixels."""
        im = _page_image(library, file, page, dpi)
        s = dpi / UNIT_DPI
        x, y, w, h = box
        return im.crop((round(x * s), round(y * s), round((x + w) * s), round((y + h) * s)))

    def shown(img: VisionImage, im, what: str) -> ToolResult:
        return ToolResult(f"{img.id}: {what}. Coordinates for zoom and mark_part: 0-1000 across and down {img.id}.",
                          images=[_jpeg_bytes(_fit(im))],
                          refs=[{"file": img.file, "page": img.page}] if img.kind == "page" else [])

    def view_page(args: dict, ctx: LoopContext) -> ToolResult:
        file, page = _check_page(library, args.get("file"), args.get("page"))
        im = _page_image(library, file, page, VIEW_DPI)
        box = [0, 0, im.width * UNIT_DPI / VIEW_DPI, im.height * UNIT_DPI / VIEW_DPI]
        img = book.add(kind="page", box=box, file=file, page=page)
        return shown(img, im, f"{file} p.{page}, the whole page")

    def view_figure(args: dict, ctx: LoopContext) -> ToolResult:
        file, page = _check_page(library, args.get("file"), args.get("page"))
        with _PageSource(library, file, page) as src:
            figs = src.figures()
            if not figs:
                return ToolResult(f"{file} p.{page} has no figures. Use view_page to see the whole page.")
            try:
                fi = int(args.get("figure") or 0)
            except (TypeError, ValueError):
                fi = 0
            fi = min(max(fi, 0), len(figs) - 1)
            legend = src.legend(figs)
        f = figs[fi]
        pad = 0.03 * max(f.w, f.h)
        box = [max(0.0, (f.x - pad) * k), max(0.0, (f.y - pad) * k), (f.w + 2 * pad) * k, (f.h + 2 * pad) * k]
        img = book.add(kind="page", box=box, file=file, page=page)
        res = shown(img, page_crop(file, page, box, VIEW_DPI),
                    f"{file} p.{page}, figure {fi + 1} of {len(figs)}{' (' + f.code + ')' if f.code else ''}")
        if legend:
            res.text += "\nLegend:\n" + "\n".join(f"{li.n} - {li.name}" + (f" ({'; '.join(li.notes)})" if li.notes else "")
                                                for li in legend[:40])
        return res

    def zoom(args: dict, ctx: LoopContext) -> ToolResult:
        src = book.get(args.get("image"))
        if src is None:
            return ToolResult(f"No image {args.get('image')!r}. Ids so far: {', '.join(book.images) or 'none'}.")
        fx, fy, fw, fh = _box1000(args)
        bx, by, bw, bh = src.box
        box = [bx + fx * bw, by + fy * bh, fw * bw, fh * bh]
        if src.kind == "photo":
            im = Image.open(src.path).convert("RGB")
            W, H = im.size
            crop = im.crop((round(box[0] * W), round(box[1] * H), round((box[0] + box[2]) * W),
                            round((box[1] + box[3]) * H)))
            img = book.add(kind="photo", box=box, photo=src.photo, path=src.path)
            return shown(img, crop, f"zoom into {src.id} (your photo)")
        dpi = min(ZOOM_DPI, max(VIEW_DPI, round(VIEW_MAX_PX * UNIT_DPI / max(box[2], box[3], 1))))
        img = book.add(kind="page", box=box, file=src.file, page=src.page)
        return shown(img, page_crop(src.file, src.page, box, dpi), f"zoom into {src.id} ({src.file} p.{src.page})")

    def mark_part(args: dict, ctx: LoopContext) -> ToolResult:
        src = book.get(args.get("image"))
        if src is None:
            return ToolResult(f"No image {args.get('image')!r}. Ids so far: {', '.join(book.images) or 'none'}.")
        fx, fy, fw, fh = _box1000(args)
        bx, by, bw, bh = src.box
        box = [bx + fx * bw, by + fy * bh, fw * bw, fh * bh]
        label = re.sub(r"\s+", " ", str(args.get("label") or "")).strip()[:120] or "This part"
        try:
            step = int(args["step"]) if args.get("step") not in (None, "") else None
        except (TypeError, ValueError):
            step = None
        with book._lock:
            if len(book.marks) >= 12:
                return ToolResult("You already placed 12 marks in this answer; that is the limit.")
            if src.kind == "photo":
                book.marks.append({"photo": src.photo, "box": [round(v, 4) for v in box], "label": label, "step": step})
            else:
                book.marks.append({"file": src.file, "page": src.page, "box": [round(v) for v in box], "label": label,
                                   "step": step})
        return ToolResult(f"Marked {label!r} on {src.id}" + (f" for step {step}" if step else "") + ".")

    img_arg = {"type": "string", "description": "An image id from an earlier view or zoom, e.g. image2."}
    box_args = {c: {"type": "number", "description": d} for c, d in
                (("x", "Left edge, 0-1000 across the image."), ("y", "Top edge, 0-1000 down the image."),
                 ("w", "Width, 0-1000."), ("h", "Height, 0-1000."))}
    fp = {"file": {"type": "string", "description": "Manual file name exactly as in search results."},
          "page": {"type": "integer", "description": "Page number."}}
    return [
        AgentTool("view_page", "See a whole manual page as an image (figures, tables, callouts).",
                  {"type": "object", "properties": fp, "required": ["file", "page"]}, view_page, needs_vision=True),
        AgentTool("view_figure", "See one figure of a manual page, enlarged, with its legend as text.",
                  {"type": "object", "properties": {**fp, "figure": {
                      "type": "integer", "description": "Which figure on the page, 0 = the first (top)."}},
                   "required": ["file", "page"]}, view_figure, needs_vision=True),
        AgentTool("zoom", "Enlarge part of an image you have seen, to read small print or values in a figure.",
                  {"type": "object", "properties": {"image": img_arg, **box_args},
                   "required": ["image", "x", "y", "w", "h"]}, zoom, needs_vision=True),
        AgentTool("mark_part", "Ring a part on an image (manual figure or the user's photo) with a short label, so "
                  "the user sees where it is. Optionally say which answer step it belongs to.",
                  {"type": "object", "properties": {"image": img_arg, **box_args,
                                                    "label": {"type": "string", "description": "Short label, e.g. '9 Guide bolt'."},
                                                    "step": {"type": "integer", "description": "Answer step number (optional)."}},
                   "required": ["image", "x", "y", "w", "h", "label"]}, mark_part, needs_vision=True),
    ]


def _marks_data(book: VisionBook) -> dict:
    """The marks a model placed (mark_part), split for the UI: rings on manual pages and rings on the user's photos."""
    return {"marks": [m for m in book.marks if "file" in m], "photo_marks": [m for m in book.marks if "photo" in m],
            "calcs": list(book.calcs), "charts": list(book.charts), "tables": list(book.tables)}


# ---- calculation and engineering tools (roadmap Stage 6, D7) ----
import ast  # noqa: E402
import math  # noqa: E402

# unit -> (dimension, factor to SI, offset). Temperatures are affine (K = v * factor + offset).
UNITS: dict[str, tuple[str, float, float]] = {}


def _u(dim: str, factor: float, *names: str, offset: float = 0.0) -> None:
    for n in names:
        UNITS[n.lower()] = (dim, factor, offset)


_u("torque", 1.0, "nm", "n·m", "n.m", "newton-metre", "newton-meter")
_u("torque", 1.3558179483314004, "lb-ft", "lbft", "ft-lb", "ftlb", "lbf·ft", "lbf-ft", "ft·lbf")
_u("torque", 0.1129848290276167, "lb-in", "lbin", "in-lb", "inlb")
_u("torque", 9.80665, "kgm", "kgf·m", "kgf-m", "mkg")
_u("pressure", 1e5, "bar")
_u("pressure", 100.0, "mbar", "hpa")
_u("pressure", 1000.0, "kpa")
_u("pressure", 1.0, "pa")
_u("pressure", 6894.757293168361, "psi")
_u("pressure", 101325.0, "atm")
_u("pressure", 3386.389, "inhg")
_u("temperature", 1.0, "k", "kelvin")
_u("temperature", 1.0, "c", "°c", "degc", "celsius", offset=273.15)
_u("temperature", 5 / 9, "f", "°f", "degf", "fahrenheit", offset=273.15 - 32 * 5 / 9)
_u("length", 1e-3, "mm")
_u("length", 1e-2, "cm")
_u("length", 1.0, "m")
_u("length", 0.0254, "in", "inch", '"')
_u("length", 0.3048, "ft", "feet")
_u("length", 1000.0, "km")
_u("length", 1609.344, "mi", "mile", "miles")
_u("volume", 1e-3, "l", "litre", "liter", "litres", "liters")
_u("volume", 1e-6, "ml", "cc", "cm3", "cm³")
_u("volume", 0.000946352946, "qt", "us_qt", "quart")
_u("volume", 0.0011365225, "imp_qt", "uk_qt")
_u("volume", 0.003785411784, "gal", "us_gal", "gallon")
_u("volume", 0.00454609, "imp_gal", "uk_gal")
_u("volume", 1.6387064e-5, "cu_in", "ci", "in3", "in³")
_u("mass", 1e-3, "g")
_u("mass", 1.0, "kg")
_u("mass", 0.45359237, "lb", "lbs")
_u("mass_flow", 1e-3, "g/s")
_u("mass_flow", 1.0, "kg/s")
_u("mass_flow", 1 / 3600, "kg/h", "kg/hr")
_u("mass_flow", 0.45359237 / 60, "lb/min")
_u("mass_flow", 0.45359237 / 3600, "lb/h", "lb/hr")
_u("volume_flow", 1e-6 / 60, "cc/min", "ml/min")
_u("volume_flow", 1e-3 / 3600, "l/h", "l/hr")
_u("volume_flow", 1e-3 / 60, "l/min")
_u("volume_flow", 0.028316846592 / 60, "cfm")
_u("volume_flow", 1.0, "m3/s", "m³/s")
_u("power", 1000.0, "kw")
_u("power", 1.0, "w")
_u("power", 745.6998715822702, "hp", "bhp", "whp")
_u("power", 735.49875, "ps", "cv", "metric_hp")
_u("speed", 1 / 3.6, "km/h", "kph", "kmh")
_u("speed", 0.44704, "mph")
_u("speed", 1.0, "m/s")
_u("angle", 1.0, "deg", "°")
_u("ratio", 1.0, "ratio", "x")


def convert_units(value: float, src: str, dst: str) -> float:
    a, b = UNITS.get(src.strip().lower()), UNITS.get(dst.strip().lower())
    if a is None or b is None:
        bad = src if a is None else dst
        raise ValueError(f"Unknown unit {bad!r}. Known: {', '.join(sorted({k for k in UNITS if k.isascii()}))}")
    if a[0] != b[0]:
        raise ValueError(f"Can't convert {a[0]} ({src}) to {b[0]} ({dst}).")
    si = float(value) * a[1] + a[2]
    return (si - b[2]) / b[1]


_CALC_FUNCS = {"sqrt": math.sqrt, "sin": lambda d: math.sin(math.radians(d)), "cos": lambda d: math.cos(math.radians(d)),
               "tan": lambda d: math.tan(math.radians(d)), "log": math.log10, "ln": math.log, "exp": math.exp,
               "abs": abs, "round": round, "min": min, "max": max, "pi": math.pi}


def safe_eval(expr: str) -> float:
    """Arithmetic only: numbers, + - * / ** %, brackets, and sqrt sin cos tan (degrees) log ln exp abs round min max pi."""
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "") if expr.count(",") and \
        not re.search(r"\w\s*\(", expr) else expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expr) > 400:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
                   ast.Mod: lambda: a % b, ast.FloorDiv: lambda: a // b}
            if isinstance(n.op, ast.Pow):
                if abs(b) > 64:
                    raise ValueError("exponent too large")
                return a ** b
            if type(n.op) in ops:
                return ops[type(n.op)]()
        if isinstance(n, ast.Name) and n.id == "pi":
            return math.pi
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _CALC_FUNCS and not n.keywords:
            return _CALC_FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"Not allowed in a calculation: {ast.dump(n)[:60]}")

    out = ev(tree)
    if isinstance(out, complex) or not math.isfinite(out):
        raise ValueError("the result is not a real number")
    return out


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    return f"{v:.4g}" if a < 0.01 or a >= 1e6 else f"{v:,.4f}".rstrip("0").rstrip(".")


R_AIR = 287.05  # J/(kg·K)
P_SEA = 101325.0  # Pa


def _ambient_pa(alt_m: float) -> float:
    return P_SEA * (1 - 2.25577e-5 * alt_m) ** 5.25588


@dataclass
class Formula:
    name: str
    title: str
    text: str  # the formula, as printed in the result
    inputs: dict  # name -> (unit, default or None, (lo, hi) validity, description)
    run: Callable[..., dict]  # -> {"name": (value, unit)}
    source: str = ""


def _tyre_diameter_mm(tyre: str) -> float:
    m = re.fullmatch(r"\s*(\d{3})\s*/\s*(\d{2})\s*[A-Za-z]*\s*(\d{2})\s*", str(tyre))
    if not m:
        raise ValueError("tyre size like 235/45R17")
    w, ar, rim = (int(x) for x in m.groups())
    return rim * 25.4 + 2 * w * ar / 100


def _f_pressure_ratio(boost_bar, altitude_m):
    amb = _ambient_pa(altitude_m)
    return {"ambient pressure": (amb / 1e5, "bar"), "pressure ratio": ((boost_bar * 1e5 + amb) / amb, "")}


def _f_airflow(displacement_l, rpm, ve, boost_bar, iat_c, altitude_m):
    p = _ambient_pa(altitude_m) + boost_bar * 1e5
    rho = p / (R_AIR * (iat_c + 273.15))
    kg_s = displacement_l / 1000 * rpm / 120 * ve * rho
    return {"air density": (rho, "kg/m³"), "airflow": (kg_s * 1000, "g/s"),
            "airflow (lb/min)": (convert_units(kg_s, "kg/s", "lb/min"), "lb/min")}


def _f_power_airflow(airflow_gs, afr, bsfc_g_kwh):
    fuel_g_h = airflow_gs / afr * 3600
    kw = fuel_g_h / bsfc_g_kwh
    return {"fuel flow": (fuel_g_h / 1000, "kg/h"), "power": (kw, "kW"), "power (hp)": (kw / 0.7456998715822702, "hp")}


def _f_injector(power_kw, bsfc_g_kwh, cylinders, injector_cc_min, fuel_density_g_cc):
    per_cyl_g_min = power_kw * bsfc_g_kwh / 60 / cylinders
    need = per_cyl_g_min / fuel_density_g_cc
    return {"fuel per injector": (need, "cc/min"), "duty cycle": (need / injector_cc_min * 100, "%")}


def _f_intercooler(t_in_c, ambient_c, efficiency):
    return {"intercooler outlet": (t_in_c - efficiency * (t_in_c - ambient_c), "°C")}


def _f_compressor_out(t_in_c, pressure_ratio, efficiency):
    t1 = t_in_c + 273.15
    t2 = t1 * (1 + (pressure_ratio ** (0.4 / 1.4) - 1) / efficiency)
    return {"compressor outlet": (t2 - 273.15, "°C")}


def _f_torque_power(torque_nm, rpm):
    kw = torque_nm * rpm / 9549.296585513721
    return {"power": (kw, "kW"), "power (hp)": (kw / 0.7456998715822702, "hp"),
            "torque (lb-ft)": (convert_units(torque_nm, "nm", "lb-ft"), "lb-ft")}


def _f_power_torque(power_kw, rpm):
    nm = power_kw * 9549.296585513721 / rpm
    return {"torque": (nm, "Nm"), "torque (lb-ft)": (convert_units(nm, "nm", "lb-ft"), "lb-ft")}


def _f_road_speed(rpm, gear_ratio, final_drive, tyre_diameter_mm):
    circ_m = math.pi * tyre_diameter_mm / 1000
    kmh = rpm / (gear_ratio * final_drive) * circ_m * 60 / 1000
    return {"road speed": (kmh, "km/h"), "road speed (mph)": (convert_units(kmh, "km/h", "mph"), "mph")}


def _f_compression(bore_mm, stroke_mm, chamber_cc, gasket_bore_mm, gasket_thickness_mm, deck_mm, piston_cc):
    swept = math.pi / 4 * (bore_mm / 10) ** 2 * stroke_mm / 10
    gasket = math.pi / 4 * (gasket_bore_mm / 10) ** 2 * gasket_thickness_mm / 10
    deck = math.pi / 4 * (bore_mm / 10) ** 2 * deck_mm / 10
    clear = chamber_cc + gasket + deck + piston_cc
    return {"swept volume per cylinder": (swept, "cc"), "clearance volume": (clear, "cc"),
            "compression ratio": ((swept + clear) / clear, ":1")}


FORMULAS: dict[str, Formula] = {f.name: f for f in [
    Formula("pressure_ratio", "Compressor pressure ratio at altitude",
            "PR = (boost + p_amb) / p_amb;  p_amb = 1.01325 bar × (1 − 2.25577e-5 × h)^5.25588",
            {"boost_bar": ("bar", None, (0, 3.5), "gauge boost"), "altitude_m": ("m", 0, (0, 5000), "altitude")},
            _f_pressure_ratio, "ISA barometric formula"),
    Formula("engine_airflow", "Engine airflow from displacement, rpm, VE and boost",
            "ṁ = V_d × rpm/120 × VE × ρ;  ρ = (p_amb + boost) / (R × T_intake), R = 287.05 J/kg·K (4-stroke)",
            {"displacement_l": ("L", None, (0.5, 8), "engine displacement"), "rpm": ("rpm", None, (500, 9500), "engine speed"),
             "ve": ("", 0.9, (0.5, 1.2), "volumetric efficiency (0.85-1.0 typical)"),
             "boost_bar": ("bar", 0, (0, 3.5), "gauge boost"), "iat_c": ("°C", 35, (-30, 90), "intake air temperature"),
             "altitude_m": ("m", 0, (0, 5000), "altitude")}, _f_airflow, "ideal gas, speed-density"),
    Formula("power_from_airflow", "Power from airflow, AFR and BSFC",
            "fuel = ṁ_air / AFR;  P = fuel / BSFC",
            {"airflow_gs": ("g/s", None, (5, 800), "mass airflow"), "afr": ("", 12.0, (10, 16), "air-fuel ratio"),
             "bsfc_g_kwh": ("g/kWh", 310, (220, 420), "brake specific fuel consumption (turbo petrol ≈ 300-330)")},
            _f_power_airflow, "BSFC method"),
    Formula("injector_duty", "Fuel per injector and duty cycle",
            "per injector = P × BSFC / 60 / cylinders / ρ_fuel;  duty = need / injector size",
            {"power_kw": ("kW", None, (10, 1000), "engine power"), "bsfc_g_kwh": ("g/kWh", 310, (220, 420), "BSFC"),
             "cylinders": ("", 4, (1, 16), "injectors (one per cylinder)"),
             "injector_cc_min": ("cc/min", None, (100, 3000), "injector flow at rated pressure"),
             "fuel_density_g_cc": ("g/cc", 0.745, (0.7, 0.8), "petrol ≈ 0.745")}, _f_injector,
            "port injection; direct injectors are sized by pressure and pulse, not duty"),
    Formula("intercooler_outlet", "Intercooler outlet temperature from efficiency",
            "T_out = T_in − η × (T_in − T_ambient)",
            {"t_in_c": ("°C", None, (20, 250), "charge temperature into the intercooler"),
             "ambient_c": ("°C", 20, (-30, 50), "ambient temperature"),
             "efficiency": ("", 0.75, (0.5, 0.95), "intercooler effectiveness")}, _f_intercooler, "effectiveness model"),
    Formula("compressor_outlet", "Compressor outlet temperature",
            "T2 = T1 × (1 + (PR^0.286 − 1) / η_c)",
            {"t_in_c": ("°C", 25, (-30, 60), "compressor inlet temperature"),
             "pressure_ratio": ("", None, (1, 4.5), "compressor pressure ratio"),
             "efficiency": ("", 0.72, (0.55, 0.82), "compressor isentropic efficiency (from the map)")},
            _f_compressor_out, "isentropic compression, γ = 1.4"),
    Formula("torque_to_power", "Power from torque and rpm", "P [kW] = T [Nm] × rpm / 9549.3",
            {"torque_nm": ("Nm", None, (0, 3000), "torque"), "rpm": ("rpm", None, (100, 12000), "engine speed")},
            _f_torque_power),
    Formula("power_to_torque", "Torque from power and rpm", "T [Nm] = P [kW] × 9549.3 / rpm",
            {"power_kw": ("kW", None, (0, 2000), "power"), "rpm": ("rpm", None, (100, 12000), "engine speed")},
            _f_power_torque),
    Formula("road_speed", "Road speed from rpm and gearing", "v = rpm / (gear × final drive) × π × D_tyre",
            {"rpm": ("rpm", None, (100, 9500), "engine speed"), "gear_ratio": ("", None, (0.4, 6), "gear ratio"),
             "final_drive": ("", None, (2, 6), "final drive ratio"),
             "tyre_diameter_mm": ("mm", None, (450, 900), "tyre outer diameter (or pass tyre like 235/45R17)")},
            _f_road_speed),
    Formula("compression_ratio", "Static compression ratio",
            "CR = (V_swept + V_clear) / V_clear;  V_clear = chamber + gasket + deck + piston",
            {"bore_mm": ("mm", None, (50, 120), "bore"), "stroke_mm": ("mm", None, (50, 120), "stroke"),
             "chamber_cc": ("cc", None, (20, 120), "head chamber volume"),
             "gasket_bore_mm": ("mm", None, (50, 125), "gasket bore"),
             "gasket_thickness_mm": ("mm", None, (0.3, 3), "compressed gasket thickness"),
             "deck_mm": ("mm", 0.0, (-1, 2), "piston below deck at TDC (+) / above (−)"),
             "piston_cc": ("cc", 0.0, (-30, 40), "dish (+) or dome (−) volume")}, _f_compression),
]}


def run_formula(name: str, inputs: dict) -> dict:
    """Run a documented formula: {"formula", "title", "inputs": {name: [value, unit]}, "result": {name: [value, unit]},
    "warnings": [...]} . Inputs may be given as numbers or "value unit" strings in another unit."""
    f = FORMULAS.get(str(name or "").strip())
    if f is None:
        raise ValueError(f"No formula {name!r}. Use one of: {', '.join(FORMULAS)}")
    raw = dict(inputs or {})
    if f.name == "road_speed" and "tyre" in raw and "tyre_diameter_mm" not in raw:
        raw["tyre_diameter_mm"] = _tyre_diameter_mm(raw.pop("tyre"))
    vals, warns = {}, []
    for k, (unit, default, (lo, hi), _d) in f.inputs.items():
        v = raw.get(k, default)
        if v is None:
            raise ValueError(f"{f.name} needs {k} ({unit or 'number'})")
        if isinstance(v, str):
            m = re.fullmatch(r"\s*(-?[\d.]+)\s*([^\d\s].*)?\s*", v)
            if not m:
                raise ValueError(f"{k}: {v!r} is not a number")
            v = float(m.group(1))
            if m.group(2) and unit and m.group(2).strip().lower() != unit.lower():
                v = convert_units(v, m.group(2).strip(), {"°C": "c", "L": "l"}.get(unit, unit))
        v = float(v)
        if not lo <= v <= hi:
            warns.append(f"{k} = {_fmt(v)} {unit} is outside this formula's range ({_fmt(lo)}–{_fmt(hi)} {unit})")
        vals[k] = v
    unknown = set(raw) - set(f.inputs)
    if unknown:
        warns.append(f"ignored: {', '.join(sorted(unknown))}")
    res = f.run(**vals)
    if f.name == "injector_duty" and res["duty cycle"][0] > 85:
        warns.append("duty cycle above 85 %: the injectors are at their limit")
    return {"formula": f.name, "title": f.title, "text": f.text, "source": f.source,
            "inputs": {k: [vals[k], f.inputs[k][0]] for k in f.inputs},
            "result": {k: [round(v, 6), u] for k, (v, u) in res.items()}, "warnings": warns}


def formula_text(out: dict) -> str:
    ins = ", ".join(f"{k} = {_fmt(v)}{' ' + u if u else ''}" for k, (v, u) in out["inputs"].items())
    res = "; ".join(f"{k} = {_fmt(v)}{' ' + u if u and u != ':1' else (':1' if u == ':1' else '')}"
                    for k, (v, u) in out["result"].items())
    return (f"{out['title']}\nFormula: {out['text']}\nInputs: {ins}\nResult: {res}"
            + (f"\nSource: {out['source']}" if out.get("source") else "")
            + "".join(f"\nWARNING: {w}" for w in out["warnings"])
            + "\nCite this as (calculation) and state the inputs you assumed.")


def calc_tools(book: "VisionBook") -> list[AgentTool]:
    """calculate (arithmetic and unit conversion) and engineering (documented formulas). Every call is recorded in
    book.calcs with its inputs and output so it can be re-run (Stage 11) and shown under the answer."""

    def calculate(args: dict, ctx: LoopContext) -> ToolResult:
        if args.get("value") is not None and args.get("from") and args.get("to"):
            v = convert_units(float(args["value"]), str(args["from"]), str(args["to"]))
            book.add_calc("calculate", args, f"{_fmt(float(args['value']))} {args['from']} = {_fmt(v)} {args['to']}",
                          {"value": v, "unit": args["to"]})
            return ToolResult(f"{_fmt(float(args['value']))} {args['from']} = {_fmt(v)} {args['to']} (calculation)")
        expr = str(args.get("expression") or "").strip()
        if not expr:
            return ToolResult("Give an expression (e.g. 2.0 * 7000 / 120) or value + from + to for a unit conversion.")
        v = safe_eval(expr)
        book.add_calc("calculate", args, f"{expr} = {_fmt(v)}", {"value": v})
        return ToolResult(f"{expr} = {_fmt(v)} (calculation)")

    def engineering(args: dict, ctx: LoopContext) -> ToolResult:
        name = str(args.get("formula") or "").strip()
        if name in ("", "list", "help"):
            return ToolResult("Formulas:\n" + "\n".join(
                f"- {f.name}: {f.title}. Inputs: " + ", ".join(
                    f"{k} [{u or '-'}]" + (f" default {d}" if d is not None else "") for k, (u, d, _r, _x) in f.inputs.items())
                for f in FORMULAS.values()))
        ins = args.get("inputs") or {}
        if isinstance(ins, str):
            try:
                ins = json.loads(ins)
            except ValueError:
                return ToolResult("inputs must be an object, e.g. {\"torque_nm\": 350, \"rpm\": 4000}")
        out = run_formula(name, ins)
        text = formula_text(out)
        book.add_calc("engineering", {"formula": name, "inputs": ins}, text, out)
        return ToolResult(text)

    return [
        AgentTool("calculate", "Exact arithmetic (+ - * / ^, sqrt, sin/cos/tan in degrees, log, ln) or a unit "
                  "conversion (value, from, to: Nm/lb-ft, bar/psi/kPa, °C/°F/K, mm/in, L/qt/cc, g/s, lb/min, kg/h, "
                  "cc/min, kW/hp/PS, km/h/mph). Never do arithmetic in your head.",
                  {"type": "object", "properties": {
                      "expression": {"type": "string", "description": "e.g. (2.0 * 6000 / 120) * 0.95"},
                      "value": {"type": "number", "description": "value to convert"},
                      "from": {"type": "string", "description": "unit of value, e.g. Nm"},
                      "to": {"type": "string", "description": "unit wanted, e.g. lb-ft"}}, "required": []}, calculate),
        AgentTool("engineering", "Documented engine formulas with units and validity ranges: " + ", ".join(FORMULAS)
                  + ". formula=list shows each one's inputs. Returns the formula, inputs, result and warnings.",
                  {"type": "object", "properties": {
                      "formula": {"type": "string", "description": "formula name, or list"},
                      "inputs": {"type": "object", "description": "input name -> number, or \"value unit\" string"}},
                   "required": ["formula"]}, engineering),
    ]


# ---- owner data: CSV logs, statistics and charts (roadmap Stage 6, T6.2, D7) ----
DATA_MAX_ROWS = 500_000
DATA_MAX_FILES = 4  # CSV logs per message
CHART_MAX_POINTS = 600
CHART_MAX = 6  # charts per answer


def _num(x: str):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _is_num_col(vals: list) -> bool:
    return bool(vals) and isinstance(next((v for v in vals if v is not None), ""), float)


def read_table(path: str | Path, max_rows: int = DATA_MAX_ROWS) -> dict:
    """A CSV log as columns: {"columns": [...], "rows": n, "data": {col: list}, "truncated": bool}. A column whose
    filled cells all parse as numbers becomes floats (blank cells → None), otherwise strings. Delimiter sniffed
    (semicolon, tab, comma); decimal commas handled for semicolon files; leading comment lines (#), title lines and
    a units row under the header skipped; duplicate headers get a suffix; at most max_rows rows."""
    import csv

    with open(path, "rb") as f:
        raw = f.read(200 * 1024 * 1024)
    if b"\x00" in raw[:4096]:
        raise ValueError("it isn't a text CSV")
    text = raw.decode("utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.lstrip().startswith("#")] or lines
    if not lines:
        raise ValueError("the file is empty")
    delim = ","
    for d in (";", "\t", ","):  # ; and tab first: a comma inside them is a decimal comma
        counts = [ln.count(d) for ln in lines[:50]]
        tail = counts[len(counts) // 2:] or counts  # title lines at the top may have none
        if tail and min(tail) >= 1 and max(tail) - min(tail) <= max(1, min(tail) // 4):
            delim = d
            break
    rows = list(csv.reader(lines[:max_rows + 25], delimiter=delim))
    lens = [len(r) for r in rows[:200]]
    width = max(set(lens), key=lambda n: (lens.count(n), n))  # the data rows' width (title lines differ)
    start = next((i for i, r in enumerate(rows[:20]) if len(r) == width and all(c.strip() for c in r)),
                 next(i for i, r in enumerate(rows) if len(r) == width))
    head = [c.strip() or f"col{i + 1}" for i, c in enumerate(rows[start])]
    seen: dict[str, int] = {}
    for i, h in enumerate(head):
        if h in seen:
            seen[h] += 1
            head[i] = f"{h}_{seen[h]}"
        else:
            seen[h] = 1
    body = [r for r in rows[start + 1:] if len(r) == width]
    fix = (lambda c: c.replace(",", ".")) if delim == ";" else (lambda c: c)
    if len(body) > 1 and all(_num(fix(c.strip())) is None for c in body[0]) and \
            any(_num(fix(c.strip())) is not None for c in body[1]):
        body = body[1:]  # a units row under the header (s, rpm, bar)
    truncated = len(body) > max_rows
    body = body[:max_rows]
    cols: dict[str, list] = {}
    for j, h in enumerate(head):
        cells = [r[j].strip() for r in body]
        conv = [_num(fix(c)) if c else None for c in cells]
        numeric = any(v is not None for v in conv) and all(v is not None or not c for v, c in zip(conv, cells))
        cols[h] = conv if numeric else cells
    return {"columns": head, "rows": len(body), "data": cols, "truncated": truncated}


def table_preview(t: dict, n: int = 5) -> str:
    """What the model is told about an attached log: row count, columns with their kinds, the first rows."""
    kinds = ", ".join(f"{c} ({'number' if _is_num_col(t['data'][c]) else 'text'})" for c in t["columns"][:60])
    more = f" (+{len(t['columns']) - 60} more)" if len(t["columns"]) > 60 else ""
    rows = [", ".join("" if t["data"][c][i] is None else f"{t['data'][c][i]:g}" if isinstance(t["data"][c][i], float)
                      else str(t["data"][c][i]) for c in t["columns"][:12]) for i in range(min(n, t["rows"]))]
    cap = " (cut at the row limit)" if t.get("truncated") else ""
    return f"{t['rows']:,} rows{cap}. Columns: {kinds}{more}\nFirst rows: " + " | ".join(rows)


_COND = re.compile(r"^\s*(.+?)\s*(>=|<=|==|!=|=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")


def _col(t: dict, name: str) -> str:
    """A column by name: exact, case-insensitive, then a unique partial match."""
    want = str(name).strip()
    if want in t["data"]:
        return want
    low = want.lower()
    for c in t["columns"]:
        if c.lower() == low:
            return c
    near = [c for c in t["columns"] if low and low in c.lower()]
    if len(near) == 1:
        return near[0]
    hint = f" Did you mean one of: {', '.join(near[:8])}?" if near else ""
    raise ValueError(f"No column {name!r}.{hint} Columns: {', '.join(t['columns'][:60])}")


def _arr(t: dict, col: str):
    vals = t["data"][col]
    if not _is_num_col(vals):
        raise ValueError(f"column {col!r} is text, not numbers")
    return np.array([np.nan if v is None else v for v in vals], dtype=float)


def _mask(t: dict, where: str):
    """Rows matching conditions like "RPM > 3000 and Throttle >= 90" (columns by name, case-insensitive; joined by
    and / && / commas). Empty → every row."""
    keep = np.ones(t["rows"], dtype=bool)
    if not (where or "").strip():
        return keep
    for part in re.split(r"\s+and\s+|\s*&&\s*|\s*,\s*", where.strip(), flags=re.I):
        m = _COND.match(part)
        if not m:
            raise ValueError(f"Can't read the condition {part!r}: use e.g. RPM > 3000 and Throttle >= 90")
        v = _arr(t, _col(t, m.group(1)))
        op, x = m.group(2), float(m.group(3))
        with np.errstate(invalid="ignore"):
            keep &= {">": v > x, "<": v < x, ">=": v >= x, "<=": v <= x, "==": v == x, "=": v == x,
                     "!=": v != x}[op]
    return keep


def _downsample(x, ys: list, n: int = CHART_MAX_POINTS):
    """Evenly spaced points, first and last kept, so a long log draws quickly."""
    if len(x) <= n:
        return x, ys
    idx = np.linspace(0, len(x) - 1, n).round().astype(int)
    return x[idx], [y[idx] for y in ys]


def _r6(v) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), 6)


def data_tools(book: "VisionBook", files: dict[str, dict]) -> list[AgentTool]:
    """log_stats and log_chart over the user's attached CSV logs (data1, data2 …: {"path", "name"}). Every call goes
    to book.calcs with its arguments (re-runnable, shown under the answer); charts go to book.charts."""
    cache: dict[str, dict] = {}

    def table(name) -> tuple[str, dict]:
        name = str(name or "").strip() or (next(iter(files)) if len(files) == 1 else "")
        if name not in files:
            raise ValueError(f"No data file {name!r}. Attached: {', '.join(files) or 'none'}"
                             + (" (say which with data)" if len(files) > 1 else ""))
        if name not in cache:
            try:
                cache[name] = read_table(files[name]["path"])
            except OSError:
                raise ValueError(f"{name} ({files[name]['name']}) is no longer on this computer") from None
            except ValueError as e:
                raise ValueError(f"{name} ({files[name]['name']}) could not be read: {e}") from None
        return name, cache[name]

    def log_stats(args: dict, ctx: LoopContext) -> ToolResult:
        try:
            name, t = table(args.get("data"))
            keep = _mask(t, args.get("where") or "")
            want = args.get("columns") or []
            cols = [_col(t, c) for c in (want if isinstance(want, list) else [want])] or \
                [c for c in t["columns"] if _is_num_col(t["data"][c])][:20]
            ok = [c for c in cols if _is_num_col(t["data"][c])]
            if not ok:
                raise ValueError(f"no number columns among {', '.join(cols)}")
        except ValueError as e:
            return ToolResult(f"ERROR: {e}")
        where = str(args.get("where") or "").strip()
        lines = [f"{name} ({files[name]['name']}): {int(keep.sum()):,} of {t['rows']:,} rows"
                 + (f" where {where}" if where else "")]
        stats = {}
        for c in ok:
            v = _arr(t, c)[keep]
            v = v[np.isfinite(v)]
            if not len(v):
                lines.append(f"{c}: no values")
                continue
            p = np.percentile(v, [5, 50, 95])
            stats[c] = {"min": float(v.min()), "p5": float(p[0]), "median": float(p[1]), "mean": float(v.mean()),
                        "p95": float(p[2]), "max": float(v.max()), "n": int(len(v))}
            lines.append(f"{c}: min {_fmt(v.min())}, p5 {_fmt(p[0])}, median {_fmt(p[1])}, mean {_fmt(v.mean())}, "
                         f"p95 {_fmt(p[2])}, max {_fmt(v.max())} (n={len(v):,})")
        skipped = [c for c in cols if c not in ok]
        if skipped:
            lines.append(f"(text columns skipped: {', '.join(skipped)})")
        text = "\n".join(lines) + f"\nCite this as (data: {files[name]['name']})."
        book.add_calc("log_stats", {k: v for k, v in args.items() if v not in (None, "", [])}, text, stats)
        return ToolResult(text)

    def log_chart(args: dict, ctx: LoopContext) -> ToolResult:
        try:
            name, t = table(args.get("data"))
            keep = _mask(t, args.get("where") or "")
            xc = _col(t, args.get("x") or t["columns"][0])
            ys_in = args.get("y") or []
            ycs = [_col(t, y) for y in (ys_in if isinstance(ys_in, list) else [ys_in])][:6]
            if not ycs:
                raise ValueError("give y: the columns to draw against x")
            x = _arr(t, xc)[keep]
            ys = [_arr(t, y)[keep] for y in ycs]
        except ValueError as e:
            return ToolResult(f"ERROR: {e}")
        if args.get("sort"):
            order = np.argsort(x, kind="stable")
            x, ys = x[order], [y[order] for y in ys]
        fin = np.isfinite(x)
        x, ys = x[fin], [y[fin] for y in ys]
        if not len(x):
            return ToolResult("ERROR: no rows to draw" + (" (the condition matched none)" if args.get("where") else ""))
        xs, yd = _downsample(x, ys)
        title = str(args.get("title") or f"{', '.join(ycs)} vs {xc}")[:100]
        with book._lock:
            if len(book.charts) >= CHART_MAX:
                return ToolResult(f"ERROR: {CHART_MAX} charts is the limit for one answer.")
            book.charts.append({"title": title, "xlabel": xc, "x": [_r6(v) for v in xs],
                                "series": [{"name": n, "y": [_r6(v) for v in y]} for n, y in zip(ycs, yd)],
                                "source": files[name]["name"], "points": int(len(x))})
        book.add_calc("log_chart", {k: v for k, v in args.items() if v not in (None, "", [])},
                      f"chart: {title} ({len(x):,} rows of {files[name]['name']})")
        return ToolResult(f"Chart added to the answer: {title} ({len(x):,} rows, drawn with up to "
                          f"{CHART_MAX_POINTS} points). Say in your answer what it shows; cite (data: {files[name]['name']}).")

    data_arg = {"type": "string", "description": "data file id (data1, data2 …); can be left out with one file"}
    return [
        AgentTool("log_stats", "Statistics of the user's attached data (a CSV datalog): min, p5, median, mean, p95 and "
                  "max per column, optionally only for rows that match a condition.",
                  {"type": "object", "properties": {
                      "data": data_arg,
                      "columns": {"type": "array", "items": {"type": "string"},
                                  "description": "columns to summarise; default: every number column"},
                      "where": {"type": "string", "description": "e.g. RPM > 3000 and Throttle >= 90"}},
                   "required": []}, log_stats),
        AgentTool("log_chart", "Draw columns of the user's attached data against another (e.g. boost and target vs RPM, "
                  "or against time) as a line chart in the answer. At most 6 charts per answer.",
                  {"type": "object", "properties": {
                      "data": data_arg, "x": {"type": "string", "description": "x column (default: the first column)"},
                      "y": {"type": "array", "items": {"type": "string"}, "description": "up to 6 columns to draw"},
                      "where": {"type": "string", "description": "only rows matching, e.g. Throttle >= 90"},
                      "title": {"type": "string"},
                      "sort": {"type": "boolean", "description": "sort by x (for x = RPM rather than time)"}},
                   "required": ["y"]}, log_chart),
    ]


def enforce_image_budget(messages: list[dict], budget: int) -> None:
    """Keep the newest `budget` tool images visible (Stage 5); older ones become a placeholder line. The user's own
    photos (in user messages) always stay."""
    seen = 0
    for m in reversed(messages):
        if m.get("role") != "tool" or not m.get("images"):
            continue
        keep = max(0, budget - seen)
        if len(m["images"]) > keep:
            gone = len(m["images"]) - keep
            m["images"] = m["images"][:keep]
            m["content"] = (m.get("content") or "") + (f" [{gone} image(s) hidden: only the last {budget} stay visible; "
                                                       "call the tool again to see it]")
        seen += len(m["images"])


# ---- attachments and point-and-ask (roadmap Stage 10) ----
UPLOAD_MAX = 25 * 1024 * 1024
UPLOAD_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "application/pdf": ".pdf"}
_UPLOAD_ID = re.compile(r"^[0-9a-f]{12}\.(jpg|png|webp|pdf|csv)$")
NO_VISION_TEXT = ("None of your models can see photos. Pick a vision model (for example inkling-2-mini) for "
                  "Thorough or as the two-model check partner in Settings → Models, or use a cloud model.")
PHOTO_PROMPT = """The user attached {n} photo(s) of a car part (the first image{s}). Identify the part in the photo, then
search the manuals and match it to a manual figure. {cands}The photos are image1 onwards, in order. Compare shapes,
bolt patterns and connectors against the figures (view_figure, zoom), and ring the part with mark_part on the photo
and on the matching figure. Answer as kind "look": "value" = the part's name, one step with
the manual page that shows it, and say in "intro" how sure you are and what told you."""
SHEET_PROMPT = """The user attached a spec sheet "{name}". Its text:
<<<
{text}
>>>
Compare every value in it (torques, sizes, capacities, part numbers) against the manuals: search for each item, read
the page, and answer with kind "check": one step per value, "title" = the item, "text" = "Sheet: <value> · Manual:
<value>", "chips" = ["Match"] or ["Mismatch"] (or ["Not in the manual"]), and the page you read."""


def upload_kind(uid: str) -> str:
    return "pdf" if uid.endswith(".pdf") else "csv" if uid.endswith(".csv") else "image"


CSV_TYPES = ("text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "application/octet-stream", "")


def save_upload(chat: str, data: bytes, ctype: str, name: str = "") -> str:
    """Store an attachment under data_dir()/uploads/<chat>/; returns its id (file name). CSV logs (Stage 6) are
    recognised by type or, since Windows browsers send CSV as Excel or plain text, by a .csv name."""
    if not re.fullmatch(r"[0-9a-f]{12}", chat or ""):
        raise ValueError("unknown chat")
    ct = (ctype or "").split(";")[0].strip().lower()
    ext = UPLOAD_TYPES.get(ct)
    if ct in ("text/csv", "application/csv") or (name.lower().endswith(".csv") and ct in CSV_TYPES):
        ext = ".csv"
        if b"\x00" in data[:4096]:
            raise ValueError("That file isn't a text CSV.")
    if ext is None:
        raise ValueError("Attach a photo (JPEG, PNG, WebP), a PDF or a CSV log.")
    if not data or len(data) > UPLOAD_MAX:
        raise ValueError("Attachments must be under 25 MB.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise ValueError("That file isn't a PDF.")
    folder = data_dir() / "uploads" / chat
    folder.mkdir(parents=True, exist_ok=True)
    uid = secrets.token_hex(6) + ext
    (folder / uid).write_bytes(data)
    return uid


def upload_path(chat: str, uid: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{12}", chat or "") or not _UPLOAD_ID.match(uid or ""):
        return None
    p = data_dir() / "uploads" / chat / uid
    return p if p.is_file() else None


def spec_sheet_text(path: Path, limit: int = 8000) -> str:
    import pymupdf as fitz

    with fitz.open(path) as doc:
        text = "\n".join(p.get_text() for p in doc)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text[:limit] + ("\n[…truncated]" if len(text) > limit else "")


def describe_point(library: "Library", file: str, page: int, x: float, y: float,
                   ocr_boxes_fn: Callable | None = ocr_boxes) -> str:
    """Words for a point the user clicked on a page (UNIT_DPI coordinates): the figure it is in and the
    nearest legend number with its name, when the page has a legend."""
    k = UNIT_DPI / 72
    px, py = x / k, y / k
    where = f"at point ({round(x)}, {round(y)}) on {file} p.{page}"
    with _PageSource(library, file, page) as src:
        figs = src.figures()
        fi, fig = next(((i, f) for i, f in enumerate(figs) if f.x <= px <= f.x + f.w and f.y <= py <= f.y + f.h),
                       (None, None))
        if fig is None:
            return where + " (outside the figures, on the page text)"
        meta = page_meta(library, file, page)
        code = next((m["code"] for m in meta["figures"] if abs(m["x"] - fig.x * k) < 3 and abs(m["y"] - fig.y * k) < 3), "")
        where += f" inside figure {code}" if code else " inside a figure"
        legend = {li["n"]: li for li in meta.get("legend", [])}
        if not legend or ocr_boxes_fn is None:
            return where
        gray, png, s = src.crop(fi, fig)
        cx, cy = (px - fig.x) * s, (py - fig.y) * s
        best = None
        try:
            boxes = ocr_boxes_fn(png)
        except Exception:
            boxes = []
        for text, x0, y0, x1, y1 in boxes:
            if _DIGITS_RE.match(text) and int(text) in legend:
                d = np.hypot((x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy)
                if best is None or d < best[0]:
                    best = (d, int(text))
        if best is not None and best[0] < max(gray.shape) * 0.25:
            li = legend[best[1]]
            where += f", nearest legend item {li['n']} {li['name']}"
            if li.get("notes"):
                where += f" ({'; '.join(li['notes'][:2])})"
    return where


def point_text(library: "Library", ref: dict) -> str:
    """One line for the prompt about something the user pointed at (roadmap Stage 10, step 4)."""
    kind = ref.get("kind")
    label = str(ref.get("label") or "")[:200]
    if kind == "page":
        try:
            spot = describe_point(library, str(ref["file"]), int(ref["page"]), float(ref["x"]), float(ref["y"]))
        except Exception:
            spot = f"on {ref.get('file')} p.{ref.get('page')}"
        return f"The user pointed {spot}."
    if kind == "step":
        pg = ref.get("page") or {}
        where = f" ({pg.get('file')} p.{pg.get('page')})" if pg.get("file") else ""
        text = str(ref.get("text") or "")[:400]
        return f"The user pointed at {label}{where}: \"{text}\"." if text else f"The user pointed at {label}{where}."
    return f"The user pointed at: {label}."


# ---- web extras (roadmap Stage 11) ----
WEB_UA = "SmolAgent/0.3 (+local repair-manual assistant)"
WEB_FETCH_MAX = 300 * 1024
WEB_TIMEOUT = 10
WEB_CACHE_DAYS = 30


class _TextParser(HTMLParser):
    """Visible text of an HTML page (scripts, styles and navigation dropped)."""
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg", "form"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in ("p", "br", "li", "div", "h1", "h2", "h3", "tr"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.out.append(data.strip() + " ")

    def text(self) -> str:
        return re.sub(r"\n\s*\n+", "\n", "".join(self.out)).strip()


class _DdgParser(HTMLParser):
    """Results of DuckDuckGo's HTML endpoint: title, link (unwrapped from /l/?uddg=) and snippet."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[dict] = []
        self.field: str | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "a" and "result__a" in cls:
            from urllib.parse import parse_qs as _pq, unquote, urlparse as _up

            href = a.get("href") or ""
            q = _pq(_up(href).query)
            url = unquote(q["uddg"][0]) if "uddg" in q else href
            if url.startswith("//"):
                url = "https:" + url
            self.results.append({"title": "", "url": url, "snippet": ""})
            self.field = "title"
        elif "result__snippet" in cls and self.results:
            self.field = "snippet"

    def handle_endtag(self, tag):
        if tag in ("a", "td", "div"):
            self.field = None

    def handle_data(self, data):
        if self.field and self.results:
            self.results[-1][self.field] += data


class WebSearch:
    """Pluggable web search (Decision 17): DuckDuckGo without a key, Brave Search with one."""

    def __init__(self, brave_key: str | None = None, get: Callable = requests.get):
        self.brave_key, self.get = brave_key, get
        self.name = "Brave Search" if brave_key else "DuckDuckGo"
        self._robots: dict[str, object] = {}

    def search(self, query: str, n: int = 5) -> list[dict]:
        if self.brave_key:
            r = self.get("https://api.search.brave.com/res/v1/web/search", params={"q": query, "count": n},
                         headers={"X-Subscription-Token": self.brave_key, "Accept": "application/json",
                                  "User-Agent": WEB_UA}, timeout=WEB_TIMEOUT)
            r.raise_for_status()
            items = (r.json().get("web") or {}).get("results") or []
            out = [{"title": i.get("title", ""), "url": i.get("url", ""), "snippet": i.get("description", "")} for i in items]
        else:
            r = self.get("https://html.duckduckgo.com/html/", params={"q": query},
                         headers={"User-Agent": _BROWSER_UA}, timeout=WEB_TIMEOUT)
            r.raise_for_status()
            p = _DdgParser()
            p.feed(r.text)
            out = p.results
        clean = []
        for i in out:
            u = i.get("url", "")
            if u.startswith(("http://", "https://")) and "duckduckgo.com/y.js" not in u and u not in {c["url"] for c in clean}:
                clean.append({"title": re.sub(r"<[^>]+>", "", i["title"]).strip()[:160], "url": u,
                              "snippet": re.sub(r"<[^>]+>", "", i["snippet"]).strip()[:400]})
        return clean[:n]

    @staticmethod
    def _is_public_url(url: str, resolve_dns: bool = False) -> bool:
        """Allow only http(s) URLs targeting public hosts (blocks file://, loopback, private, link-local SSRF)."""
        import ipaddress
        import socket
        from urllib.parse import urlparse as _up

        u = _up(str(url or "").strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        host = u.hostname.rstrip(".").lower()
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            return False
        try:
            ip = ipaddress.ip_address(host)
            return ip.is_global
        except ValueError:
            pass
        if resolve_dns:
            try:
                infos = socket.getaddrinfo(host, u.port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)
            except OSError:
                return False
            for info in infos:
                try:
                    if not ipaddress.ip_address(info[4][0]).is_global:
                        return False
                except ValueError:
                    return False
        return True

    def allowed(self, url: str) -> bool:
        """robots.txt for our user agent (unknown or unreachable robots.txt = allowed, like most crawlers)."""
        from urllib.parse import urlparse as _up
        from urllib.robotparser import RobotFileParser

        if not self._is_public_url(url, resolve_dns=(self.get is requests.get)):
            return False
        u = _up(url)
        host = f"{u.scheme}://{u.netloc}"
        rp = self._robots.get(host)
        if rp is None:
            rp = RobotFileParser()
            try:
                kw = {"headers": {"User-Agent": WEB_UA}, "timeout": 5}
                if self.get is requests.get:
                    kw["allow_redirects"] = False
                r = self.get(host + "/robots.txt", **kw)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self._robots[host] = rp
        return rp.can_fetch(WEB_UA, url)

    def fetch(self, url: str) -> str:
        """Visible text of a page, at most WEB_FETCH_MAX bytes read; '' when blocked or robots.txt says no."""
        if not self._is_public_url(url, resolve_dns=(self.get is requests.get)):
            return ""
        if not self.allowed(url):
            return ""
        kw = {"headers": {"User-Agent": WEB_UA}, "timeout": WEB_TIMEOUT, "stream": True}
        if self.get is requests.get:
            kw["allow_redirects"] = False
        r = self.get(url, **kw)
        if 300 <= getattr(r, "status_code", 200) < 400:
            return ""
        r.raise_for_status()
        if "html" not in (r.headers.get("Content-Type") or "text/html"):
            return ""
        raw = b""
        for chunk in r.iter_content(16384):
            raw += chunk
            if len(raw) >= WEB_FETCH_MAX:
                break
        p = _TextParser()
        p.feed(raw[:WEB_FETCH_MAX].decode(r.encoding or "utf-8", errors="replace"))
        return p.text()


WEB_EXTRACT_PROMPT = """You help someone doing this car repair job: {job}
The steps (from the workshop manual):
{steps}
Below are web pages found for the job. Pick useful, practical items for the steps:
- "tips": hands-on tips from DIY guides or parts suppliers;
- "experiences": what owners report from doing the job themselves (forum posts, first-hand accounts).
Write each item in your own words, at most 2 sentences. Never copy torque or size values that differ from the
manual. Skip anything you are not sure about. Reply with JSON only:
{{"tips": [{{"step": <step number>, "text": "...", "source": <source number>}}],
  "experiences": [{{"step": <step number>, "text": "...", "source": <source number>}}]}}
Sources:
{sources}"""


def car_name(library: "Library", sources: list[dict]) -> str:
    """The car the manuals are for, from a cited page's running header (e.g. "Passat CC 2009")."""
    for ref in sources[:3]:
        try:
            text = library.page_text(ref["file"], ref["page"])[0]
        except KeyError:
            continue
        for line in text.splitlines()[:6]:
            m = re.search(r"([A-Z][\w-]*(?: [A-Z][\w-]*)? (?:19|20)\d\d)\b", line.replace("►", " "))
            if m:
                name = m.group(1).strip()
                brand = "VW " if re.search(r"volkswagen|\bvw\b|passat|golf|jetta|tiguan|\bcc\b", text, re.I) and "VW" not in name else ""
                return (brand + name).strip()
    return ""


def _sentences(t: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", t.strip())
    return " ".join(parts[:n]).strip()


def web_extras(data: dict, car: str, tips: bool, exp: bool, search: WebSearch, ask: Callable[[str], str],
               cache_dir: Path | None = None, now: Callable[[], float] = time.time) -> dict | None:
    """Community tips and owner experiences for a how-to answer (roadmap Stage 11). Only the car and the
    job title go to the search engine; never manual text or files. Returns {"tips": {step: [[text, title,
    url]]}, "exp": {…}, "engine"} or None when both switches are off or the answer has no steps."""
    if not (tips or exp) or not data.get("steps"):
        return None
    job = str(data.get("title") or "").strip()
    key = hashlib.sha256(json.dumps([car.lower(), job.lower(), tips, exp, search.name]).encode()).hexdigest()[:16]
    path = (cache_dir / f"{key}.json") if cache_dir else None
    if path and path.exists() and now() - path.stat().st_mtime < WEB_CACHE_DAYS * 86400:
        with contextlib.suppress(OSError, json.JSONDecodeError):
            return json.loads(path.read_text("utf-8"))
    queries = ([f"{car} {job} tips"] if tips else []) + ([f"{car} {job} forum experience"] if exp else [])
    found: list[dict] = []
    for q in queries:
        for hit in search.search(q.strip(), 5):
            if hit["url"] not in {f["url"] for f in found}:
                found.append(hit)
    pages = []
    for hit in found[:6]:
        try:
            text = search.fetch(hit["url"])
        except requests.RequestException:
            text = ""
        body = (text or hit["snippet"])[:3000]
        if body:
            pages.append({**hit, "body": body})
    out = {"tips": {}, "exp": {}, "engine": search.name}
    if pages:
        steps = "\n".join(f"{i}. {s.get('title', '')}: {s.get('text', '')}" for i, s in enumerate(data["steps"], 1))
        srcs = "\n".join(f"[{i}] {p['title']} ({p['url']})\n{p['body']}" for i, p in enumerate(pages, 1))
        reply = _json_blob(ask(WEB_EXTRACT_PROMPT.format(job=job, steps=steps, sources=srcs))) or {}
        for field, key2, on in (("tips", "tips", tips), ("experiences", "exp", exp)):
            for item in (reply.get(field) or [])[:12] if on else []:
                if not isinstance(item, dict):
                    continue
                n, src, text = item.get("step"), item.get("source"), _sentences(str(item.get("text") or ""))
                if not (isinstance(n, int) and 1 <= n <= len(data["steps"]) and isinstance(src, int)
                        and 1 <= src <= len(pages) and len(text) > 15):
                    continue
                manual = _values(_step_blob(data["steps"][n - 1]))
                said = _values(text)
                if any(u in manual and said[u] - manual[u] for u in said):
                    continue  # contradicts the manual's value: dropped
                p = pages[src - 1]
                out[key2].setdefault(str(n), []).append([text, p["title"] or p["url"], p["url"]])
    if path:
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out), "utf-8")
    return out


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", v))


def _tagged(name: str) -> str:
    """Ollama always reports tagged names: a bare role model "qwen3" is "qwen3:latest" on the wire."""
    return name if ":" in name else f"{name}:latest"


def _one_line(e: BaseException) -> str:
    msg = " ".join(str(e).split())
    return (msg or type(e).__name__)[:300]


# ---- two-model check helpers (roadmap Stage 9) ----
_VALUE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(Nm|N·m|mm|bar|psi|ml|l|°C|V|A|kW|%)(?![A-Za-z])")


def _values(text: str) -> dict[str, set[str]]:
    """{unit: {numbers}} found in a text: '30 Nm' -> {'Nm': {'30'}}."""
    out: dict[str, set[str]] = {}
    for n, unit in _VALUE_RE.findall(text or ""):
        out.setdefault(unit.replace("N·m", "Nm"), set()).add(n.replace(",", "."))
    return out


def _step_blob(s: dict) -> str:
    return " ".join([s.get("text", ""), *s.get("chips", []), *(t for _, t in s.get("detail", []))])


def _similar(a: dict, b: dict) -> float:
    ta, tb = set(_tokens(a.get("title", "") + " " + a.get("part", ""))), set(_tokens(b.get("title", "") + " " + b.get("part", "")))
    score = len(ta & tb) / max(1, len(ta | tb))
    if a.get("page") and a.get("page") == b.get("page"):
        score += 0.5
    return score


def diff_answers(da: dict, db: dict) -> list[dict]:
    """Differences worth a debate: the same step (matched by page + title) or the look-up value with
    different numbers for the same unit. Each: {kind, step, what, a: {show, page, raw}, b: {…}}."""
    out = []
    if da.get("kind") == "look" and db.get("kind") == "look":
        va, vb = str(da.get("value", "")).strip(), str(db.get("value", "")).strip()
        va_vals = _values(va)
        if va and vb and va_vals and va_vals != _values(vb):
            pa = (da.get("steps") or [{}])[0].get("page")
            pb = (db.get("steps") or [{}])[0].get("page")
            out.append({"kind": "value", "step": 1, "what": "value", "a": {"show": va, "page": pa, "raw": {}},
                        "b": {"show": vb, "page": pb, "raw": {}}})
    used: set[int] = set()
    for i, sa in enumerate(da.get("steps", []), 1):
        best = max(((j, _similar(sa, sb)) for j, sb in enumerate(db.get("steps", []), 1) if j not in used),
                   key=lambda t: t[1], default=(None, 0))
        if best[0] is None or best[1] < 0.3:
            continue
        used.add(best[0])
        sb = db["steps"][best[0] - 1]
        xa, xb = _values(_step_blob(sa)), _values(_step_blob(sb))
        for unit in sorted(set(xa) & set(xb)):
            if xa[unit] != xb[unit]:
                show = lambda v: " / ".join(f"{n} {unit}" for n in sorted(v))  # noqa: E731
                out.append({"kind": "step", "step": i, "what": f"{sa.get('title', '')}: {unit}",
                            "a": {"show": show(xa[unit]), "page": sa.get("page"), "raw": sa, "nums": xa[unit], "unit": unit},
                            "b": {"show": show(xb[unit]), "page": sb.get("page"), "raw": sb, "nums": xb[unit], "unit": unit}})
                break
    return out


def _norm_ws(t: str) -> str:
    return re.sub(r"[\s­‐-]+", " ", t or "").strip().lower()


def _quoted(quote: str, page: str) -> bool:
    q = _norm_ws(quote)
    return len(q) >= 6 and q in _norm_ws(page)


def vote_supported(reply: dict, d: dict, texts: dict) -> bool:
    """A vote counts when it quotes a cited page and the quote contains the chosen version's number."""
    keep = reply.get("keep")
    if keep not in (1, 2):
        return False
    quote = str(reply.get("quote") or "")
    side = d["a"] if keep == 1 else d["b"]
    if not any(_quoted(quote, t) for t in texts.values()):
        return False
    nums = side.get("nums") or set(_values(side["show"]).get(next(iter(_values(side["show"])), ""), set()))
    got = {n for vals in _values(quote).values() for n in vals} | set(re.findall(r"\d+(?:[.,]\d+)?", quote))
    return bool(nums) and nums <= {n.replace(",", ".") for n in got}


DEBATE_PROMPT = """Two assistants answered this repair question from the same workshop manual and disagree.
Question: {question}
Point of disagreement: {what}
Version 1: {a} (cites {pa})
Version 2: {b} (cites {pb})
Manual pages they cited:
{pages}
{history}
Decide which version the manual supports. Reply with JSON only:
{{"keep": 1 or 2, "quote": "the exact words copied from one of the pages above that give the value", "page": <page number>}}
Copy the quote exactly; a version without a matching quote is rejected."""


def debate_prompt(question: str, d: dict, texts: dict, history: list[str]) -> str:
    cite = lambda r: f"{r['file']} p.{r['page']}" if r else "no page"  # noqa: E731
    pages = "\n".join(f"--- {f} p.{p} ---\n{t[:3000]}" for (f, p), t in texts.items()) or "(no page text)"
    hist = ("Earlier replies:\n" + "\n".join(history[-4:])) if history else ""
    return DEBATE_PROMPT.format(question=question[:500], what=d["what"], a=d["a"]["show"], b=d["b"]["show"],
                                pa=cite(d["a"].get("page")), pb=cite(d["b"].get("page")), pages=pages, history=hist)


REVIEW_PROMPT = """Check this answer to a repair question against the manual pages it cites.
Question: {question}
Answer steps:
{steps}
Manual pages:
{pages}
For every number, size or part name that the cited page contradicts, give a correction. Reply with JSON only:
{{"corrections": [{{"step": <step number>, "old": "text as written in the step", "new": "corrected text",
"quote": "exact words copied from the page that prove it"}}]}}
Reply {{"corrections": []}} when everything matches the pages."""


def review_prompt(question: str, data: dict, texts: dict) -> str:
    steps = "\n".join(f"{i}. {s.get('title', '')}: {_step_blob(s)} "
                      f"({s['page']['file']} p.{s['page']['page']})" if s.get("page") else f"{i}. {s.get('title', '')}: {_step_blob(s)}"
                      for i, s in enumerate(data.get("steps", []), 1))
    pages = "\n".join(f"--- {f} p.{p} ---\n{t[:3000]}" for (f, p), t in texts.items()) or "(no page text)"
    return REVIEW_PROMPT.format(question=question[:500], steps=steps, pages=pages)


def _model_text(m: "ChatModel", prompt: str) -> str:
    """One plain (no tools) request to a model: the reply's text."""
    return m.complete(prompt, think=None)


CTX_SUMMARISE_AT = 0.85
SUMMARY_PROMPT = """Summarise this repair chat so far in at most 8 short lines: the car, the jobs asked about, the
answers given (with page numbers and values), and anything the user said about their car. Plain text only.
{turns}"""


class ChatSession:
    """One conversation: the real message list (Stage 2 step 8: tool results compacted after each turn, thinking
    never kept) for the main model, and one for the second model of a two-model check."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.messages_b: list[dict] = []
        self.model: "ChatModel | None" = None
        self.structured = False
        self.ctx_used = 0  # prompt + reply tokens of the last model call (roadmap Stage 12)
        self.history: list[tuple[str, str]] = []  # (question, answer summary) per turn, for summarising
        self.summary = ""  # earlier turns, summarised when the context filled up
        self.stop = threading.Event()  # Stop (Stage 3): ends the current answer's loop
        self.header = ""  # who answered last (Keep going continues with the same model)
        self.summarising = False  # older turns are being summarised in the background
        self.data_files: dict[str, dict] = {}  # Stage 6: CSV logs attached in this chat (data1 …), kept for follow-ups


SUMMARY_AT = 0.7  # summarise the oldest turns past this share of the context (Stage 4.6)
SUMMARY_KEEP_TURNS = 3  # the last questions always stay word for word
HISTORY_SUMMARY_PROMPT = """Summarise this earlier part of a car-repair conversation for the assistant to keep
working with. Keep every value with its unit and page (File.pdf, p.N), the car and engine, what was decided and what
is still open. Plain short lines, no preamble.

{turns}"""
KEEP_GOING_PROMPT = ("Keep going: you have a fresh tool budget. Carry on from where you stopped, check what was "
                     "left to check, then give the complete answer.")
KEEP_GOING_LABEL = "Keep going"


def stopped_answer(answer: str, counts: dict[str, int], read: set) -> dict:
    """The answer dict for an answer cut short by Stop: what was written so far, marked stopped. Half-written
    step-card JSON is not shown raw."""
    text = (answer or "").strip()
    blob = _json_blob(text)
    if blob is not None and (blob.get("steps") or blob.get("kind")):
        data = parse_answer(text, counts, read)
    elif text.startswith(("{", "```")):
        data = parse_answer("Stopped while the model was writing the step cards.", counts, read)
    else:
        data = parse_answer(text or "Stopped before the model wrote an answer.", counts, read)
    data["stopped"] = True
    return data


def _live_stats(info: dict, model: "ChatModel") -> dict:
    """Footer numbers for an answer (Stage 3): model, tokens/s over generation, first token, tool calls, load."""
    st = info.get("stats") or {}
    gen_s, gen_tok = info.get("gen_s") or 0.0, info.get("gen_tokens") or 0
    return {"model": model.model, "provider": model.provider, "adapter": st.get("adapter"),
            "requests": st.get("requests"), "tool_calls": info.get("calls", st.get("tool_calls")),
            "tokens_in": st.get("tokens_in"), "tokens_out": st.get("tokens_out"),
            "ttft_s": _round(info.get("ttft_s"), 2), "loop_s": _round(info.get("seconds"), 1),
            "tps": round(gen_tok / gen_s, 1) if gen_tok and gen_s > 0 else None,
            "load_s": _round(info.get("load_s"), 1)}


def _round(v, n: int):
    return round(v, n) if isinstance(v, (int, float)) else None


LOOP_BUDGET_LOCAL = 25  # D3 defaults until the model panels (Stage 10) carry the sliders
LOOP_BUDGET_CLOUD = 50


def loop_budget(model: "ChatModel", s: "Settings | None" = None) -> "Budget":
    """D3 for one answer: the model's default tool budget, or the owner's from Settings → Chat (until the model
    panels of Stage 10 carry a slider each)."""
    calls: int | None = LOOP_BUDGET_LOCAL if model.provider == "local" else LOOP_BUDGET_CLOUD
    secs = None
    if s is not None:
        if s.chat_max_tools >= 101:
            calls = None
        elif s.chat_max_tools > 0:
            calls = s.chat_max_tools
        secs = s.chat_max_minutes * 60.0 if s.chat_max_minutes else None
    return Budget(max_tool_calls=calls, max_seconds=secs,
                  max_images=s.chat_image_budget if s is not None else IMAGE_BUDGET_DEFAULT)


def _jpeg_bytes(im) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=88)
    return buf.getvalue()


class Core:
    """The only thing the UI talks to. Construction never starts the engine or touches the network."""

    def __init__(self, home: Path | None = None, model: "ChatModel | None" = None, engine: "Engine | None" = None,
                 detect: Callable[[], list[GpuInfo]] = detect_gpus,
                 models_by_role: dict[str, "ChatModel"] | None = None):
        self.home = Path(home) if home is not None else data_dir()
        self.settings = load_settings()
        self.library_notice = ""  # why the library folder in Settings couldn't be used (shown on the Library screen)
        self.library = self._open_library(Embedder())  # Embedder loads its model on first use
        self.engine = engine or Engine(self.home, self.settings)
        self._detect = detect  # test seam; only called from start_engine
        self._gpus: list[GpuInfo] = []
        self.gpu_notices: list[str] = []  # one-time GPU notices (detection), kept for the session
        self.load_notices: list[str] = []  # fit / load notices: each preload replaces them
        # (base url, tagged model) -> "engine" | "ollama": models this session pinned (keep_alive -1)
        self._pinned: dict[tuple[str, str], str] = {}
        self.preload_thread: threading.Thread | None = None  # the last background preload (tests join it)
        self.unload_thread: threading.Thread | None = None  # the last background unload (tests join it)
        # test seam, kept across set_settings(): `model` stands in for both roles, models_by_role per role
        self._injected: dict[str, "ChatModel"] = {r: model for r in ROLES} if model is not None else {}
        self._injected.update(models_by_role or {})
        self._role_models: dict[str, tuple[tuple, "ChatModel"]] = {}  # role -> (cache key, model)
        self._caps: dict[str, list[str]] = {}  # model name -> /api/show capabilities (successes only)
        self.load_times: dict[str, float] = {}  # role -> seconds its last load took
        self.both_fit: bool | None = None  # None = unknown (before a preload, or after settings changed)
        self._gen = 0  # bumped when a setting that affects model residency changes
        self._safety_gen = -1  # the generation whose ask-time safety-net preload already ran
        self._slots_lock = threading.RLock()  # serialises preload, the ask-time ensure/load and unloads
        self.loading_text: str | None = None  # banner text while a preload or swap runs
        self.loading_since: float | None = None  # time.monotonic() when the current load started
        self._lock = threading.RLock()
        self._job_lock = threading.Lock()
        self._engine_job: str | None = None  # "installing" | "updating" | "starting" while one runs
        self._install_text: str | None = None  # banner text while an engine download/install runs

    # ---- the knowledge store ----
    def _open_library(self, embedder: Embedder) -> Library:
        s = self.settings
        video = Path(s.video_folder) if s.video_folder else None
        if s.library_folder:
            try:
                return Library(self.home, embedder, folder=Path(s.library_folder), video_folder=video,
                               **self._parser_kw())
            except (StoreLocationError, OSError, sqlite3.Error) as e:
                self.library_notice = (f"Couldn't open the library at {s.library_folder} ({_one_line(e)}); "
                                       "using the default folder.")
                TELEMETRY.app("library", self.library_notice, lvl="warning")
        return Library(self.home, embedder, video_folder=video, **self._parser_kw())

    def _parser_kw(self) -> dict:
        return {"parser_mode": self.settings.parser_mode, "docling_ocr": self.settings.docling_ocr}

    def library_info(self) -> dict:
        """The store's folder, database size and what it holds (Library screen)."""
        lib = self.library
        with lib._lock:
            q = lambda sql: lib._db.execute(sql).fetchone()[0]  # noqa: E731
            counts = {t: q(f"SELECT COUNT(*) FROM {t}") for t in ("figures", "specs", "steps", "tables_", "media")}
        size = sum(p.stat().st_size for p in lib.store_dir.glob(STORE_FILE + "*") if p.is_file())
        return {"folder": str(lib.store_dir), "default": not self.settings.library_folder,
                "db_mb": round(size / 1e6, 1), "vector_index": lib.vec, "notice": self.library_notice,
                **{("tables" if k == "tables_" else k): v for k, v in counts.items()}}

    # ---- the diagnostic pack (store P2): checked at start-up and on Check now ----
    def pack_status(self) -> dict:
        """The linked pack: what's imported (version, counts) and the last check's state."""
        st = dict(getattr(self, "_pack_state", {}) or {})
        lib = self.library
        with lib._lock:
            r = lib._db.execute("SELECT key, title, sha256, indexed_at, meta_json FROM sources WHERE kind='diag_pack' "
                                "ORDER BY indexed_at DESC LIMIT 1").fetchone()
        if r:
            meta = json.loads(r[4] or "{}").get("meta", {})
            st["imported"] = {"source": r[0], "title": r[1], "version": meta.get("version"), "sha256": r[2],
                              "when": r[3], "counts": meta.get("counts", {})}
        s = self.settings
        st.update(kind=s.pack_source_kind, where=s.pack_source, token_saved=bool(pack_token()))
        return st

    def check_pack(self, get: Callable | None = None) -> dict:
        """Check the linked source; download and import only when the pack changed. Never raises: the outcome is in
        the returned (and remembered) state. A bad or unreachable pack leaves the imported data as it was."""
        s = self.settings
        lock = self.__dict__.setdefault("_pack_lock", threading.Lock())
        if not lock.acquire(blocking=False):
            return {**self.pack_status(), "state": "busy"}
        t0 = time.perf_counter()
        try:
            self._pack_state = {"state": "checking", "checked_at": datetime.now(timezone.utc).isoformat()}
            src = PackSource(s.pack_source_kind, s.pack_source, pack_token() if s.pack_source_kind == "github" else None,
                             get=get)
            have = (self.pack_status().get("imported") or {}).get("sha256")
            chk = src.check(have)
            if not chk.changed:
                self._pack_state = {"state": "current", "version": chk.version,
                                    "checked_at": self._pack_state["checked_at"]}
            else:
                self._pack_state = {**self._pack_state, "state": "importing", "version": chk.version}
                raw = src.fetch(chk)
                got = import_pack(self.library, raw, chk.meta, origin=chk.url if s.pack_source_kind != "github"
                                  else f"github:{s.pack_source}")
                self._pack_state = {"state": "imported", "version": got["version"], "chunks": got["chunks"],
                                    "checked_at": self._pack_state["checked_at"],
                                    "seconds": round(time.perf_counter() - t0, 1)}
                TELEMETRY.app("library", f"Imported diagnostic pack {got['version']} in "
                              f"{time.perf_counter() - t0:.0f} s", version=got["version"], counts=got["counts"])
        except (PackError, OSError, ValueError, sqlite3.Error) as e:
            self._pack_state = {"state": "error", "error": str(e) if isinstance(e, PackError) else _one_line(e),
                                "checked_at": datetime.now(timezone.utc).isoformat()}
            TELEMETRY.app("library", f"Diagnostic pack check failed: {self._pack_state['error']}", lvl="warning")
        finally:
            lock.release()
        return self.pack_status()

    def start_pack_check(self) -> None:
        if self.settings.pack_source_kind and self.settings.pack_source:
            threading.Thread(target=self.check_pack, name="pack-check", daemon=True).start()

    def backup_library(self, folder: str) -> dict:
        if not str(folder or "").strip():
            raise ValueError("Choose a folder for the backup.")
        t0 = time.perf_counter()
        r = self.library.backup(Path(folder).expanduser())
        TELEMETRY.app("library", f"Backed up the library to {r['folder']} in {time.perf_counter() - t0:.1f} s", **r)
        return r

    def move_library(self, folder: str) -> dict:
        """Move the store (database + media) to `folder`, or, when `folder` already holds a library (a backup),
        switch to it. The old copy is deleted only after the new one opened with the same contents."""
        if not str(folder or "").strip():
            raise ValueError("Choose a folder for the library.")
        new = Path(folder).expanduser()
        check_store_location(new)
        old = self.library
        if new.resolve() == old.store_dir.resolve():
            return {"folder": str(new), "moved": False, "switched": False}
        if not old._index_lock.acquire(timeout=0.5):
            raise ValueError("Indexing is running. Move the library when it has finished.")
        moved = False
        video = Path(self.settings.video_folder) if self.settings.video_folder else None
        try:
            if (new / STORE_FILE).exists():
                lib = Library(self.home, old.embedder, folder=new, video_folder=video, **self._parser_kw())
            else:
                before = old.stats()
                old.backup(new)
                lib = Library(self.home, old.embedder, folder=new, video_folder=video, **self._parser_kw())
                after = lib.stats()
                if {k: after[k] for k in ("files", "pages", "chunks")} != {k: before[k] for k in ("files", "pages", "chunks")}:
                    lib.close()
                    shutil.rmtree(new / "media", ignore_errors=True)
                    for p in new.glob(STORE_FILE + "*"):
                        p.unlink(missing_ok=True)
                    raise ValueError("The copy didn't match the library; nothing was moved.")
                moved = True
            self.library = lib
            old_dir, old_media = old.store_dir, old.media.roots["local"]
            old.close()
        finally:
            old._index_lock.release()
        self.update_settings(lambda st: replace(st, library_folder=str(new)))
        self.library_notice = ""
        TELEMETRY.app("library", f"{'Moved the library to' if moved else 'Now using the library in'} {new}",
                      folder=str(new), moved=moved)
        if moved:  # the new copy is in use: remove the old one
            for p in old_dir.glob(STORE_FILE + "*"):
                with contextlib.suppress(OSError):
                    p.unlink()
            if old_media.resolve() != (new / "media").resolve():
                shutil.rmtree(old_media, ignore_errors=True)
        return {"folder": str(new), "moved": moved, "switched": not moved}

    # ---- settings ----
    def get_settings(self) -> Settings:
        return replace(self.settings)  # a copy: callers edit it, then hand it back to set_settings()

    def set_settings(self, s: Settings) -> None:
        """Save and apply settings. Leaving the built-in engine stops it; models this session pinned that
        are no longer a role model on the current backend are unloaded in the background (best effort)."""
        stale = False
        try:
            with self._lock:
                old = self.settings
                s = replace(s)
                save_settings(s)
                self.settings = s
                self.engine.settings = s
                self.library.parser_mode, self.library.docling_ocr = s.parser_mode, s.docling_ocr
                self._role_models.clear()
                changed = {f.name: [getattr(old, f.name), getattr(s, f.name)] for f in fields(Settings)
                           if getattr(old, f.name) != getattr(s, f.name)}
                if changed:
                    TELEMETRY.app("settings", "Settings changed: " + ", ".join(changed), changes=changed)
                    if any(k.startswith("log") for k in changed):
                        TELEMETRY.configure(s)
                if self._residency_changed(old, s):
                    self._gen += 1
                    self.both_fit = None
                keys = ("engine_port", "engine_models_dir", "gpus", "cpu_only", "kv_cache")
                leaving = old.provider == "engine" and s.provider != "engine"
                restart = (not leaving and any(getattr(s, k) != getattr(old, k) for k in keys)
                           and self.engine.running())
                if leaving or restart:
                    self._forget_engine_pins()  # the engine takes its pinned models down with it
                stale = bool(self._stale_pins())
                if leaving:
                    self.engine.stop()
                elif restart:
                    self.engine.gpu_visible = resolve_gpus(s, self._gpus).visible  # cached detection
                    self.engine.stop()
                    self.engine.start()
        finally:  # an engine restart error still leaves the stale unloads to do
            if stale:
                self.unload_thread = threading.Thread(target=self._unload_stale, name="unload-stale",
                                                      daemon=True)
                self.unload_thread.start()

    def update_settings(self, edit: Callable[[Settings], Settings | None]) -> tuple[Settings, Settings]:
        """Read-modify-write of the settings under the settings lock, so a concurrent writer (GPU
        detection at engine start) is never overwritten with stale values. Returns (old, new)."""
        with self._lock:
            old = self.get_settings()
            new = self.get_settings()
            new = edit(new) or new
            self.set_settings(new)
            return old, self.get_settings()

    @staticmethod
    def _residency_changed(old: Settings, new: Settings) -> bool:
        keys = ("provider", "ollama_url", "num_ctx", "swapping", "gpus", "cpu_only", "kv_cache")
        roles = tuple(f"{r}_{f}" for r in ROLES for f in ("provider", "model", "think"))
        return any(getattr(old, k) != getattr(new, k) for k in keys + roles)

    # ---- engine lifecycle ----
    @contextlib.contextmanager
    def _engine_op(self, job: str) -> Iterator[None]:
        """Single-flight guard for install / update / start: a second job raises ENGINE_BUSY_TEXT."""
        with self._job_lock:
            if self._engine_job is not None:
                raise EngineError(ENGINE_BUSY_TEXT.format(job=self._engine_job))
            self._engine_job = job
        try:
            yield
        finally:
            with self._job_lock:
                self._engine_job = None

    def engine_job(self) -> str | None:
        """The engine job running now ("installing", "updating", "starting"), else None."""
        return self._engine_job

    def _install(self, version: str, progress: Callable[[str, int, int], None] | None,
                 phase: Callable[[str], None] | None) -> None:
        """engine.install() with its progress and phases mirrored into the status banner. (_install_text
        is a plain attribute, not under _lock: set_settings() holds _lock while it waits on the engine.)"""
        def rec(name: str, done: int, total: int) -> None:
            pct = min(100, int(done * 100 / total)) if total else 0
            self._install_text = f"Downloading the engine… ({pct}%)"
            if progress:
                progress(name, done, total)

        def rec_phase(text: str) -> None:
            self._install_text = text
            if phase:
                phase(text)

        self._install_text = "Downloading the engine… (0%)"
        TELEMETRY.app("engine", f"Installing engine {version}")
        t0 = time.perf_counter()
        try:
            self.engine.install(version, rec, phase=rec_phase)
        except Exception as e:
            TELEMETRY.error("engine", f"Engine install failed: {_one_line(e)}", e, version=version)
            raise
        finally:
            self._install_text = None
        TELEMETRY.app("engine", f"Engine {version} installed in {time.perf_counter() - t0:.0f} s")

    def install_engine(self, progress: Callable[[str, int, int], None] | None = None,
                       phase: Callable[[str], None] | None = None) -> str:
        """Install the tested engine unless an engine is already installed. Returns the installed version."""
        with self._engine_op("installing"):
            if self.engine.is_installed():
                return self.engine.installed_version() or ENGINE_PINNED
            self._install(ENGINE_PINNED, progress, phase)
            return ENGINE_PINNED

    def update_engine(self, progress: Callable[[str, int, int], None] | None = None,
                      phase: Callable[[str], None] | None = None) -> str:
        with self._engine_op("updating"):
            latest = self.engine.latest_version()
            installed = self.engine.installed_version()
            if installed and _version_key(latest) <= _version_key(installed):
                return installed
            was_running = self.engine.running()
            self._forget_engine_pins()
            self.engine.stop()
            try:
                self._install(latest, progress, phase)
            except BaseException:
                if was_running:  # back to the old version; the install error is the one to report
                    with contextlib.suppress(EngineError):
                        self.engine.start()
                raise
            self.engine.start()
        with self._lock:
            self._role_models.clear()
        return latest

    def gpus(self) -> list[GpuInfo]:
        """The GPUs found by the last detection (empty before the engine first starts)."""
        return list(self._gpus)

    def _apply_gpus(self) -> None:
        """Detect GPUs, resolve which the engine may use, apply first-run role defaults, tell the engine."""
        detected = self._detect()
        with self._lock:
            self._gpus = detected
            choice = resolve_gpus(self.settings, detected)
            s = choice.settings
            if not s.roles_set:
                vis = set((choice.visible or "").split(","))
                gb = sum(g.vram_mb for g in detected if g.uuid in vis) / 1024
                pid = default_preset(gb)
                if pid:
                    s = apply_html_preset(s, pid)
                else:
                    s.thorough_model, s.quick_model = default_roles(gb)
                s.roles_set = True
            if s != self.settings:
                if self._residency_changed(self.settings, s):
                    self._gen += 1
                    self.both_fit = None
                save_settings(s)
                self.settings = s
                self.engine.settings = s
                self._role_models.clear()
            self.engine.gpu_visible = choice.visible
            self.gpu_notices = self.gpu_notices + [n for n in choice.notices if n not in self.gpu_notices]

    def start_engine(self) -> str:
        t0 = time.perf_counter()
        try:
            with self._engine_op("starting"):
                self._apply_gpus()
                url = self.engine.start()
        except Exception as e:
            TELEMETRY.error("engine", f"Engine start failed: {_one_line(e)}", e)
            raise
        TELEMETRY.app("engine", f"Engine started in {time.perf_counter() - t0:.1f} s", url=url,
                      version=self.engine.installed_version(), gpus_visible=self.engine.gpu_visible,
                      gpus=[{"name": g.name, "vram_gb": round(g.vram_mb / 1024, 1)} for g in self._gpus])
        with self._lock:
            self._role_models.clear()
        return url

    @property
    def notices(self) -> list[str]:
        """What the status banner shows below the status line: GPU notices, then the current load notices."""
        return [*self.gpu_notices, *self.load_notices]

    def shutdown(self) -> None:
        """Unload, from an external Ollama, the role models and every model this session pinned there
        (best effort, 2 s limits); stop our engine (it takes its models down with it); close the library."""
        s = self.settings
        with self._lock:
            by_base: dict[str, set[str]] = {}
            for (base, model), kind in self._pinned.items():
                if kind != "engine":
                    by_base.setdefault(base, set()).add(model)
            if s.provider == "ollama":
                by_base.setdefault(s.ollama_url.rstrip("/"), set()).update(self._local_role_models())
        for base, names in by_base.items():
            self._unload_models(base, names)
        self.engine.stop()
        self.library.close()

    # ---- pinned models (keep_alive -1) ----
    def _pin(self, base: str, model: str, kind: str) -> None:
        with self._lock:
            self._pinned[(base, model)] = kind

    def _forget_engine_pins(self) -> None:
        """The engine is stopping or restarting: the models it had pinned go with it."""
        with self._lock:
            self._pinned = {k: v for k, v in self._pinned.items() if v != "engine"}

    def _stale_pins(self) -> list[tuple[str, str]]:
        """Pinned (base, model) pairs that are no longer a local role model on the current backend."""
        with self._lock:
            base = self._base_url()
            want = set(self._local_role_models())
            return [p for p in self._pinned if p[0] != base or p[1] not in want]

    def _unload_stale(self) -> None:
        """Background, best effort: unload the stale pins. Holds the slots lock, so it never races a
        preload or an ask-time load, and re-checks staleness then (settings may have changed back)."""
        with self._slots_lock:
            with self._lock:
                stale = self._stale_pins()
                for p in stale:
                    self._pinned.pop(p, None)
            by_base: dict[str, set[str]] = {}
            for base, model in stale:
                by_base.setdefault(base, set()).add(model)
            for base, names in by_base.items():
                self._unload_models(base, names)

    @staticmethod
    def _unload_models(base: str, names: set[str], timeout: float = 2) -> None:
        """Unload each of `names` (tagged) that /api/ps on `base` reports loaded. Best effort."""
        try:
            r = requests.get(base + "/api/ps", timeout=timeout)
            r.raise_for_status()
            loaded = [m.get("name") or m.get("model") or "" for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError, AttributeError):
            return
        for name in loaded:
            if name in names:
                with contextlib.suppress(requests.RequestException):
                    requests.post(base + "/api/generate", json={"model": name, "keep_alive": 0}, timeout=timeout)

    # ---- status / models ----
    def _base_url(self) -> str | None:
        s = self.settings
        if s.provider == "engine":
            return self.engine.url if self.engine.running() else None
        if s.provider == "ollama":
            return s.ollama_url.rstrip("/")
        return None

    def models(self) -> "Models":
        base = self._base_url()
        if base is None:
            raise EngineError(self.status().text)
        return Models(base)

    def local_models(self) -> list[LocalModel]:
        """The chat models in the user's model folder; [] when none is picked or it's gone."""
        folder = self.get_settings().model_folder
        return scan_model_folder(folder) if folder and Path(folder).is_dir() else []

    def _model_store(self) -> Path | None:
        """The folder the local backend keeps its models in, or None when it isn't on this PC."""
        s = self.get_settings()
        if s.provider == "engine":
            return self.engine.models_dir()
        if (urlparse(s.ollama_url).hostname or "") not in ("localhost", "127.0.0.1", "::1"):
            return None
        store = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
        return store if store.is_dir() else None

    def fetch_model(self, name: str) -> Iterator[PullProgress]:
        """Get a model ready to use: from the user's model folder when it's there, else by download."""
        models = self.models()
        mine = next((m for m in self.local_models() if m.name == name), None)
        yield from models.add_local(mine, self._model_store()) if mine else models.pull(name)

    def _local_role_models(self) -> list[str]:
        """Distinct models of the roles that run on the local backend, in role order."""
        out: list[str] = []
        for r in ROLES:
            provider, model, _ = role(self.settings, r)
            if provider not in CLOUD_IDS and model and _tagged(model) not in out:
                out.append(_tagged(model))
        return out

    def _installed_names(self, base: str, timeout: float = STATUS_TIMEOUT) -> set[str] | None:
        """Installed model names, or None when the backend can't be reached."""
        try:
            r = requests.get(base + "/api/tags", timeout=timeout)
            r.raise_for_status()
            return {m.get("name") or m.get("model") or "" for m in r.json().get("models", [])}
        except (requests.RequestException, ValueError):
            return None

    @staticmethod
    def _is_installed(model: str, names: set[str]) -> bool:
        return _tagged(model) in names or model in names

    def _capabilities(self, base: str, model: str, timeout: float = STATUS_TIMEOUT) -> list[str] | None:
        """/api/show capabilities, cached per model name; None when unknown (not cached)."""
        if model in self._caps:
            return self._caps[model]
        try:
            r = requests.post(base + "/api/show", json={"model": model}, timeout=timeout)
            r.raise_for_status()
            caps = list(r.json().get("capabilities") or [])
        except (requests.RequestException, ValueError, AttributeError):
            return None
        self._caps[model] = caps
        return caps

    def vision_model(self) -> str | None:
        """A loaded local model that can see images (Ollama capability "vision"), or None. Never loads one."""
        base = self._base_url()
        if base is None:
            return None
        hit = getattr(self, "_vision_seen", None)  # (time, base, name): /api/ps at most every 20 s
        if hit and hit[1] == base and time.monotonic() - hit[0] < 20:
            return hit[2]
        name = None
        try:
            r = requests.get(base + "/api/ps", timeout=STATUS_TIMEOUT)
            r.raise_for_status()
            for m in r.json().get("models", []):
                n = m.get("name") or m.get("model") or ""
                caps = self._capabilities(base, n)
                if caps and "vision" in caps:
                    name = n
                    break
        except (requests.RequestException, ValueError, AttributeError):
            name = None
        self._vision_seen = (time.monotonic(), base, name)
        return name

    def vision_locator(self) -> "Callable[[bytes, str], list[float] | None] | None":
        """For locate_part: ask a loaded vision model where a part is in a figure crop (ruling D2)."""
        name = self.vision_model()
        base = self._base_url()
        if name is None or base is None:
            return None
        return lambda png, part: vision_box(base, name, png, part)

    def missing_role_models(self) -> list[str]:
        """Local role models that aren't installed, in role order. Empty when the backend is unknown."""
        base = self._base_url()
        names = self._installed_names(base) if base else None
        if names is None:
            return []
        return [m for m in self._local_role_models() if not self._is_installed(m, names)]

    def status(self) -> Status:
        try:
            return self._status()
        except Exception as e:  # status must never raise
            return Status(False, f"Status check failed: {_one_line(e)}")

    def _status(self) -> Status:
        s = self.settings
        roles = {r: role(s, r) for r in ROLES}
        local = [r for r in ROLES if roles[r][0] not in CLOUD_IDS]
        base, label = None, "Cloud"
        if local:
            if s.provider == "engine":
                label = "Engine ready"
                busy = self._install_text
                if busy is not None and not self.engine.running():
                    return Status(False, busy)
                if self.engine.installed_version() is None:
                    return Status(False, NO_ENGINE_TEXT)
                base = self._base_url()
                if base is None:
                    return Status(False, ENGINE_STARTING_TEXT if self._engine_job == "starting"
                                  else ENGINE_STOPPED_TEXT)
            else:
                label = "Ollama"
                base = s.ollama_url.rstrip("/")
                try:
                    requests.get(base + "/api/version", timeout=STATUS_TIMEOUT).raise_for_status()
                except requests.RequestException:
                    return Status(False, f"Can't reach Ollama at {s.ollama_url}. "
                                         "Start it, or switch to Built-in engine.")
        for r in ROLES:
            provider = roles[r][0]
            if provider in CLOUD_IDS and not cloud_key(provider):
                return Status(False, f"Add your {CLOUD_PROVIDERS[provider].label} API key in Settings.")
        loading, since = self.loading_text, self.loading_since
        if loading:
            return Status(False, loading if since is None else f"{loading} {time.monotonic() - since:.1f} s")
        if base is not None:
            names = self._installed_names(base)
            if names is None:
                if s.provider == "engine":
                    return Status(False, ENGINE_STOPPED_TEXT)
                return Status(False, f"Can't reach Ollama at {s.ollama_url}. Start it, or switch to Built-in engine.")
            missing = [m for m in self._local_role_models() if not self._is_installed(m, names)]
            if missing:
                return Status(False, f"Not installed: {', '.join(missing)}. Click Pull role models.")
            for m in self._local_role_models():
                caps = self._capabilities(base, m)
                if caps is not None and "tools" not in caps:  # unknown capabilities: don't block the user
                    return Status(False, f"{m}: {NO_TOOLS_WARNING}")
        parts = []
        for r in ROLES:
            provider, model, _ = roles[r]
            shown = model if provider not in CLOUD_IDS else f"{CLOUD_PROVIDERS[provider].label} {model}"
            parts.append(f"{r.capitalize()} {shown}")
        return Status(True, " · ".join([label, *parts]))

    # ---- library ----
    def index_folder(self, folder: str, progress: Callable[[str, int, int], None] | None = None,
                     force: bool = False) -> IndexReport:
        TELEMETRY.app("index", f"{'Re-indexing all manuals in' if force else 'Indexing'} {folder} with the "
                      f"{PARSER_LABELS[choose_docling_mode(self.settings.parser_mode)]} parser")
        pages = progress is not None and _wants_pages(progress)
        last = [""]

        def prog(name: str, done: int, total: int, page: int | None = None, n: int | None = None) -> None:
            if page is None and name != last[0]:
                last[0] = name
                TELEMETRY.app("index", f"Indexed {name} ({done}/{total})", lvl="detail")
            if progress is not None and pages:
                progress(name, done, total, page, n)
            elif progress is not None and page is None:
                progress(name, done, total)

        t0 = time.perf_counter()
        try:
            r = self.library.index_folder(Path(folder), prog if (progress or TELEMETRY.on("app", "detail")) else None,
                                          force=force)
        except Exception as e:
            TELEMETRY.error("index", f"Indexing failed: {_one_line(e)}", e, folder=folder)
            raise
        TELEMETRY.app("index", f"Indexing done in {time.perf_counter() - t0:.1f} s: {len(r.added)} added, "
                      f"{len(r.updated)} updated, {len(r.removed)} removed, {len(r.skipped)} skipped",
                      added=r.added, updated=r.updated, removed=r.removed, skipped=r.skipped,
                      no_text_pages=len(r.no_text_pages), migrated_from_v03=list(self.library.migrated),
                      parsers=list(self.library.parse_log))
        return r

    def docling_status(self) -> dict:
        return docling_status(self.get_settings())

    def ensure_docling(self, progress: Callable[[int, str], None] | None = None) -> dict:
        """Download (or repair) Granite-Docling-v2-2B and record the outcome in the settings. Never raises: on failure
        indexing goes on with Docling Standard (Auto on a GPU falls back per manual)."""
        st = ensure_docling_models(progress)
        status = {"present": "ready", "downloaded": "ready"}.get(st["status"], st["status"])
        self.update_settings(lambda s: replace(s, docling_model_status=status,
                                               docling_model_error=st.get("error") or ""))
        if status != "ready":
            TELEMETRY.warning("docling", f"Docling model not ready ({st.get('error')}); indexing uses Docling "
                                         "Standard (or the legacy parser without Docling) until it is downloaded")
        return st

    def library_stats(self) -> dict:
        return self.library.stats()

    # ---- roles: preload ----
    def _slots(self, base: str, s: Settings | None = None) -> "RoleSlots":
        s = s or self.settings
        gpu = self.engine.gpu_visible not in (None, "-1") if s.provider == "engine" else False
        return RoleSlots(Models(base), s.num_ctx, gpu)

    def _set_loading(self, text: str | None) -> None:
        """Banner text for a load in progress (status() adds the elapsed seconds), or None when done."""
        if text is None:
            self.loading_text = None
            self.loading_since = None
        else:
            self.loading_since = time.monotonic()
            self.loading_text = text

    def _add_load_notice(self, text: str) -> None:
        """Add one load notice, de-duplicated; a slow-load hint replaces the previous one."""
        slow = text.startswith(SLOW_NOTICE_PREFIX)
        notes = [n for n in self.load_notices if not (slow and n.startswith(SLOW_NOTICE_PREFIX))]
        self.load_notices = notes if text in notes else notes + [text]

    @staticmethod
    def _role_targets(s: Settings) -> dict[str, str | None]:
        """role -> tagged local model, or None for a cloud role."""
        return {r: _tagged(role(s, r)[1]) if role(s, r)[0] not in CLOUD_IDS else None for r in ROLES}

    @staticmethod
    def _roles_label(targets: dict[str, str | None], model: str) -> str:
        """"Thorough", "Quick" or "Thorough and Quick": the roles that use `model`."""
        return " and ".join(r.capitalize() for r in ROLES if targets[r] == model)

    def _spill_notices(self, slots: "RoleSlots", resident: list[str], targets: dict[str, str | None]) -> list[str]:
        """A notice for each resident role model that runs partly on the CPU (GPUs in use only)."""
        if not slots.gpu or not resident:
            return []
        try:
            loaded = {m.name: m for m in slots.models.loaded()}
        except (ModelError, requests.RequestException, ValueError):
            return []
        out = []
        for m in resident:
            got = loaded.get(m)
            if got is not None and got.size_vram < got.size:
                out.append(f"{self._roles_label(targets, m)} model ({m}) doesn't fully fit in VRAM; "
                           "part of it runs on the CPU (slower).")
        return out

    def preload_roles(self) -> "SlotReport | None":
        """Load the role models and pin them. None (nothing done) when there's no local role or the
        backend can't be reached; failures become a notice, never an exception. Each call replaces the
        load notices with its own."""
        with self._lock:  # settings, generation and backend read together, before waiting for the slots
            s, gen, base = self.settings, self._gen, self._base_url()
        targets = self._role_targets(s)
        thorough, quick = targets[ROLES[0]], targets[ROLES[1]]
        with self._slots_lock:  # ask() waits for us instead of racing our loads
            if base is None or (thorough is None and quick is None):
                self.both_fit = None
                self.load_notices = []
                return None
            for m in (thorough, quick):
                if m is not None:
                    self._pin(base, m, s.provider)
            first = thorough or quick
            self._set_loading(f"Loading {self._roles_label(targets, first)} ({first})…")
            slots = self._slots(base, s)
            try:
                report = slots.preload(thorough, quick, s.swapping, on_load=lambda m: self._set_loading(
                    f"Loading {self._roles_label(targets, m)} ({m})…"))
            except requests.ConnectionError:
                self.both_fit = None
                self.load_notices = []
                return None  # backend not reachable (yet): status() says so
            except (ModelError, requests.RequestException) as e:
                self.both_fit = None
                self.load_notices = [f"Couldn't load the role models: {_one_line(e)}"]
                TELEMETRY.error("model", self.load_notices[0], e)
                return None
            finally:
                self._set_loading(None)
            self.load_times = {r: report.load_s[m] for r, m in zip(ROLES, (thorough, quick))
                               if m in report.load_s}
            self.both_fit = report.both_fit if gen == self._gen else None  # settings changed meanwhile
            notes = list(dict.fromkeys(report.notices + self._spill_notices(slots, report.resident, targets)))
            self.load_notices = notes
            TELEMETRY.app("model", "Role models ready", load_s={m: round(v, 2) for m, v in report.load_s.items()},
                          both_fit=report.both_fit, resident=report.resident)
            for n in notes:
                TELEMETRY.warning("model", n)
            return report

    def preload_async(self) -> threading.Thread:
        """preload_roles() on a daemon thread, skipped while a local role model isn't installed (never
        load what isn't there: the status line offers the pull). Returns the thread."""
        def run() -> None:
            try:
                if not self.missing_role_models():
                    self.preload_roles()
            except Exception as e:  # a background preload must never take the app down
                print(f"model preload failed: {_one_line(e)}", file=sys.stderr)

        t = threading.Thread(target=run, name="role-preload", daemon=True)
        self.preload_thread = t
        t.start()
        return t

    def warm_up(self) -> dict[str, float]:
        """Pay the first question's one-time costs in the background at startup: open the search indexes and
        load the embedding model. Never raises; returns {step: seconds} for the startup log."""
        times: dict[str, float] = {}
        t = time.perf_counter()
        try:
            times["chunks"] = float(self.library.warm())
        except Exception as e:
            print(f"warm-up: search cache failed: {_one_line(e)}", file=sys.stderr)
        times["search"] = time.perf_counter() - t
        t = time.perf_counter()
        try:  # catalogue v2: a store from before it (or after new rules) is re-catalogued from the store, no OCR
            if getattr(self.library, "catalogue_outdated", lambda: False)():
                self.library.recatalogue()
                times["catalogue"] = time.perf_counter() - t
        except Exception as e:
            print(f"warm-up: re-cataloguing the manuals failed: {_one_line(e)}", file=sys.stderr)
        return times

    def model_pulled(self, name: str) -> threading.Thread | None:
        """A model was just pulled: forget its cached capabilities. Only when it is one of the local role
        models, preload the roles (once none is missing, a pull of the last missing role model loads both,
        so role switches don't reload). Any other pull leaves the loaded models alone (R24)."""
        with self._lock:
            for n in (name, _tagged(name), name.removesuffix(":latest")):
                self._caps.pop(n, None)
            is_role_model = _tagged(name) in self._local_role_models()
        return self.preload_async() if is_role_model else None

    # ---- chat ----
    def new_session(self) -> ChatSession:
        return ChatSession()

    def _model_for(self, role_name: str, base: str | None, can_think: bool, model_name: str | None = None,
                   vision: bool = False) -> "ChatModel":
        """The chat model for a role, cached by (role, provider, backend url, model, think, can_think, vision)."""
        s = self.settings
        if model_name is not None:
            s = replace(s, **{f"{role_name}_model": model_name})
        provider, model, think = role(s, role_name)
        key = (role_name, provider, base, model, think, can_think, vision, s.num_ctx)
        with self._lock:
            hit = self._role_models.get(role_name)
            if hit is not None and hit[0] == key:
                return hit[1]
            m = build_model(s, role_name, base, can_think, vision)
            self._role_models[role_name] = (key, m)
            return m

    def _header(self, role_name: str, can_think: bool) -> str:
        provider, model, think = role(self.settings, role_name)
        head = role_name.capitalize()
        if provider in CLOUD_IDS:
            return f"{head} · {CLOUD_PROVIDERS[provider].label} · {model}"
        return f"{head} · {model} · thinking {'on' if think and can_think else 'off'}"

    def _prepare(self, role_name: str) -> tuple["ChatModel", str]:
        """(model, answer header) for a role, with its model loaded. Raises EngineError / CloudError /
        ModelError / requests errors; ask() turns them into one error event."""
        s = self.settings
        provider, model, think = role(s, role_name)
        if provider in CLOUD_IDS:
            if not cloud_key(provider):
                raise CloudError(f"No {CLOUD_PROVIDERS[provider].label} API key set. Add an API key in Settings.")
            if self._injected.get(role_name) is not None:
                return self._injected[role_name], self._header(role_name, False)
            return self._model_for(role_name, None, False), self._header(role_name, False)
        if self._injected.get(role_name) is not None:
            return self._injected[role_name], self._header(role_name, False)
        # Never build a local model without a reachable backend.
        base = self._base_url()
        if base is None:
            raise EngineError(self.status().text)
        names = self._installed_names(base, 10)
        if names is None:
            raise EngineError(self.status().text)
        if not self._is_installed(model, names):
            raise EngineError(f"Not installed: {model}. Click Pull role models.")
        caps = self._capabilities(base, model, 10)
        if caps is not None and "tools" not in caps:
            raise EngineError(f"{model}: {NO_TOOLS_WARNING}")
        can_think = caps is not None and "thinking" in caps
        other = ROLES[1] if role_name == ROLES[0] else ROLES[0]
        o_provider, o_model, o_think = role(s, other)
        o_local = _tagged(o_model) if o_provider not in CLOUD_IDS and not self._injected.get(other) else None
        want = _tagged(model)
        with self._slots_lock:  # waits for an in-flight preload; its loads are then simply present
            # Safety net: whether both role models fit is unknown (no preload since the roles changed),
            # so find out once, the same way, instead of swapping blind on every role switch.
            if (self.both_fit is None and o_local is not None and o_local != want
                    and self._safety_gen != self._gen and self._is_installed(o_local, names)):
                self._safety_gen = self._gen
                self.preload_roles()  # re-entrant: _slots_lock is an RLock
            self._set_loading(f"Loading {role_name.capitalize()} ({want})…")
            try:
                ens = self._slots(base, s).ensure(want, o_local, s.swapping, bool(self.both_fit))
            finally:
                self._set_loading(None)
            self._pin(base, ens.model, s.provider)  # loaded now, or by the chat request (keep_alive -1)
            if ens.load_s is not None:
                self.load_times[role_name] = ens.load_s
                if s.swapping and ens.load_s > SLOW_LOAD_S:
                    self._add_load_notice(slow_load_notice(ens.load_s))
        if ens.fallback:
            used = other
            used_caps = self._capabilities(base, ens.model, 10)
            used_think = used_caps is not None and "thinking" in used_caps
            chat = self._model_for(used, base, used_think, ens.model,
                                   vision=used_caps is not None and "vision" in used_caps)
            return chat, (f"{role_name.capitalize()} model isn't loaded; answered with {used.capitalize()} "
                          f"({ens.model}), thinking {'on' if o_think and used_think else 'off'}.")
        return (self._model_for(role_name, base, can_think, vision=caps is not None and "vision" in caps),
                self._header(role_name, can_think))

    def _task_for(self, question: str, attachments: list[dict] | None, refs: list[dict] | None, data_n0: int = 0):
        """(task text, PIL images, meta) for a question with attachments and pointed-at things (Stage 10). meta: image
        entries for VisionBook (Stage 5, so tools can zoom into and mark the same images) and, for CSV logs (Stage 6),
        {"kind": "data", "id": "data<n>", "path", "name"} numbered after the chat's data_n0 earlier logs."""
        from PIL import Image

        extra, images, meta = [], [], []
        for r in (refs or [])[:6]:
            extra.append(point_text(self.library, r))
        photos = [a for a in attachments or [] if a.get("kind") == "image"]
        logs = [a for a in attachments or [] if a.get("kind") == "csv"][:DATA_MAX_FILES]
        for i, a in enumerate(logs, 1):
            did = f"data{data_n0 + i}"  # numbered after the chat's earlier logs, so data1 stays data1 in follow-ups
            name = a.get("name") or f"{did}.csv"
            meta.append({"kind": "data", "id": did, "path": a["path"], "name": name})  # numbered even if unreadable
            try:
                prev = table_preview(read_table(a["path"]))
            except Exception as e:
                extra.append(f"(The attached CSV {name} could not be read: {_one_line(e)}.)")
                continue
            extra.append(f"Attached data {did} = {name}: {prev}\nUse log_stats and log_chart on it; cite results as "
                         f"(data: {name}).")
        for a in attachments or []:
            if a.get("kind") == "pdf":
                try:
                    extra.append(SHEET_PROMPT.format(name=a.get("name", "sheet.pdf"), text=spec_sheet_text(Path(a["path"]))))
                except Exception as e:
                    extra.append(f"(The attached PDF {a.get('name')} could not be read: {_one_line(e)}.)")
        for a in photos[:4]:
            im = Image.open(a["path"]).convert("RGB")
            im.thumbnail((1600, 1600))
            images.append(im)
            meta.append({"kind": "photo", "box": [0.0, 0.0, 1.0, 1.0], "photo": a.get("id", ""), "path": a["path"]})
        if images:
            cands = self._candidate_figures(question)
            caption = ""
            if cands:
                caption = ("The next images are candidate manual figures: " +
                           "; ".join(f"image {len(images) + i + 1} = {f} p.{p} ({code or 'figure'})"
                                     for i, (f, p, code, *_) in enumerate(cands)) + ". ")
                images.extend(c[3] for c in cands)
                meta.extend({"kind": "page", "box": c[4], "file": c[0], "page": c[1]} for c in cands)
            extra.append(PHOTO_PROMPT.format(n=len(photos[:4]), s="s" if len(photos) > 1 else "", cands=caption))
        task = question.strip() or ("Explain this." if refs else "What is this?" if photos else
                                    "Look at this log: what stands out?" if logs else "Check this against the manual.")
        return (task + ("\n\n" + "\n\n".join(extra) if extra else "")), images, meta

    def _candidate_figures(self, question: str, n: int = 3) -> list[tuple]:
        """Up to n manual figures that the search finds for the question: (file, page, code, PIL crop, box in
        UNIT_DPI page pixels)."""
        from PIL import Image

        q = question.strip()
        if len(_tokens(q)) < 2:
            return []
        out = []
        for h in self.library.search(q, k=12, kinds=list(CHUNK_KINDS)):
            if len(out) >= n:
                break
            if any(o[0] == h.file and o[1] == h.page for o in out):
                continue
            try:
                with _PageSource(self.library, h.file, h.page) as src:
                    figs = src.figures()
                    if not figs:
                        continue
                    if src.rec is not None:  # the figure's analysis crop, scaled to 120 dpi
                        _gray, png, _s = src.crop(0, figs[0])
                        im = Image.open(io.BytesIO(png)).convert("RGB")
                        im = im.resize((max(1, round(im.width * 120 / LOCATE_DPI)),
                                        max(1, round(im.height * 120 / LOCATE_DPI))), Image.LANCZOS)
                    else:
                        import pymupdf as fitz

                        f = figs[0]
                        pix = src.pdf_page.get_pixmap(dpi=120, clip=fitz.Rect(f.x, f.y, f.x + f.w, f.y + f.h))
                        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                meta = page_meta(self.library, h.file, h.page)
                f0, k = figs[0], UNIT_DPI / 72
                out.append((h.file, h.page, (meta["figures"] or [{}])[0].get("code", ""), im,
                            [f0.x * k, f0.y * k, f0.w * k, f0.h * k]))
            except Exception:
                continue
        return out

    def _sees(self, which: str) -> bool:
        """Can this role ("thorough"/"quick") or the check model take images?"""
        injected = self._injected.get(which)
        if injected is not None:
            return bool(getattr(injected, "vision", False))
        if which == "check":
            name, provider = self.settings.check_model, "local"
        else:
            provider, name, _ = role(self.settings, which)
        if provider in CLOUD_IDS:
            return True
        base = self._base_url()
        if base is None:
            return False
        with self._lock:  # ask() checks "thorough" then "check"; the usual setup has the same model for both
            caps = self._capabilities(base, name, 10)
        return bool(caps) and "vision" in caps

    def ask(self, question: str, session: ChatSession, mode: str = "auto", structured: bool = False,
            attachments: list[dict] | None = None, refs: list[dict] | None = None,
            keep_going: bool = False) -> Iterator[Event]:
        """One answer. Stop is session.stop (cleared here). keep_going: the same model carries on from the last
        answer with a fresh tool budget (Stage 3, D3 "Keep going")."""
        session.stop.clear()
        if not self.library.page_counts():
            yield Event("error", EMPTY_LIBRARY_TEXT)
            return
        if keep_going:
            if session.model is None or not session.messages:
                yield Event("error", "There is no answer to keep going with. Ask a question first.")
                return
            asked = session.history[-1][0] if session.history else KEEP_GOING_PROMPT
            yield from self._answer(session.model, session.header, KEEP_GOING_PROMPT, [], session,
                                    session.structured, "thorough", 0.0, asked=asked)
            return
        if session.ctx_used >= CTX_SUMMARISE_AT * self.settings.num_ctx and session.history:
            yield Event("step", "context nearly full: summarised the earlier turns to make room")
            session.summary = self._summarise(session)
            session.messages, session.messages_b = [], []  # fresh history, seeded with the summary below
            session.ctx_used = 0
        if session.summary and not session.messages:
            question = f"Earlier in this chat (summary):\n{session.summary}\n\nNew question: {question}"
        images: list = []
        preset: list[dict] = []
        if attachments or refs:
            try:
                question, images, preset = self._task_for(question, attachments, refs, len(session.data_files))
            except Exception as e:
                yield Event("error", f"Couldn't read the attachment: {_one_line(e)}")
                return
            for d in preset:  # Stage 6: CSV logs stay with the chat, so follow-ups can still chart them
                if d["kind"] == "data":
                    session.data_files[d["id"]] = {"path": d["path"], "name": d["name"]}
            preset = [d for d in preset if d["kind"] != "data"]
        if structured and self.settings.check_mode in ("review", "consensus") and not images \
                and not session.data_files:  # the v0.3 two-model check has no data tools
            yield from self._ask_checked(question, session, mode)
            return
        role_name = route(question, mode)
        t_prep = time.perf_counter()
        if images:  # photos need a model that can see (Thorough, else the check partner)
            role_name = "thorough"
            try:
                if self._sees("thorough"):
                    model, header = self._prepare("thorough")
                elif self._sees("check"):
                    model, name = self._prepare_check()
                    header = f"Photo · {name}"
                else:
                    yield Event("error", NO_VISION_TEXT)
                    return
            except (EngineError, CloudError) as e:
                yield Event("error", str(e))
                return
            except Exception as e:
                yield Event("error", self._answer_error(role_name, e))
                return
        else:
            try:
                model, header = self._prepare(role_name)
            except (EngineError, CloudError) as e:
                yield Event("error", str(e))
                return
            except (ModelError, requests.RequestException) as e:
                yield Event("error", f"Couldn't load the {role_name.capitalize()} model: {_one_line(e)}")
                return
            except Exception as e:
                yield Event("error", self._answer_error(role_name, e))
                return
        yield from self._answer(model, header, question, images, session, structured, role_name,
                                time.perf_counter() - t_prep, preset=preset)

    def _answer(self, model: "ChatModel", header: str, question: str, images: list, session: ChatSession,
                structured: bool, role_name: str, prep_s: float, asked: str | None = None,
                preset: list[dict] | None = None) -> Iterator[Event]:
        """Run the loop for a prepared model and yield its live events, then the answer (with footer numbers,
        thinking, stopped and budget_hit in Event.live). `asked`: the question the answer is about, when the message
        sent is not it (Keep going): the step-card pass and the chat summary use it."""
        asked = asked or question
        yield Event("who", header, data={"model": model.model})  # the live bubble names the model at once
        try:
            session.model, session.structured, session.header = model, structured, header
            counts = self.library.page_counts()
            msgs = list(session.messages) + [{"role": "user", "content": question,
                                              "images": [_jpeg_bytes(im) for im in images]}]
            info: dict = {"load_s": prep_s if prep_s >= 0.5 else None}  # loading the model happens in _prepare
            book = VisionBook(preset if images else None)
            answer, read, usage = yield from self._run_loop(model, msgs, structured, stop=session.stop, info=info,
                                                            book=book, data_files=session.data_files)
            if info["stopped"] and answer:  # keep what was written so a follow-up knows about it
                msgs.append({"role": "assistant", "content": answer + " [stopped by the user]"})
            session.messages = compact_history(msgs)
            session.ctx_used = (usage.get("tokens_in") or 0) + (usage.get("tokens_out") or 0) or session.ctx_used
            live = {"stats": {**_live_stats(info, model), "where": self._where(model)},
                    "thinking": info["thinking"], "stopped": info["stopped"], "budget_hit": info["budget_hit"]}
            if info["stopped"]:
                data = stopped_answer(answer, counts, read)
                data.update(_marks_data(book))
                session.history.append((asked[-300:], f"(stopped) {data['intro'][:200]}"))
                yield Event("answer", data["intro"] or data["title"], [], header, data, live)
                return
            if structured:
                data = self._answer_data(model, asked, answer, counts, read)
                data["budget_hit"] = info["budget_hit"]
                data.update(_marks_data(book))
                session.history.append((asked[-300:], f"{data['title']}: {(data['intro'] or data.get('markdown', ''))[:200]}"))
                self._maybe_summarise(session, model)
                yield Event("answer", data["intro"] or data["title"], [], header, data, live)
                return
            yield Event("answer", answer, self._pages_for(answer), header, None, live)
        except Exception as e:
            yield Event("error", self._answer_error(role_name, e))

    def _answer_data(self, model: "ChatModel", question: str, answer: str, counts: dict[str, int],
                     read: set) -> dict:
        """An answer for the UI (D2): Markdown always kept; step cards, job help and the flow diagram added by a
        format pass when Settings → Chat → Step cards wants them (Auto: jobs and diagnoses). A model that already
        wrote the step-card JSON (the v0.3 format) is taken as it is."""
        blob = _json_blob(answer)
        if blob is not None and (blob.get("steps") or blob.get("kind")):
            return parse_answer(answer, counts, read)
        if want_cards(answer, self.settings.chat_cards):
            data = self.cards_for(model, question, answer, counts, read)
            if data is not None:
                return data
        return text_answer(answer, counts, read)

    def cards_for(self, model: "ChatModel | None", question: str, markdown: str, counts: dict[str, int] | None = None,
                  read: set | None = None) -> dict | None:
        """Step cards, job help and diagrams for a Markdown answer (the format pass); None when the model couldn't
        make them. `read`: pages opened for the answer; later (Make step cards) every cited page counts as read,
        because the answer's own check already required that."""
        counts = counts if counts is not None else self.library.page_counts()
        if model is None:
            model, _ = self._prepare("quick")
        got = self._structured(model, question, markdown)
        if _json_blob(got) is None:
            return None
        if read is None:
            read = set(find_citations(markdown, counts))
        data = parse_answer(got, counts, read)
        data["markdown"] = markdown
        return data

    def _maybe_summarise(self, session: ChatSession, model: "ChatModel") -> None:
        """Past 70 % of the context, the oldest turns become one short summary, in the background (Stage 4.6):
        the last SUMMARY_KEEP_TURNS questions stay word for word."""
        limit = self.settings.num_ctx * SUMMARY_AT
        if session.ctx_used < limit or session.summarising:
            return
        users = [i for i, m in enumerate(session.messages) if m.get("role") == "user"]
        if len(users) <= SUMMARY_KEEP_TURNS:
            return
        cut = users[-SUMMARY_KEEP_TURNS]
        old, n_before = session.messages[:cut], len(session.messages)
        session.summarising = True

        def work() -> None:
            try:
                turns = "\n".join(f"{m['role']}: {_cut(str(m.get('content') or ''), 1500)}" for m in old
                                  if m.get("role") in ("user", "assistant") and m.get("content"))
                with TELEMETRY.context(purpose="summary"):
                    text = model.complete(HISTORY_SUMMARY_PROMPT.format(turns=turns), think=False,
                                          purpose="summary").strip()
                if text and len(session.messages) >= n_before and session.messages[:cut] == old:
                    session.messages = ([{"role": "user", "content": "[Summary of the earlier conversation]\n" + text},
                                         {"role": "assistant", "content": "Understood."}] + session.messages[cut:])
                    TELEMETRY.app("chat", f"Summarised {len(old)} older messages to keep the context under "
                                          f"{int(SUMMARY_AT * 100)} %")
            except Exception as e:  # noqa: BLE001 - the full history still works, it is just longer
                TELEMETRY.app("chat", f"Couldn't summarise older turns: {_one_line(e)}", lvl="warning")
            finally:
                session.summarising = False
        threading.Thread(target=contextvars.copy_context().run, args=(work,), name="summarise",
                         daemon=True).start()

    def _where(self, model: "ChatModel") -> str:
        """Where the model ran, for the answer footer: the cloud provider, or the engine plus GPU / CPU share from
        the engine's own list of loaded models (per-card placement arrives with Stage 9)."""
        if model.provider in CLOUD_PROVIDERS:
            return CLOUD_PROVIDERS[model.provider].label
        engine = "Built-in engine" if self.settings.provider == "engine" else "Ollama"
        base = getattr(model.backend, "base", None)
        if not base:
            return engine
        try:
            for m in perf_loaded(base):
                if _tagged(m.get("name") or "") == _tagged(model.model):
                    size, vram = m.get("size_gb") or 0, m.get("vram_gb") or 0
                    if not size:
                        break
                    share = vram / size
                    return f"{engine} · " + ("GPU" if share > 0.99 else "CPU" if share < 0.01
                                            else f"{share:.0%} GPU / {1 - share:.0%} CPU")
        except Exception:  # noqa: BLE001 - the footer just leaves it out
            pass
        return engine

    def _answer_error(self, role_name: str, e: BaseException) -> str:
        """One line for a failed answer; a cloud role whose key was rejected says what to do about it."""
        TELEMETRY.error("answer", f"{role_name.capitalize()} answer failed: {_one_line(e)}", e, role=role_name)
        provider = role(self.settings, role_name)[0]
        if provider in CLOUD_IDS and is_auth_error(e):
            return cloud_key_rejected_text(provider)
        return f"Couldn't get an answer from the model: {_one_line(e)}. Check Settings → Test connection."

    def _run_loop(self, model: "ChatModel", msgs: list[dict], structured: bool, label: str = "",
                  stop: threading.Event | None = None, info: dict | None = None,
                  budget: "Budget | None" = None, book: "VisionBook | None" = None,
                  data_files: dict | None = None):
        """Run the agent loop for one answer: yields Events, returns (answer, pages read, last usage). `msgs`
        (history + the new question) is extended with the turn's messages. Events: step lines for the v0.3 UI
        (tool lines carry data {"tool": True}), and the Stage 3 live ones: delta and thinking text as it streams,
        tool start/end with times and a short result, meter (budget use). `info` gets thinking, stopped,
        budget_hit and the footer numbers."""
        loop = build_agent(self.library, model, structured, self.settings.harness, book=book, data_files=data_files)
        budget = budget or loop_budget(model, self.settings)
        answer, read, usage = None, set(), {}
        info = info if info is not None else {}
        info.update(stopped=False, budget_hit=False, thinking="", stats={}, ttft_s=None, gen_tokens=0, gen_s=0.0,
                    calls=0, ctx=None, tokens_in=0, tokens_out=0)
        info.setdefault("load_s", None)
        tag = f"[{label}] " if label else ""
        t0 = time.perf_counter()
        thinking: list[str] = []

        def meter(hit: bool = False) -> Event:
            return Event("meter", "", data={"calls": info["calls"], "max_calls": budget.max_tool_calls,
                                            "max_s": budget.max_seconds,
                                            "elapsed_s": round(time.perf_counter() - t0, 1), "hit": hit,
                                            "ctx": info.get("ctx"), "tokens_out": info["tokens_out"],
                                            "tokens_in": info["tokens_in"]})

        yield meter()
        for ev in loop.run(model, msgs, budget, stop=stop):
            log_loop_event(ev)
            if ev.kind in ("delta", "thinking"):
                if not ev.text:
                    continue
                if info["ttft_s"] is None:
                    info["ttft_s"] = time.perf_counter() - t0
                if ev.kind == "thinking":
                    thinking.append(ev.text)
                yield Event(ev.kind, ev.text)
            elif ev.kind == "tool_start":
                args = ev.data.get("arguments") or {}
                text = self._step_text(ev.text, args)
                yield Event("tool", ev.text, data={"phase": "start", "id": ev.data.get("id"), "name": ev.text,
                                                   "label": text or f"called {ev.text}"})
                if text:
                    yield Event("step", tag + text, data={"tool": True})
            elif ev.kind == "tool_end":
                info["calls"] += 1
                yield Event("tool", ev.text, data={"phase": "end", "id": ev.data.get("id"), "name": ev.text,
                                                   "seconds": ev.data.get("seconds"), "ok": ev.data.get("ok"),
                                                   "summary": ev.data.get("summary") or ""})
                yield meter()
            elif ev.kind == "notice":
                yield Event("step", tag + ev.text)
            elif ev.kind == "budget":
                info["budget_hit"] = True
                yield Event("step", tag + "tool budget reached: writing up what was found")
                yield meter(True)
            elif ev.kind == "usage":
                usage = ev.data
                if info["load_s"] is None and usage.get("load_s"):
                    info["load_s"] = usage["load_s"]
                tin_, tout_ = usage.get("tokens_in") or 0, usage.get("tokens_out") or 0
                info["tokens_in"] += tin_
                info["tokens_out"] += tout_
                if tin_ or tout_:
                    info["ctx"] = tin_ + tout_  # the context the model is holding now: the live context bar
                    yield meter()
                tout = usage.get("tokens_out") or 0
                if tout and usage.get("gen_tps"):
                    info["gen_tokens"] += tout
                    info["gen_s"] += tout / usage["gen_tps"]
                elif tout and usage.get("total_s") and usage.get("ttft_s") is not None:
                    info["gen_tokens"] += tout
                    info["gen_s"] += max(0.0, usage["total_s"] - usage["ttft_s"])
            elif ev.kind == "stats":
                info["stats"] = ev.data
            elif ev.kind == "error":
                raise ev.data.get("exception") or RuntimeError(ev.text)
            elif ev.kind == "answer":
                answer, read = ev.text, set(ev.data.get("read") or ())
                info["stopped"] = bool(ev.data.get("stopped"))
                info["budget_hit"] = info["budget_hit"] or bool(ev.data.get("budget_hit"))
        info["thinking"] = "".join(thinking)
        info["seconds"] = time.perf_counter() - t0
        if answer is None:
            raise RuntimeError("the model gave no answer")
        return answer, read, usage

    def _structured(self, model: "ChatModel", question: str, answer: str) -> str:
        """The step-card JSON for an answer (D2): the answer itself when it already is that JSON, else one
        format pass with the answer schema (Ollama format, provider JSON schema)."""
        blob = _json_blob(answer)
        if blob is not None and (blob.get("steps") or blob.get("kind")):
            return answer
        try:
            got = model.complete(FORMAT_PROMPT.format(question=question[:500], answer=answer[:12000]),
                                 fmt=ANSWER_SCHEMA, think=False, purpose="format")
        except Exception as e:  # noqa: BLE001 - the plain answer still shows
            TELEMETRY.app("answer", f"Step-card format pass failed: {_one_line(e)}", lvl="warning")
            return answer
        return got if _json_blob(got) is not None else answer

    def _opened_page(self, name: str, args: dict, counts: dict[str, int]) -> tuple[str, int] | None:
        """The (file, page) a tool call opened: read_page, or open with a page evidence id (pg:..)."""
        if name == "read_page":
            ref = _page_ref(args, counts)
            return (ref["file"], ref["page"]) if ref else None
        if name == "open" and str(args.get("evidence_id", "")).startswith("pg:"):
            try:
                ev = self.library.open_evidence(str(args["evidence_id"]))
            except (KeyError, ValueError, AttributeError):
                return None
            return (ev["file"], ev["page"]) if ev["file"] in counts else None
        return None

    @staticmethod
    def _step_text(name: str, args: dict) -> str | None:
        args = args if isinstance(args, dict) else {}
        if name in ("search", "search_manuals"):
            return f'searched "{args.get("query", "")}"'
        if name == "read_page":
            return f'read {args.get("file", "")} p.{args.get("page", "")}'
        if name == "open":
            return f'opened {args.get("evidence_id", "")}'
        if name == "get_spec":
            return f'looked up specs for "{args.get("query", "")}"'
        if name == "get_table":
            return f'read table {args.get("evidence_id", "")}'
        if name == "lookup_dtc":
            return f'looked up fault code {args.get("code", "")}'
        if name == "lookup_diag":
            return f'looked up {args.get("kind", "")} names for "{args.get("query", "")}"'
        if name == "view_page":
            return f'looked at {args.get("file", "")} p.{args.get("page", "")}'
        if name == "view_figure":
            return f'looked at a figure on {args.get("file", "")} p.{args.get("page", "")}'
        if name == "zoom":
            return f'zoomed into {args.get("image", "")}'
        if name == "mark_part":
            return f'marked "{args.get("label", "")}"'
        if name == "calculate":
            return (f'converted {args.get("value")} {args.get("from")} to {args.get("to")}' if args.get("from")
                    else f'calculated {str(args.get("expression", ""))[:60]}')
        if name == "engineering":
            return f'worked out {args.get("formula", "")}'
        if name == "log_stats":
            return f'summarised {args.get("data") or "the log"}' + (f' where {args["where"]}' if args.get("where") else "")
        if name == "log_chart":
            ys = args.get("y") or []
            return f'charted {", ".join(ys) if isinstance(ys, list) else ys} vs {args.get("x") or "the first column"}'
        return None

    def _pages_for(self, answer: str) -> list[tuple[str, int, Path]]:
        cites = find_citations(answer, self.library.page_counts())
        diagrams: dict[str, set[int]] = {}
        for f, _ in cites:
            diagrams.setdefault(f, self.library.diagram_pages(f))
        ordered = [c for c in cites if c[1] in diagrams[c[0]]] + [c for c in cites if c[1] not in diagrams[c[0]]]
        out = []
        for f, p in ordered[:MAX_THUMBNAILS]:
            try:
                out.append((f, p, render_page(self.library, f, p)))
            except Exception:
                continue  # a page that won't render shouldn't lose the answer
        return out

    # ---- two-model check (roadmap Stage 9) ----
    def _summarise(self, session: "ChatSession") -> str:
        """Earlier turns in a few lines, written by the Quick model (plain list if it can't)."""
        turns = "\n".join(f"Q: {q}\nA: {a}" for q, a in session.history[-12:])
        plain = "\n".join(f"- {q[:120]} → {a[:160]}" for q, a in session.history[-8:])
        try:
            model, _ = self._prepare("quick")
            with TELEMETRY.context(purpose="summary"):
                text = _model_text(model, SUMMARY_PROMPT.format(turns=turns)).strip()
        except Exception:  # noqa: BLE001
            text = ""
        return (text or plain)[:2000]

    def web_extras(self, data: dict, search: "WebSearch | None" = None) -> dict | None:
        """Tips and owner experiences for an answer, when a Web extras switch is on (else no network at all)."""
        s = self.settings
        if not (s.web_tips or s.web_exp) or data.get("kind") not in ("howto", "diag") or not data.get("steps"):
            return None
        model, _ = self._prepare("quick")
        car = s.web_car.strip() or car_name(self.library, data.get("sources") or [])
        def ask(prompt: str) -> str:
            with TELEMETRY.context(purpose="web extras"):
                return _model_text(model, prompt)

        return web_extras(data, car, s.web_tips, s.web_exp, search or WebSearch(web_key()), ask,
                          data_dir() / "web_cache")

    def _prepare_check(self) -> tuple["ChatModel", str]:
        """The second model of the two-model check (Settings → check_model), loaded on demand."""
        name = self.settings.check_model
        if self._injected.get("check") is not None:
            return self._injected["check"], name
        base = self._base_url()
        if base is None:
            raise EngineError(self.status().text)
        names = self._installed_names(base, 10)
        if names is None:
            raise EngineError(self.status().text)
        if not self._is_installed(name, names):
            raise EngineError(f"Not installed: {name}. Download it in Settings → Models.")
        caps = self._capabilities(base, name, 10)
        if caps is not None and "tools" not in caps:
            raise EngineError(f"{name}: {NO_TOOLS_WARNING}")
        can_think = caps is not None and "thinking" in caps
        s = replace(self.settings, thorough_provider="local", thorough_model=name, thorough_think=True)
        with self._lock:
            key = ("check", base, name, can_think)
            hit = self._role_models.get("check")
            if hit is None or hit[0] != key:
                m = build_model(s, "thorough", base, can_think, vision=caps is not None and "vision" in caps)
                m.role = "check"
                self._role_models["check"] = (key, m)
            m = self._role_models["check"][1]
        self._pin(base, _tagged(name), s.provider)
        return m, name

    def _run_agent(self, model: "ChatModel", msgs: list[dict], label: str, out: "queue.Queue",
                   stop: threading.Event | None = None) -> None:
        """Run one model's loop to its answer, putting ("step", text) / ("done", label, answer, read) / ("error", ..)."""
        _log_ctx.set({**_log_ctx.get(), "member": label})  # this thread's own context copy: every record names it
        try:
            gen = self._run_loop(model, msgs, True, label, stop=stop)
            while True:
                try:
                    ev = next(gen)
                except StopIteration as done:
                    answer, read, usage = done.value
                    break
                if ev.kind == "step":
                    out.put(("step", ev.text))
            self._last_usage = max(getattr(self, "_last_usage", 0),
                                   (usage.get("tokens_in") or 0) + (usage.get("tokens_out") or 0))
            out.put(("done", label, answer, read))
        except Exception as e:  # noqa: BLE001 - reported as this model's error
            out.put(("error", label, e))

    def _two_answers(self, question: str, session: "ChatSession", a: "ChatModel", b: "ChatModel",
                     labels: tuple[str, str]) -> Iterator[Event | tuple]:
        """Both models research and answer the same question in parallel. Yields step Events, then
        ("answers", {label: (raw answer, read pages)}) once both are done."""
        import queue as _queue

        session.structured, session.model = True, a
        self._last_usage = 0
        msgs_a = list(session.messages) + [{"role": "user", "content": question}]
        msgs_b = list(session.messages_b) + [{"role": "user", "content": question}]
        q: _queue.Queue = _queue.Queue()
        threads = [threading.Thread(target=contextvars.copy_context().run,  # keeps the chat id in the log
                                    args=(self._run_agent, m, ms, lab, q, session.stop), daemon=True)
                   for m, ms, lab in ((a, msgs_a, labels[0]), (b, msgs_b, labels[1]))]
        for t in threads:
            t.start()
        got: dict[str, tuple] = {}
        while len(got) < 2:
            item = q.get()
            if item[0] == "step":
                yield Event("step", item[1])
            elif item[0] == "done":
                got[item[1]] = (item[2], item[3])
            else:
                got[item[1]] = (item[2], None)
        session.messages, session.messages_b = compact_history(msgs_a), compact_history(msgs_b)
        yield ("answers", got)

    def _ask_checked(self, question: str, session: "ChatSession", mode: str) -> Iterator[Event]:
        """check_mode review | consensus: two different models, page-cited diffing and debate (max 3 rounds)."""
        role_name = route(question, mode)
        try:
            a, header = self._prepare(role_name)
            b, b_name = self._prepare_check()
        except (EngineError, CloudError) as e:
            yield Event("error", str(e))
            return
        except Exception as e:
            yield Event("error", f"Couldn't load the models for the two-model check: {_one_line(e)}")
            return
        a_name = role(self.settings, role_name)[1]
        labels = (a_name, b_name)
        counts = self.library.page_counts()
        consensus = self.settings.check_mode == "consensus"
        try:
            if consensus:
                answers = {}
                for ev in self._two_answers(question, session, a, b, labels):
                    if isinstance(ev, Event):
                        yield ev
                    else:
                        answers = ev[1]
                (ra, read_a), (rb, read_b) = answers[labels[0]], answers[labels[1]]
                if read_a is None and read_b is None:
                    raise ra if isinstance(ra, BaseException) else RuntimeError("both models failed")
                if read_a is None or read_b is None:  # one model failed: answer from the other, say so
                    ok, raw, read = (labels[1], rb, read_b) if read_a is None else (labels[0], ra, read_a)
                    bad = labels[0] if read_a is None else labels[1]
                    err = ra if read_a is None else rb
                    data = parse_answer(self._structured(a if ok == labels[0] else b, question, raw), counts, read)
                    data["agreement"] = {"mode": "consensus", "models": list(labels), "agreed": [],
                                         "resolved": [], "unresolved": [],
                                         "notes": [f"{bad} failed ({_one_line(err)}); this answer is from {ok} only."]}
                    yield Event("answer", data["intro"] or data["title"], [], f"Consensus · {ok} only", data)
                    return
                da = parse_answer(self._structured(a, question, ra), counts, read_a)
                db = parse_answer(self._structured(b, question, rb), counts, read_b)
                yield Event("step", "comparing the two answers")
                data = None
                for ev in self._debate(question, da, db, a, b, labels, read_a, read_b):
                    if isinstance(ev, Event):
                        yield ev
                    else:
                        data = ev
                session.ctx_used = self._last_usage
                session.history.append((question[-300:], f"{data['title']}: {data['intro'][:200]}"))
                yield Event("answer", data["intro"] or data["title"], [], f"Consensus · {a_name} + {b_name}", data)
                return
            # review: model A answers; model B checks every value against the cited pages
            session.structured, session.model = True, a
            self._last_usage = 0
            msgs = list(session.messages) + [{"role": "user", "content": question}]
            import queue as _queue

            q: _queue.Queue = _queue.Queue()
            t = threading.Thread(target=contextvars.copy_context().run,
                                 args=(self._run_agent, a, msgs, a_name, q, session.stop), daemon=True)
            t.start()
            while True:
                item = q.get()
                if item[0] == "step":
                    yield Event("step", item[1])
                    continue
                if item[0] == "error":
                    raise item[2]
                raw, read = item[2], item[3]
                break
            session.messages = compact_history(msgs)
            data = parse_answer(self._structured(a, question, raw), counts, read)
            yield Event("step", f"[{b_name}] checking the answer against the pages")
            with TELEMETRY.context(purpose="review", member=b_name):
                data = self._review(question, data, b, b_name)
            session.ctx_used = self._last_usage
            session.history.append((question[-300:], f"{data['title']}: {data['intro'][:200]}"))
            yield Event("answer", data["intro"] or data["title"], [], f"{header} · checked by {b_name}", data)
        except Exception as e:
            yield Event("error", self._answer_error(role_name, e))

    def _page_texts(self, refs) -> dict[tuple[str, int], str]:
        out = {}
        for r in refs:
            key = (r["file"], r["page"]) if isinstance(r, dict) else tuple(r)
            if key in out:
                continue
            try:
                t, d = self.library.page_text(*key)
                out[key] = (t + "\n" + (d or "")).strip()
            except KeyError:
                continue
        return out

    def _debate(self, question: str, da: dict, db: dict, a: "ChatModel", b: "ChatModel", labels: tuple[str, str],
                read_a: set, read_b: set) -> Iterator["Event | dict"]:
        """Diff two structured answers and settle every value that differs (roadmap Stage 9, steps 2-4).
        Yields step Events, then the merged answer dict with an `agreement` block."""
        diffs = diff_answers(da, db)
        TELEMETRY.model("council", f"{labels[0]} and {labels[1]} differ on {len(diffs)} point(s)",
                        claims=[{"step": d["step"], "what": d["what"], labels[0]: d["a"].get("show"),
                                 labels[1]: d["b"].get("show")} for d in diffs])
        resolved, unresolved, agreed = [], [], []
        merged = json.loads(json.dumps(da))
        for d in diffs:
            refs = [r for r in (d["a"].get("page"), d["b"].get("page")) if r]
            texts = self._page_texts(refs)
            verdict = None
            history: list[str] = []
            for rnd in range(1, 4):
                yield Event("step", f"debating step {d['step']} ({d['what']}), round {rnd}")
                votes = []
                for m, lab in ((a, labels[0]), (b, labels[1])):
                    prompt = debate_prompt(question, d, texts, history)
                    try:
                        with TELEMETRY.context(purpose="debate", member=lab):
                            reply = _json_blob(_model_text(m, prompt)) or {}
                    except Exception as e:  # noqa: BLE001 - a model that can't answer gives no vote
                        reply = {"error": _one_line(e)}
                    votes.append((lab, reply, vote_supported(reply, d, texts)))
                    TELEMETRY.model("council", f"Step {d['step']} round {rnd}: {lab} chose version "
                                    f"{reply.get('keep')}" + ("" if votes[-1][2] else " (quote not on the page)"),
                                    step=d["step"], what=d["what"], round=rnd, member=lab, ballot=reply,
                                    supported=votes[-1][2])
                    history.append(f"{lab} chose version {reply.get('keep')} quoting {reply.get('quote')!r}")
                backed = {v[1].get("keep") for v in votes if v[2]}
                if len(backed) == 1:
                    keep = backed.pop()
                    lab = next(v for v in votes if v[2] and v[1].get("keep") == keep)
                    verdict = (keep, lab[1].get("quote", ""), rnd)
                    break
            va, vb = d["a"]["show"], d["b"]["show"]
            TELEMETRY.model("council", f"Step {d['step']} ({d['what']}): " + (
                f"settled in round {verdict[2]}, version {verdict[0]}" if verdict else "not settled after 3 rounds"),
                step=d["step"], what=d["what"], verdict=verdict and {"keep": verdict[0], "quote": verdict[1],
                                                                       "round": verdict[2]})
            if verdict is None:
                unresolved.append({"step": d["step"], "what": d["what"], "a": va, "b": vb,
                                   "a_page": d["a"].get("page"), "b_page": d["b"].get("page")})
                st = merged["steps"][d["step"] - 1] if d["step"] - 1 < len(merged["steps"]) else None
                if st is not None:
                    st["chips"] = (st.get("chips") or []) + [f"Models disagree: {va} vs {vb}"]
                continue
            keep, quote, rnd = verdict
            chosen = va if keep == 1 else vb
            resolved.append({"step": d["step"], "what": d["what"], "a": va, "b": vb, "chosen": chosen,
                             "quote": quote, "rounds": rnd})
            if keep == 2 and d["kind"] == "step":
                i = d["step"] - 1
                bs = d["b"]["raw"]
                merged["steps"][i].update({k: bs[k] for k in ("text", "chips", "detail", "page", "unverified") if k in bs})
            elif keep == 2 and d["kind"] == "value":
                merged["value"] = db.get("value", merged.get("value", ""))
        matched = {d["step"] for d in diffs}
        for i, _ in enumerate(merged.get("steps", []), 1):
            if i not in matched and i <= len(db.get("steps", [])):
                agreed.append(i)
        pages = lambda r: sorted(f"{f} p.{p}" for f, p in r)  # noqa: E731
        merged["sources"] = list({(s["file"], s["page"]): s for s in da.get("sources", []) + db.get("sources", [])}.values())
        merged["agreement"] = {"mode": "consensus", "models": list(labels), "read": [pages(read_a), pages(read_b)],
                               "agreed": agreed, "resolved": resolved, "unresolved": unresolved,
                               "notes": [f"{labels[1]} also listed: {s['title']}" for s in db.get("steps", [])[len(da.get("steps", [])):]][:3]}
        yield merged

    def _review(self, question: str, data: dict, b: "ChatModel", b_name: str) -> dict:
        """Review mode: the second model checks each value against the cited page; a correction is applied
        only when it quotes the page."""
        refs = [s["page"] for s in data.get("steps", []) if s.get("page")]
        texts = self._page_texts(refs)
        out = json.loads(json.dumps(data))
        prompt = review_prompt(question, data, texts)
        try:
            reply = _json_blob(_model_text(b, prompt)) or {}
        except Exception as e:  # noqa: BLE001
            out["agreement"] = {"mode": "review", "models": [b_name], "corrections": [],
                                "notes": [f"{b_name} couldn't check the answer: {_one_line(e)}"]}
            return out
        done = []
        for c in (reply.get("corrections") or [])[:10]:
            if not isinstance(c, dict):
                continue
            n, old, new, quote = c.get("step"), str(c.get("old") or ""), str(c.get("new") or ""), str(c.get("quote") or "")
            if not isinstance(n, int) or not 1 <= n <= len(out["steps"]) or not old or not new:
                continue
            st = out["steps"][n - 1]
            page = st.get("page") and texts.get((st["page"]["file"], st["page"]["page"]), "")
            if not page or not _quoted(quote, page) or new not in quote or old not in st["text"]:
                continue
            st["text"] = st["text"].replace(old, new)
            st["chips"] = [ch.replace(old, new) for ch in st.get("chips", [])]
            done.append({"step": n, "old": old, "new": new, "quote": quote})
        out["agreement"] = {"mode": "review", "models": [b_name], "corrections": done, "notes": []}
        return out


# ===== PERF =====
# Performance meter and stress test (roadmap v0.4 Stage 0). Fixed, seeded synthetic workloads, no answer keys:
# how fast each model loads, reads and writes on this PC, how far the hardware can be pushed and where it slows
# or breaks. Raw model numbers come from the engine or the provider directly, independent of the agent harness;
# the agent-run timing goes through the app's own loop and tools.
import random  # noqa: E402
import statistics  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

PERF_SEED = 42
PERF_TESTS = ("cold_load", "speed", "ramp", "context", "soak", "internals")
PERF_TEST_NAMES = {
    "cold_load": "Cold load", "speed": "Single-model speed", "ramp": "Concurrency ramp",
    "context": "Context stress", "soak": "Soak", "internals": "App internals"}
PERF_TEMP_LIMIT_C = 85  # any GPU at or above this aborts the run
PERF_CLOUD_TOKEN_CAP = 200_000  # cloud tokens (in + out) one run may spend; checked before start and while running
PERF_RAMP_PARALLEL = (1, 2, 4)  # parallel requests per local model in the ramp
PERF_CLOUD_URLS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com",
                   "gemini": "https://generativelanguage.googleapis.com"}
PERF_GPU_QUERY = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,"
                  "temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm",
                  "--format=csv,noheader,nounits"]

# Workloads: deterministic prompts (seeded), temperature 0, a fixed number of tokens to write. prompt_tokens is
# the target size of the prompt; the engine reports the real count.
PERF_WORKLOADS: list[dict] = [
    {"id": "short", "name": "Short prompt", "prompt_tokens": 64, "gen": 256},
    {"id": "long_4k", "name": "Long prompt 4k", "prompt_tokens": 4096, "gen": 128},
    {"id": "long_16k", "name": "Long prompt 16k", "prompt_tokens": 16384, "gen": 128},
    {"id": "long_32k", "name": "Long prompt 32k", "prompt_tokens": 32768, "gen": 128},
    {"id": "gen_1024", "name": "Long answer 1,024", "prompt_tokens": 64, "gen": 1024},
    {"id": "think_on", "name": "Thinking on", "prompt_tokens": 64, "gen": 512, "think": True},
    {"id": "think_off", "name": "Thinking off", "prompt_tokens": 64, "gen": 512, "think": False},
    {"id": "structured", "name": "Structured answer", "prompt_tokens": 128, "gen": 512, "format": "steps"},
]
PERF_WORKLOAD_IDS = tuple(w["id"] for w in PERF_WORKLOADS)
PERF_SHORT_PROMPT = ("Explain in as much detail as you can how a floating disc brake caliper works on a car: the "
                     "hydraulics, the guide pins, pad wear, the parking brake and common faults. Keep writing.")
PERF_STRUCTURED_PROMPT = ("Return JSON only: {\"title\": string, \"steps\": [{\"n\": number, \"text\": string}]}. "
                          "Give at least twelve detailed steps for replacing the front brake pads on a car.")
PERF_STEPS_SCHEMA = {
    "type": "object", "required": ["title", "steps"],
    "properties": {"title": {"type": "string"}, "steps": {"type": "array", "items": {
        "type": "object", "required": ["n", "text"],
        "properties": {"n": {"type": "integer"}, "text": {"type": "string"}}}}}}
PERF_SEARCH_QUERIES = ("brake caliper guide bolt torque", "remove front bumper cover", "door trim panel clips",
                       "headlight adjustment", "wiper motor removal", "cabin air filter", "battery removal",
                       "window regulator", "tail light bulb", "engine cover bolts")
_PERF_VOCAB = ("bolt", "nut", "torque", "caliper", "bracket", "harness", "connector", "sensor", "valve", "hose",
               "clamp", "seal", "gasket", "bearing", "housing", "cover", "panel", "clip", "screw", "washer",
               "remove", "install", "tighten", "loosen", "replace", "check", "inspect", "disconnect", "connect",
               "release", "the", "a", "and", "then", "from", "to", "with", "on", "under", "behind", "left", "right",
               "front", "rear", "upper", "lower", "inner", "outer", "engine", "gearbox", "steering", "suspension",
               "brake", "door", "bumper", "wheel", "hub", "pad", "disc", "fluid", "coolant", "oil", "filter",
               "pump", "relay", "fuse", "module", "control", "unit", "position", "carefully", "until", "fully")


def synthetic_text(tokens: int, seed: int = PERF_SEED) -> str:
    """Deterministic workshop-style text of about `tokens` tokens (English words run ~1.3 tokens each)."""
    rng = random.Random(seed * 1_000_003 + tokens)
    words, out = 0, []
    target = max(1, int(tokens / 1.3))
    while words < target:
        n = rng.randint(8, 16)
        s = " ".join(rng.choice(_PERF_VOCAB) for _ in range(n))
        out.append(s[0].upper() + s[1:] + ".")
        words += n
    return " ".join(out)


def perf_workload(wid: str) -> dict:
    for w in PERF_WORKLOADS:
        if w["id"] == wid:
            return w
    raise KeyError(wid)


def perf_prompt(w: dict) -> str:
    if w.get("format") == "steps":
        return PERF_STRUCTURED_PROMPT
    if w["prompt_tokens"] <= 128:
        return PERF_SHORT_PROMPT
    return ("Workshop notes:\n" + synthetic_text(w["prompt_tokens"] - 40)
            + "\n\nRewrite these notes as plain, numbered instructions. Write as much as you can.")


def _perf_num(v: str) -> float | None:
    v = v.strip()
    return float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v) else None


def parse_perf_gpus(text: str) -> list[dict]:
    """Rows of PERF_GPU_QUERY output -> one dict per GPU. Fields nvidia-smi can't read ([N/A]) are None."""
    rows: list[dict] = []
    for line in (text or "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 11 or not p[1]:
            continue
        rows.append({"index": int(_perf_num(p[0]) or 0), "uuid": p[1], "name": p[2],
                     "used_mb": _perf_num(p[3]), "total_mb": _perf_num(p[4]), "util": _perf_num(p[5]),
                     "temp": _perf_num(p[6]), "power_w": _perf_num(p[7]), "power_limit_w": _perf_num(p[8]),
                     "sm_mhz": _perf_num(p[9]), "sm_max_mhz": _perf_num(p[10])})
    return rows


def perf_gpus(run: Callable = subprocess.run) -> list[dict]:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        r = run(PERF_GPU_QUERY, capture_output=True, text=True, timeout=5, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_perf_gpus(r.stdout) if r.returncode == 0 else []


class CpuRam:
    """CPU load (since the previous sample) and RAM use, stdlib only: Win32 on Windows, /proc on Linux."""

    def __init__(self) -> None:
        self._prev: tuple[float, float] | None = None  # (busy, total) counters

    def _counters(self) -> tuple[float, float] | None:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None
            v = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime  # noqa: E731
            total = v(kern) + v(user)  # kernel time includes idle time
            return total - v(idle), total
        try:
            with open("/proc/stat", encoding="ascii") as f:
                nums = [float(x) for x in f.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        return sum(nums) - idle, sum(nums)

    @staticmethod
    def _ram() -> tuple[float | None, float | None]:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return None, None
            return (m.ullTotalPhys - m.ullAvailPhys) / 2**20, m.ullTotalPhys / 2**20
        try:
            info = {}
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    k, _, rest = line.partition(":")
                    info[k] = float(rest.split()[0]) / 1024
            return info["MemTotal"] - info.get("MemAvailable", info.get("MemFree", 0)), info["MemTotal"]
        except (OSError, ValueError, KeyError, IndexError):
            return None, None

    def sample(self) -> dict:
        cur = self._counters()
        cpu = None
        if cur and self._prev and cur[1] > self._prev[1]:
            cpu = round(100 * (cur[0] - self._prev[0]) / (cur[1] - self._prev[1]), 1)
        self._prev = cur
        used, total = self._ram()
        return {"cpu_pct": cpu, "ram_used_mb": None if used is None else round(used),
                "ram_total_mb": None if total is None else round(total)}


def perf_loaded(base: str | None, get: Callable = requests.get) -> list[dict]:
    """Models the engine holds in memory: name, GB in VRAM, total GB."""
    if not base:
        return []
    try:
        r = get(base.rstrip("/") + "/api/ps", timeout=3)
        r.raise_for_status()
        return [{"name": m.get("name") or m.get("model", ""), "vram_gb": round((m.get("size_vram") or 0) / 1e9, 2),
                 "size_gb": round((m.get("size") or 0) / 1e9, 2)} for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError, AttributeError):
        return []


@dataclass
class PerfCall:
    model: str
    provider: str  # "local" or a CLOUD_IDS entry
    workload: str
    ok: bool = True
    error: str = ""
    ttft_s: float | None = None  # wall clock, request sent -> first token (answer or thinking)
    total_s: float = 0.0
    load_s: float | None = None  # engine-reported model load inside this request
    prompt_tokens: int | None = None
    prompt_tps: float | None = None  # prompt reading speed (local engines report it; cloud does not)
    gen_tokens: int | None = None
    gen_tps: float | None = None
    think: bool | None = None  # thinking was requested and accepted
    json_ok: bool | None = None  # structured workload: the answer parsed as JSON
    started: float = 0.0  # epoch seconds
    first: float | None = None  # epoch seconds of the first token
    ended: float = 0.0

    def row(self) -> dict:
        d = asdict(self)
        for k in ("ttft_s", "total_s", "load_s", "prompt_tps", "gen_tps"):
            if isinstance(d[k], float):
                d[k] = round(d[k], 3 if k.endswith("_s") else 1)
        return d


def _perf_ns(v) -> float | None:
    return v / 1e9 if isinstance(v, (int, float)) and v > 0 else None


def _perf_json_ok(text: str) -> bool:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").split("\n", 1)[-1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        d = json.loads(t)
    except ValueError:
        return False
    return isinstance(d, dict) and isinstance(d.get("steps"), list) and len(d["steps"]) > 0


def perf_call_local(base: str, model: str, w: dict, num_ctx: int, *, messages: list[dict] | None = None,
                    stop: threading.Event | None = None, on_state: Callable[[str], None] | None = None,
                    post: Callable = requests.post, timeout: float = 1800) -> PerfCall:
    """One streamed /api/chat request to an Ollama-compatible engine, timed from the engine's own counters."""
    out = PerfCall(model, "local", w["id"], started=time.time())
    body = {"model": model, "stream": True, "keep_alive": -1,
            "messages": messages or [{"role": "user", "content": perf_prompt(w)}],
            "options": {"temperature": 0, "seed": PERF_SEED, "num_predict": w["gen"], "num_ctx": num_ctx}}
    if "think" in w:
        body["think"] = bool(w["think"])
        out.think = bool(w["think"])
    if w.get("format") == "steps":
        body["format"] = PERF_STEPS_SCHEMA
    t0 = time.perf_counter()
    text: list[str] = []
    try:
        for attempt in range(2):
            if on_state:
                on_state("reading prompt")
            r = post(base.rstrip("/") + "/api/chat", json=body, stream=True, timeout=timeout)
            if r.status_code >= 400:
                try:
                    msg = r.json().get("error", "") or f"HTTP {r.status_code}"
                except ValueError:
                    msg = f"HTTP {r.status_code}"
                r.close()
                if attempt == 0 and "think" in body and "think" in msg.lower():  # model can't think: run without
                    body.pop("think")
                    out.think = None
                    continue
                raise RuntimeError(msg)
            break
        with contextlib.closing(r):
            for line in r.iter_lines():
                if stop is not None and stop.is_set():
                    out.ok, out.error = False, "stopped"
                    break
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                m = d.get("message") or {}
                if out.ttft_s is None and (m.get("content") or m.get("thinking")):
                    out.ttft_s = time.perf_counter() - t0
                    out.first = time.time()
                    if on_state:
                        on_state("generating")
                text.append(m.get("content") or "")
                if d.get("done"):
                    out.load_s = _perf_ns(d.get("load_duration"))
                    out.prompt_tokens = d.get("prompt_eval_count")
                    pe, ge = _perf_ns(d.get("prompt_eval_duration")), _perf_ns(d.get("eval_duration"))
                    out.gen_tokens = d.get("eval_count")
                    if out.prompt_tokens and pe:
                        out.prompt_tps = out.prompt_tokens / pe
                    if out.gen_tokens and ge:
                        out.gen_tps = out.gen_tokens / ge
    except (requests.RequestException, ValueError, RuntimeError) as e:
        out.ok, out.error = False, _one_line(e)
    out.total_s = time.perf_counter() - t0
    out.ended = time.time()
    if out.ok and w.get("format") == "steps":
        out.json_ok = _perf_json_ok("".join(text))
    if on_state:
        on_state("idle")
    return out


def _perf_sse(r) -> Iterator[dict]:
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


def perf_call_cloud(provider: str, model: str, w: dict, key: str, *, base: str | None = None,
                    stop: threading.Event | None = None, post: Callable = requests.post,
                    timeout: float = CLOUD_TIMEOUT_S) -> PerfCall:
    """One streamed request straight to a cloud provider's API (no LiteLLM): time to first token, tokens in and
    out, and writing speed measured from the first to the last token."""
    out = PerfCall(model, provider, w["id"], started=time.time())
    base = (base or PERF_CLOUD_URLS[provider]).rstrip("/")
    prompt, gen, think = perf_prompt(w), int(w["gen"]), bool(w.get("think"))
    if provider == "openai":
        url, headers = base + "/v1/chat/completions", {"Authorization": f"Bearer {key}"}
        body: dict = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "seed": PERF_SEED,
                      "max_completion_tokens": gen, "messages": [{"role": "user", "content": prompt}]}
        if w.get("format") == "steps":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "steps", "schema": PERF_STEPS_SCHEMA}}
    elif provider == "anthropic":
        url = base + "/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = {"model": model, "stream": True, "max_tokens": gen, "messages": [{"role": "user", "content": prompt}]}
        if think:
            body.update(max_tokens=max(gen, 2048), thinking={"type": "enabled", "budget_tokens": 1024})
        else:
            body["temperature"] = 0
    else:  # gemini
        url = f"{base}/v1beta/models/{model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": key}
        cfg: dict = {"maxOutputTokens": gen, "temperature": 0, "seed": PERF_SEED}
        if w.get("format") == "steps":
            cfg["responseMimeType"] = "application/json"
        if "think" in w:
            cfg["thinkingConfig"] = {"includeThoughts": think}
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
    if "think" in w:
        out.think = think
    t0 = time.perf_counter()
    last: float | None = None
    text: list[str] = []
    try:
        r = post(url, json=body, headers=headers, stream=True, timeout=timeout)
        if r.status_code >= 400:
            try:
                j = r.json()
                err = j.get("error")
                msg = (err.get("message") if isinstance(err, dict) else err) or f"HTTP {r.status_code}"
            except ValueError:
                msg = f"HTTP {r.status_code}"
            raise RuntimeError(f"{CLOUD_PROVIDERS[provider].label}: {msg}")
        with contextlib.closing(r):
            for ev in _perf_sse(r):
                if stop is not None and stop.is_set():
                    out.ok, out.error = False, "stopped"
                    break
                piece = ""
                if provider == "openai":
                    for ch in ev.get("choices") or []:
                        dl = ch.get("delta") or {}
                        piece += (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                        text.append(dl.get("content") or "")
                    if ev.get("usage"):
                        out.prompt_tokens = ev["usage"].get("prompt_tokens")
                        out.gen_tokens = ev["usage"].get("completion_tokens")
                elif provider == "anthropic":
                    t = ev.get("type")
                    if t == "message_start":
                        out.prompt_tokens = ((ev.get("message") or {}).get("usage") or {}).get("input_tokens")
                    elif t == "content_block_delta":
                        dl = ev.get("delta") or {}
                        piece = dl.get("text") or dl.get("thinking") or ""
                        text.append(dl.get("text") or "")
                    elif t == "message_delta":
                        out.gen_tokens = (ev.get("usage") or {}).get("output_tokens")
                    elif t == "error":
                        raise RuntimeError((ev.get("error") or {}).get("message", "stream error"))
                else:
                    for c in ev.get("candidates") or []:
                        for p in (c.get("content") or {}).get("parts") or []:
                            piece += p.get("text") or ""
                            if not p.get("thought"):
                                text.append(p.get("text") or "")
                    u = ev.get("usageMetadata") or {}
                    if u:
                        out.prompt_tokens = u.get("promptTokenCount", out.prompt_tokens)
                        out.gen_tokens = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
                if piece:
                    now = time.perf_counter()
                    if out.ttft_s is None:
                        out.ttft_s = now - t0
                        out.first = time.time()
                    last = now
    except (requests.RequestException, RuntimeError) as e:
        out.ok, out.error = False, _one_line(e)
    out.total_s = time.perf_counter() - t0
    out.ended = time.time()
    if out.gen_tokens and out.ttft_s is not None and last is not None and last - t0 > out.ttft_s:
        out.gen_tps = out.gen_tokens / (last - t0 - out.ttft_s)
    if out.ok and w.get("format") == "steps":
        out.json_ok = _perf_json_ok("".join(text))
    return out


def perf_cold_load(base: str, model: str, num_ctx: int, *, post: Callable = requests.post,
                   get: Callable = requests.get) -> dict:
    """Unload `model`, then load it again and pin it: load time and the VRAM it takes."""
    base = base.rstrip("/")
    res = {"model": model, "ok": True, "error": "", "load_s": None, "wall_s": None, "vram_gb": None, "size_gb": None}
    try:
        post(base + "/api/generate", json={"model": model, "keep_alive": 0}, timeout=120)
        t0 = time.perf_counter()
        r = post(base + "/api/generate", json={"model": model, "keep_alive": -1, "options": {"num_ctx": num_ctx}},
                 timeout=1800)
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        if r.status_code >= 400:
            raise RuntimeError(r.json().get("error", f"HTTP {r.status_code}"))
        ld = _perf_ns(r.json().get("load_duration"))
        res["load_s"] = round(ld, 2) if ld else res["wall_s"]
        for m in perf_loaded(base, get):
            if m["name"] == model:
                res.update(vram_gb=m["vram_gb"], size_gb=m["size_gb"])
    except (requests.RequestException, ValueError, RuntimeError) as e:
        res.update(ok=False, error=_one_line(e))
    return res


@dataclass(frozen=True)
class PerfModel:
    name: str
    provider: str = "local"  # local | anthropic | openai | gemini

    @property
    def label(self) -> str:
        return self.name if self.provider == "local" else f"{self.provider}/{self.name}"

    @staticmethod
    def parse(spec: str) -> "PerfModel":
        """"qwen3:8b" (local) or "openai/gpt-5-mini" (cloud)."""
        head, sep, rest = spec.partition("/")
        if sep and head in CLOUD_IDS:
            return PerfModel(rest, head)
        return PerfModel(spec, "local")


class PerfAborted(Exception):
    pass


def _med(xs: list) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


def _p95(xs: list) -> float | None:
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    return round(xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))], 2) if xs else None


class StressTest:
    """One run of the chosen tests over the chosen models. run() blocks; call it in a thread and read
    `progress` from another. stop() ends it at the next request (streams are closed mid-answer)."""

    def __init__(self, *, base: str | None, models: list[PerfModel], tests: list[str], minutes: float = 5.0,
                 num_ctx: int = 32768, temp_limit: float = PERF_TEMP_LIMIT_C,
                 cloud_cap: int = PERF_CLOUD_TOKEN_CAP, cloud_ok: list[str] | None = None,
                 workloads: list[str] | None = None, keys: Callable[[str], str | None] = cloud_key,
                 cloud_urls: dict | None = None, library: "Library | None" = None,
                 gpus: Callable[[], list[dict]] | None = None, sysmeter: CpuRam | None = None,
                 ramp_parallel: tuple[int, ...] = PERF_RAMP_PARALLEL, sample_every: float = 1.0,
                 env: dict | None = None, settings: Settings | None = None) -> None:
        self.base = base.rstrip("/") if base else None
        self.models = list(dict.fromkeys(models))
        self.tests = [t for t in PERF_TESTS if t in tests]
        self.minutes = max(0.05, float(minutes))
        self.num_ctx = int(num_ctx)
        self.temp_limit = float(temp_limit)
        self.cloud_cap = int(cloud_cap)
        self.cloud_ok = set(cloud_ok or [])
        self.workloads = [w for w in PERF_WORKLOADS if w["id"] in (workloads or PERF_WORKLOAD_IDS)]
        self.keys = keys
        self.cloud_urls = cloud_urls or {}
        self.library = library
        self.gpus = gpus or (lambda: perf_gpus())
        self.sysmeter = sysmeter or CpuRam()
        self.ramp_parallel = tuple(ramp_parallel)
        self.sample_every = sample_every
        self.env = env or {}
        self.settings = settings
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.reason = ""
        self.cloud_used = 0
        self.samples: list[dict] = []
        self.calls: list[dict] = []
        self.results: dict = {}
        self.state: dict[str, str] = {m.label: "queued" for m in self.models}
        self.progress = {"phase": "", "step": 0, "of": 0, "log": [], "finished": False, "aborted": False,
                         "error": "", "report_id": None}
        self._loaded_before: set[str] = set()

    # ---- plan ----
    @property
    def local(self) -> list[PerfModel]:
        return [m for m in self.models if m.provider == "local"]

    @property
    def cloud(self) -> list[PerfModel]:
        return [m for m in self.models if m.provider != "local"]

    def _fits(self, w: dict) -> bool:
        return w["prompt_tokens"] + w["gen"] <= self.num_ctx * 0.95

    def _speed_workloads(self, cloud: bool) -> list[dict]:
        return [w for w in self.workloads if cloud or self._fits(w)]

    def _cloud_estimate(self) -> int:
        """Tokens (in + out) the planned cloud requests will use, at most."""
        if not self.cloud:
            return 0
        per_model = 0
        if "speed" in self.tests:
            per_model += sum(w["prompt_tokens"] + w["gen"] for w in self._speed_workloads(True))
        short = perf_workload("short")
        if "ramp" in self.tests:
            per_model += (short["prompt_tokens"] + short["gen"]) * (len(self.models) + 1)
        if "soak" in self.tests:  # one short request every ~10 s
            per_model += int(self.minutes * 6) * (short["prompt_tokens"] + short["gen"])
        return per_model * len(self.cloud)

    def plan(self) -> dict:
        problems: list[str] = []
        if not self.models and any(t in self.tests for t in ("cold_load", "speed", "ramp", "context", "soak")):
            problems.append("Pick at least one model.")
        if self.local and not self.base:
            problems.append("The engine isn't running, so local models can't be tested.")
        for m in self.cloud:
            if m.provider not in self.cloud_ok:
                problems.append(f"{CLOUD_PROVIDERS[m.provider].label} isn't switched on for this run.")
            elif not self.keys(m.provider):
                problems.append(f"No {CLOUD_PROVIDERS[m.provider].label} API key saved.")
        est = self._cloud_estimate()
        if est > self.cloud_cap:
            problems.append(f"Cloud tests would use about {est:,} tokens; the cap is {self.cloud_cap:,}. "
                            "Raise the cap or pick fewer cloud tests.")
        steps = [PERF_TEST_NAMES[t] for t in self.tests]
        skipped = [w["name"] for w in self.workloads if not self._fits(w)] if self.local else []
        return {"tests": steps, "models": [m.label for m in self.models], "cloud_tokens": est,
                "cloud_cap": self.cloud_cap, "skipped_local": skipped, "problems": problems,
                "minutes": self.minutes if "soak" in self.tests else 0}

    # ---- control ----
    def stop(self, reason: str = "Stopped.") -> None:
        if not self._stop.is_set():
            self.reason = reason
            self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def _check(self) -> None:
        if self._stop.is_set():
            raise PerfAborted(self.reason)

    def _log(self, text: str) -> None:
        TELEMETRY.app("perf", text)
        with self._lock:
            self.progress["log"].append(f"{time.strftime('%H:%M:%S')}  {text}")
            del self.progress["log"][:-200]

    def _set(self, label: str, state: str) -> None:
        with self._lock:
            self.state[label] = state

    def _watch(self) -> None:
        """Hardware samples once a second; aborts the run when a GPU reaches the temperature limit."""
        while not self.progress["finished"]:
            gpus = self.gpus()
            s = {"t": round(time.time(), 1), "gpus": gpus, **self.sysmeter.sample()}
            with self._lock:
                self.samples.append(s)
            hot = [g for g in gpus if g.get("temp") is not None and g["temp"] >= self.temp_limit]
            if hot:
                g = hot[0]
                self.stop(f"GPU {g['index']} ({g['name']}) reached {g['temp']:.0f} °C; the limit is "
                          f"{self.temp_limit:.0f} °C. Run stopped to protect the card.")
            if self._stop.wait(self.sample_every):
                if self.progress["finished"]:
                    return
                time.sleep(self.sample_every)

    # ---- requests ----
    def _call(self, m: PerfModel, w: dict, *, messages: list[dict] | None = None, test: str) -> PerfCall:
        self._check()
        if m.provider == "local":
            c = perf_call_local(self.base, m.name, w, self.num_ctx, messages=messages, stop=self._stop,
                                on_state=lambda s: self._set(m.label, s))
        else:
            need = w["prompt_tokens"] + w["gen"]
            with self._lock:
                over = self.cloud_used + need > self.cloud_cap
            if over:
                c = PerfCall(m.name, m.provider, w["id"], ok=False, error="cloud token cap reached",
                             started=time.time(), ended=time.time())
            else:
                self._set(m.label, "waiting for provider")
                c = perf_call_cloud(m.provider, m.name, w, self.keys(m.provider) or "",
                                    base=self.cloud_urls.get(m.provider), stop=self._stop)
                with self._lock:
                    self.cloud_used += (c.prompt_tokens or 0) + (c.gen_tokens or 0) or need
                self._set(m.label, "idle")
        row = c.row()
        row.update(test=test, label=m.label)
        # The same record goes to the Models log (purpose "stress test") and into this run's report.
        TELEMETRY.emit("models", "info" if c.ok or c.error == "stopped" else "error", "request",
                       f"{m.label} · {w['name']}: " + (f"{c.gen_tps:.1f} tokens/s writing" if c.gen_tps
                                                       else (c.error or "done")), {"purpose": "stress test", **row})
        with self._lock:
            self.calls.append(row)
        if not c.ok and c.error != "stopped":
            self._log(f"{m.label} · {w['name']}: {c.error}")
        self._check()
        return c

    # ---- tests ----
    def _t_cold_load(self) -> dict:
        rows = []
        for m in self.local:
            self._check()
            self._set(m.label, "loading")
            self._log(f"Cold load {m.label}…")
            r = perf_cold_load(self.base, m.name, self.num_ctx)
            self._set(m.label, "idle")
            rows.append(r)
            self._log(f"{m.label}: loaded in {r['load_s']} s, {r['vram_gb']} GB in VRAM" if r["ok"]
                      else f"{m.label}: load failed: {r['error']}")
        return {"rows": rows}

    def _t_speed(self) -> dict:
        rows = []
        for m in self.models:
            for w in self._speed_workloads(m.provider != "local"):
                self._log(f"{m.label} · {w['name']}…")
                c = self._call(m, w, test="speed")
                rows.append({**c.row(), "label": m.label, "name": w["name"]})
            skipped = [w["name"] for w in self.workloads if m.provider == "local" and not self._fits(w)]
            if skipped:
                self._log(f"{m.label}: skipped {', '.join(skipped)} (context is {self.num_ctx:,} tokens)")
        app_rows = []
        if self.settings is not None and self.library is not None and self.library.page_counts():
            for m in self.local:  # the app's real answer path (harness + step-card JSON), local models
                self._check()
                self._log(f"{m.label} · App answer (step cards through the agent)…")
                self._set(m.label, "generating")
                r = perf_app_answer(self.library, self.settings, self.base, m.name)
                self._set(m.label, "idle")
                app_rows.append({**r, "label": m.label})
                if not r["ok"]:
                    self._log(f"{m.label} · App answer: {r['error']}")
        return {"rows": rows, "app": app_rows}

    def _parallel(self, jobs: list[tuple[PerfModel, dict]], test: str) -> tuple[list[PerfCall], float]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
            futs = [ex.submit(self._call, m, w, test=test) for m, w in jobs]
            out = []
            for f in futs:
                try:
                    out.append(f.result())
                except PerfAborted:
                    pass
        self._check()
        return out, time.perf_counter() - t0

    @staticmethod
    def _overlap(a: PerfCall, b: PerfCall) -> bool:
        """True when the two requests were writing at the same time."""
        if not (a.first and b.first):
            return False
        return max(a.first, b.first) < min(a.ended, b.ended)

    def _t_ramp(self) -> dict:
        short = perf_workload("short")
        steps = []
        for n in range(1, len(self.models) + 1):
            group = self.models[:n]
            self._log(f"Ramp: {n} model{'s' if n > 1 else ''} at once…")
            calls, wall = self._parallel([(m, short) for m in group], "ramp")
            per = {c.provider + "/" + c.model if c.provider != "local" else c.model: c for c in calls}
            steps.append({"models": n, "wall_s": round(wall, 2),
                          "aggregate_tps": round(sum(c.gen_tps or 0 for c in calls), 1),
                          "errors": sum(not c.ok for c in calls),
                          "per_model": [{"label": k, "gen_tps": c.gen_tps and round(c.gen_tps, 1),
                                         "ttft_s": c.ttft_s and round(c.ttft_s, 2), "ok": c.ok, "error": c.error}
                                        for k, c in per.items()]})
        parallel = []
        for m in self.local:
            base_tps = None
            for k in self.ramp_parallel:
                self._log(f"Ramp: {m.label} with {k} request{'s' if k > 1 else ''} at once…")
                calls, wall = self._parallel([(m, short)] * k, "ramp")
                tps = [c.gen_tps for c in calls if c.gen_tps]
                per_req = _med(tps)
                if k == 1:
                    base_tps = per_req
                parallel.append({"label": m.label, "parallel": k, "wall_s": round(wall, 2),
                                 "aggregate_tps": round(sum(tps), 1), "per_request_tps": per_req,
                                 "ttft_s": _med([c.ttft_s for c in calls]),
                                 "slowdown": round(base_tps / per_req, 2) if base_tps and per_req else None,
                                 "errors": sum(not c.ok for c in calls)})
        r1 = None
        if len(self.local) >= 2 and len(self.cloud) >= 2:
            self._log("R1 check: 2 local + 2 cloud models at once…")
            group = self.local[:2] + self.cloud[:2]
            calls, wall = self._parallel([(m, short) for m in group], "r1")
            loc = [c for c in calls if c.provider == "local"]
            ok_all = len(calls) == 4 and all(c.ok for c in calls)
            together = len(loc) == 2 and self._overlap(loc[0], loc[1])
            why = ("All four answered; the two local models wrote at the same time." if ok_all and together else
                   "A request failed: " + "; ".join(f"{c.model}: {c.error}" for c in calls if not c.ok) if not ok_all
                   else "The two local models took turns instead of running together (they may not fit in VRAM "
                        "at once, or the engine runs one request at a time).")
            r1 = {"pass": ok_all and together, "why": why, "wall_s": round(wall, 2),
                  "calls": [c.row() for c in calls]}
            self._log(("R1 PASS: " if r1["pass"] else "R1 FAIL: ") + why)
        return {"steps": steps, "parallel": parallel, "r1": r1}

    def _t_context(self) -> dict:
        out = []
        for m in self.local:
            self._log(f"Context stress {m.label}…")
            messages: list[dict] = []
            turns = []
            for i in range(64):
                messages.append({"role": "user", "content": synthetic_text(1000, PERF_SEED + i)
                                 + "\n\nSummarise the notes so far in two sentences."})
                c = self._call(m, {"id": "context", "name": "Context turn", "prompt_tokens": 0, "gen": 64},
                               messages=messages, test="context")
                turns.append({"turn": i + 1, "prompt_tokens": c.prompt_tokens, "prompt_tps": c.prompt_tps and
                              round(c.prompt_tps, 1), "gen_tps": c.gen_tps and round(c.gen_tps, 1),
                              "ttft_s": c.ttft_s and round(c.ttft_s, 2), "ok": c.ok, "error": c.error})
                if not c.ok or (c.prompt_tokens or 0) >= self.num_ctx * 0.9:
                    break
                messages.append({"role": "assistant", "content": "Noted."})
            out.append({"label": m.label, "turns": turns,
                        "max_prompt_tokens": max((t["prompt_tokens"] or 0 for t in turns), default=0)})
        return {"models": out}

    def _t_soak(self) -> dict:
        end = time.time() + self.minutes * 60
        first_sample = len(self.samples)
        loads = [perf_workload("short")] + [w for w in self.workloads if w["id"] == "long_4k" and self._fits(w)]
        counts: dict[str, list[int]] = {m.label: [0, 0] for m in self.models}  # [requests, errors]

        def loop(m: PerfModel) -> None:
            i = 0
            while time.time() < end and not self._stop.is_set():
                w = loads[i % len(loads)] if m.provider == "local" else loads[0]
                try:
                    c = self._call(m, w, test="soak")
                except PerfAborted:
                    return
                counts[m.label][0] += 1
                counts[m.label][1] += not c.ok
                i += 1
                if m.provider != "local":  # keep cloud spend low: one request every ~10 s
                    self._stop.wait(10)

        self._log(f"Soak for {self.minutes:g} min…")
        with ThreadPoolExecutor(max_workers=max(1, len(self.models))) as ex:
            list(ex.map(loop, self.models))
        self._check()
        samples = self.samples[first_sample:]
        gpus: dict[int, dict] = {}
        for s in samples:
            for g in s["gpus"]:
                gpus.setdefault(g["index"], {"name": g["name"], "temps": [], "sm": [], "used": []})
                gpus[g["index"]]["temps"].append(g.get("temp"))
                gpus[g["index"]]["sm"].append(g.get("sm_mhz"))
                gpus[g["index"]]["used"].append(g.get("used_mb"))
        hw = []
        for idx, g in sorted(gpus.items()):
            sm = [x for x in g["sm"] if x]
            n = max(1, len(sm) // 6)
            early, late = (_med(sm[:n]), _med(sm[-n:])) if sm else (None, None)
            used = [x for x in g["used"] if x is not None]
            hw.append({"index": idx, "name": g["name"], "max_temp": max((t for t in g["temps"] if t is not None),
                                                                        default=None),
                       "sm_start": early, "sm_end": late,
                       "throttled": bool(early and late and late < early * 0.9),
                       "vram_creep_mb": round(used[-1] - used[0]) if len(used) > 1 else None})
        return {"minutes": self.minutes, "requests": {k: v[0] for k, v in counts.items()},
                "errors": {k: v[1] for k, v in counts.items()}, "gpus": hw}

    def _t_internals(self) -> dict:
        res: dict = {}
        lib = self.library
        import pymupdf as fitz

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "sample.pdf"
            make_sample_pdf(pdf)
            t0 = time.perf_counter()
            pages = list(extract_pages(pdf, "sample.pdf"))
            res["ingest_pages_per_s"] = round(len(pages) / max(time.perf_counter() - t0, 1e-6), 2)
        if lib is None or not lib.page_counts():
            res["note"] = "No manuals indexed: library timings skipped."
            return res
        if hasattr(lib, "_cache"):
            lib._cache = None  # time the first search of a session, cache build included
        t0 = time.perf_counter()
        lib.search(PERF_SEARCH_QUERIES[0])
        res["first_search_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        times = []
        for q in PERF_SEARCH_QUERIES:
            t0 = time.perf_counter()
            lib.search(q)
            times.append((time.perf_counter() - t0) * 1000)
        res["search_ms_median"], res["search_ms_p95"] = _med(times), _p95(times)
        file, n = max(lib.page_counts().items(), key=lambda kv: kv[1])
        renders, ocrs = [], []
        with fitz.open(lib.pdf_path(file)) as doc:
            for p in range(min(5, n)):
                t0 = time.perf_counter()
                png = doc[p].get_pixmap(dpi=200).tobytes("png")
                renders.append((time.perf_counter() - t0) * 1000)
                if p < 2:
                    t0 = time.perf_counter()
                    ocr_png(png)
                    ocrs.append((time.perf_counter() - t0) * 1000)
        res["render_ms_median"], res["ocr_ms_median"] = _med(renders), _med(ocrs)
        figs = []
        with fitz.open(lib.pdf_path(file)) as doc:
            for p in range(min(3, n)):
                t0 = time.perf_counter()
                parse_legend(doc[p], figure_boxes(doc[p], ocr_png))
                figs.append((time.perf_counter() - t0) * 1000)
        res["figure_ms_median"] = _med(figs)
        t0, got = time.perf_counter(), []  # indexing speed on the owner's own manual: first 10 pages
        for pg in extract_pages(lib.pdf_path(file), file):
            got.append(pg)
            if len(got) >= 10:
                break
        res["ingest_owner_pages_per_s"] = round(len(got) / max(time.perf_counter() - t0, 1e-6), 2)
        texts = [c.text for pg in got for c in chunk_page(pg)]
        if texts:
            t0 = time.perf_counter()
            lib.embedder.embed_docs(texts)
            res["embed_chunks_per_s"] = round(len(texts) / max(time.perf_counter() - t0, 1e-6), 1)
        res["agent_run"] = perf_agent_run(lib)
        return res

    # ---- run ----
    def run(self) -> dict:
        started = time.time()
        problems = self.plan()["problems"]
        self._loaded_before = {m["name"] for m in perf_loaded(self.base)}
        watcher = threading.Thread(target=self._watch, name="perf-watch", daemon=True)
        if problems:
            self.progress.update(finished=True, aborted=True, error=" ".join(problems))
            return self._report(started)
        watcher.start()
        self.progress["of"] = len(self.tests)
        TELEMETRY.app("perf", "Stress test started", tests=self.tests, models=[m.label for m in self.models],
                      minutes=self.minutes, num_ctx=self.num_ctx, temp_limit=self.temp_limit, cloud_cap=self.cloud_cap)
        try:
            for i, t in enumerate(self.tests, 1):
                self._check()
                self.progress.update(phase=PERF_TEST_NAMES[t], step=i)
                self._log(f"— {PERF_TEST_NAMES[t]} —")
                self.results[t] = getattr(self, f"_t_{t}")()
        except PerfAborted as e:
            self.progress.update(aborted=True, error=str(e) or "Stopped.")
            self._log(str(e) or "Stopped.")
        except Exception as e:  # noqa: BLE001 - shown to the owner, run report still saved
            TELEMETRY.error("perf", f"Stress test failed: {_one_line(e)}", e)
            self.progress.update(aborted=True, error=_one_line(e))
            self._log("Error: " + _one_line(e))
        finally:
            for label in self.state:
                self._set(label, "idle")
            self._unload_new()
            self.progress["finished"] = True
            self._stop.set()  # wakes the watcher
        return self._report(started)

    def _unload_new(self) -> None:
        """Unload local models this run loaded, so VRAM goes back to what it was."""
        if not self.base:
            return
        for m in perf_loaded(self.base):
            if m["name"] not in self._loaded_before and any(x.name == m["name"] for x in self.local):
                with contextlib.suppress(requests.RequestException):
                    requests.post(self.base + "/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30)

    def _report(self, started: float) -> dict:
        summary = []
        for m in self.models:
            mine = [c for c in self.calls if c["label"] == m.label and c["ok"]]
            load = next((r["load_s"] for r in (self.results.get("cold_load") or {}).get("rows", [])
                         if r["model"] == m.name and r["ok"]), None)
            gen = _med([c["gen_tps"] for c in mine])
            summary.append({"label": m.label, "provider": m.provider, "load_s": load,
                            "ttft_s": _med([c["ttft_s"] for c in mine if c["test"] == "speed"]),
                            "prompt_tps": _med([c["prompt_tps"] for c in mine]), "gen_tps": gen,
                            "score": gen, "requests": len([c for c in self.calls if c["label"] == m.label]),
                            "errors": len([c for c in self.calls if c["label"] == m.label and not c["ok"]])})
        return {"format": "smolagent-perf", "version": 1, "started": started, "ended": time.time(),
                "aborted": self.progress["aborted"], "error": self.progress["error"],
                "tests": self.tests, "models": [m.label for m in self.models], "num_ctx": self.num_ctx,
                "temp_limit": self.temp_limit, "cloud_cap": self.cloud_cap, "cloud_used": self.cloud_used,
                "env": self.env, "summary": summary, "results": self.results, "calls": self.calls,
                "samples": self.samples}


def perf_agent_run(library: "Library") -> dict:
    """The app's own loop and tools with a model that answers instantly: loop overhead and each tool's time."""
    counts = library.page_counts()
    if not counts:
        return {"note": "no manuals"}
    file, n = max(counts.items(), key=lambda kv: kv[1])
    pages = [p for p in (1, 2, 3) if p <= n]
    tool_ms: dict[str, list[float]] = {}
    script = [("search", {"query": "brake caliper guide bolt"})]
    script += [("read_page", {"file": file, "page": p}) for p in pages]

    class Scripted(Backend):  # a fixed tool sequence, no inference
        def __init__(self) -> None:
            super().__init__()
            self.i = 0

        def _stream(self, model, messages, tools, think, fmt, options, stop):
            if self.i < len(script):
                name, args = script[self.i]
                self.i += 1
                yield Delta("tool_calls", tool_calls=[{"id": f"p{self.i}", "name": name, "arguments": args}])
            else:
                yield Delta("content", "done")
            yield Delta("done")

    loop = OwnLoop(store_tools(library))
    for tool in loop.tools.values():
        orig = tool.run

        def timed(args, ctx, _o=orig, _n=tool.name):
            t0 = time.perf_counter()
            try:
                return _o(args, ctx)
            finally:
                tool_ms.setdefault(_n, []).append((time.perf_counter() - t0) * 1000)

        tool.run = timed
    t0 = time.perf_counter()
    try:
        for ev in loop.run(ChatModel(Scripted(), "perf-scripted"), [{"role": "user", "content": "perf"}],
                           Budget(max_tool_calls=None)):
            if ev.kind == "error":
                return {"error": ev.text}
    except Exception as e:  # noqa: BLE001
        return {"error": _one_line(e)}
    total = (time.perf_counter() - t0) * 1000
    tools_total = sum(sum(v) for v in tool_ms.values())
    return {"total_ms": round(total, 1), "tools_ms": {k: _med(v) for k, v in tool_ms.items()},
            "loop_overhead_ms": round(max(0.0, total - tools_total), 1)}


PERF_APP_QUESTION = "How do I replace the front brake pads? Give the steps and the torque values."


def structured_answer(library: "Library", model: "ChatModel", harness: str, question: str,
                      stop: threading.Event | None = None) -> dict:
    """One structured answer through the app's real path (the agent loop, the backend, step-card JSON and the
    format pass): wall time, model requests and whether the step cards came out schema-valid. Used by the stress
    test (one harness) and the bake-off (each harness)."""
    out = {"model": model.model, "harness": harness, "ok": True, "error": "", "wall_s": None, "agent_steps": None,
           "json_ok": None, "answer_steps": None}
    t0 = time.perf_counter()
    try:
        loop = build_agent(library, model, structured=True, harness=harness)
        raw, read, requests_ = "", set(), 0
        for ev in loop.run(model, [{"role": "user", "content": question}], loop_budget(model), stop):
            if ev.kind == "error":
                raise ev.data.get("exception") or RuntimeError(ev.text)
            if ev.kind == "usage":
                requests_ += 1
            if ev.kind == "answer":
                raw, read = ev.text, set(ev.data.get("read") or ())
        blob = _json_blob(raw)
        if blob is None or not (blob.get("steps") or blob.get("kind")):
            raw = model.complete(FORMAT_PROMPT.format(question=question, answer=raw[:12000]),
                                 fmt=ANSWER_SCHEMA, think=False, purpose="format")
            requests_ += 1
        parsed = parse_answer(raw, library.page_counts(), read)
        out.update(json_ok=bool(parsed.get("structured")), answer_steps=len(parsed.get("steps") or []),
                   agent_steps=requests_)
    except Exception as e:  # noqa: BLE001 - recorded in the report
        out.update(ok=False, error=_one_line(e))
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


def perf_app_answer(library: "Library", s: Settings, base: str, model: str) -> dict:
    """One structured answer through the app's real path with the harness picked in Settings. Stage 0 measured
    the v0.3 path here."""
    s2 = replace(s, provider="ollama", ollama_url=base, thorough_provider="local", thorough_model=model,
                 thorough_think=False)
    try:
        cm = build_model(s2, "thorough", engine_url=base, can_think=False)
    except Exception as e:  # noqa: BLE001 - recorded in the report
        return {"model": model, "harness": s.harness, "ok": False, "error": _one_line(e), "wall_s": 0.0,
                "agent_steps": None, "json_ok": None, "answer_steps": None}
    out = structured_answer(library, cm, s.harness, PERF_APP_QUESTION)
    out["model"] = model
    return out


def perf_root() -> Path:
    p = data_dir() / "perf"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_perf_report(report: dict, root: Path | None = None) -> str:
    """Write report.json + report.html into a new run folder; returns the run id (the folder name)."""
    root = root or perf_root()
    rid = datetime.fromtimestamp(report.get("started") or time.time()).strftime("%Y-%m-%d_%H-%M-%S")
    d = root / rid
    n = 1
    while d.exists():
        n += 1
        d = root / f"{rid}_{n}"
    d.mkdir(parents=True)
    if report.get("kind") == "bakeoff":  # T2.2: perf/<run>/bakeoff.json + bakeoff.html
        (d / "bakeoff.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")
        (d / "bakeoff.html").write_text(bakeoff_report_html(report), "utf-8")
        return d.name
    (d / "report.json").write_text(json.dumps(report, indent=1), "utf-8")
    (d / "report.html").write_text(perf_report_html(report), "utf-8")
    return d.name


def perf_report_file(rid: str, root: Path | None = None) -> Path | None:
    """The HTML page of a stress-test or bake-off run, or None."""
    if not re.fullmatch(r"[0-9_-]{10,40}", rid or ""):
        return None
    d = (root or perf_root()) / rid
    for name in ("report.html", "bakeoff.html"):
        if (d / name).is_file():
            return d / name
    return None


def list_perf_runs(root: Path | None = None) -> list[dict]:
    root = root or perf_root()
    out = []
    for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        f = d / "report.json" if (d / "report.json").is_file() else d / "bakeoff.json"
        try:
            r = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": d.name, "kind": r.get("kind", "stress"), "started": r.get("started"),
                    "tests": r.get("tests", []), "models": r.get("models", []), "aborted": r.get("aborted"),
                    "error": r.get("error", ""), "summary": r.get("summary", []),
                    **({"loops": [x.get("label") for x in r.get("rows") or []]} if r.get("kind") == "bakeoff" else {})})
    return out


def _h(v) -> str:
    import html as _html

    return _html.escape("" if v is None else str(v))


def _svg_lines(series: dict[str, list[tuple[float, float]]], w: int = 640, h: int = 180, xl: str = "",
               yl: str = "") -> str:
    pts = [p for s in series.values() for p in s if p[1] is not None]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y1 = max(p[1] for p in pts) or 1
    x1 = x1 if x1 > x0 else x0 + 1
    colors = ("#2f6fde", "#d9822b", "#2e9e6a", "#b4457f", "#7a5af8", "#8a8f98")
    out = [f'<svg viewBox="0 0 {w} {h + 30}" width="100%" role="img" aria-label="{_h(yl)}">',
           f'<line x1="40" y1="{h}" x2="{w}" y2="{h}" stroke="#bbb"/><line x1="40" y1="0" x2="40" y2="{h}" '
           f'stroke="#bbb"/><text x="0" y="12" font-size="11">{y1:.0f}</text>'
           f'<text x="44" y="{h + 14}" font-size="11">{_h(xl)}</text>']
    for i, (name, s) in enumerate(series.items()):
        c = colors[i % len(colors)]
        pp = " ".join(f"{40 + (x - x0) / (x1 - x0) * (w - 50):.1f},{h - (y or 0) / y1 * (h - 10):.1f}"
                      for x, y in s if y is not None)
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{pp}"/>'
                   f'<text x="{60 + i * 150}" y="{h + 28}" font-size="11" fill="{c}">{_h(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def perf_report_html(r: dict) -> str:
    """One self-contained page: summary per model, then each test."""
    def table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
        if not rows:
            return "<p class=m>Nothing recorded.</p>"
        head = "".join(f"<th>{_h(t)}</th>" for _, t in cols)
        body = "".join("<tr>" + "".join(f"<td>{_h(row.get(k))}</td>" for k, _ in cols) + "</tr>" for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    when = datetime.fromtimestamp(r.get("started") or 0).strftime("%Y-%m-%d %H:%M")
    res = r.get("results", {})
    parts = [f"<h1>SmolAgent performance report</h1><p class=m>{_h(when)} · tests: "
             f"{_h(', '.join(PERF_TEST_NAMES.get(t, t) for t in r.get('tests', [])))} · context "
             f"{r.get('num_ctx'):,} tokens · cloud tokens used {r.get('cloud_used', 0):,}</p>"]
    if r.get("aborted"):
        parts.append(f"<p class=bad>Run ended early: {_h(r.get('error'))}</p>")
    env = r.get("env") or {}
    if env:
        parts.append("<p class=m>" + " · ".join(f"{_h(k)}: {_h(v)}" for k, v in env.items()) + "</p>")
    parts.append("<h2>Summary</h2><p class=m>Score = median writing speed (tokens/s) over every request that ran."
                 "</p>" + table(r.get("summary", []), [("label", "Model"), ("load_s", "Load s"),
                                                        ("ttft_s", "First token s"), ("prompt_tps", "Reading tok/s"),
                                                        ("gen_tps", "Writing tok/s"), ("score", "Score"),
                                                        ("requests", "Requests"), ("errors", "Errors")]))
    if "cold_load" in res:
        parts.append("<h2>Cold load</h2>" + table(res["cold_load"]["rows"], [
            ("model", "Model"), ("load_s", "Load s"), ("wall_s", "Wall s"), ("vram_gb", "VRAM GB"),
            ("size_gb", "Size GB"), ("error", "Error")]))
    if "speed" in res:
        parts.append("<h2>Single-model speed</h2>" + table(res["speed"]["rows"], [
            ("label", "Model"), ("name", "Workload"), ("ttft_s", "First token s"), ("prompt_tokens", "Prompt tok"),
            ("prompt_tps", "Reading tok/s"), ("gen_tokens", "Written tok"), ("gen_tps", "Writing tok/s"),
            ("think", "Thinking"), ("json_ok", "Valid JSON"), ("error", "Error")]))
        if res["speed"].get("app"):
            parts.append("<h3>App answer: step cards through the agent loop</h3>" + table(res["speed"]["app"], [
                ("label", "Model"), ("wall_s", "Wall s"), ("agent_steps", "Agent steps"), ("json_ok", "Valid JSON"),
                ("answer_steps", "Steps in answer"), ("error", "Error")]))
    if "ramp" in res:
        rp = res["ramp"]
        parts.append("<h2>Concurrency ramp</h2>" + table(rp["steps"], [
            ("models", "Models at once"), ("wall_s", "Wall s"), ("aggregate_tps", "Total tok/s"),
            ("errors", "Errors")]))
        if rp.get("parallel"):
            parts.append("<h3>Parallel requests per model</h3>" + table(rp["parallel"], [
                ("label", "Model"), ("parallel", "Requests at once"), ("aggregate_tps", "Total tok/s"),
                ("per_request_tps", "Per request tok/s"), ("slowdown", "Slowdown ×"), ("ttft_s", "First token s"),
                ("errors", "Errors")]))
        if rp.get("r1"):
            parts.append(f"<h3>R1 check: 2 local + 2 cloud at once</h3><p class={'ok' if rp['r1']['pass'] else 'bad'}>"
                         f"{'PASS' if rp['r1']['pass'] else 'FAIL'}: {_h(rp['r1']['why'])}</p>")
    if "context" in res:
        parts.append("<h2>Context stress</h2><p class=m>Raw engine: the conversation grows until the context is "
                     "90% full. Compaction time is measured once the Stage 2 loop compacts history.</p>")
        series = {m["label"]: [(t["prompt_tokens"] or 0, t["gen_tps"]) for t in m["turns"]]
                  for m in res["context"]["models"]}
        parts.append(_svg_lines(series, xl="prompt tokens →", yl="writing tok/s"))
        for m in res["context"]["models"]:
            parts.append(f"<h3>{_h(m['label'])}</h3>" + table(m["turns"], [
                ("turn", "Turn"), ("prompt_tokens", "Prompt tok"), ("prompt_tps", "Reading tok/s"),
                ("gen_tps", "Writing tok/s"), ("ttft_s", "First token s"), ("error", "Error")]))
    if "soak" in res:
        s = res["soak"]
        parts.append(f"<h2>Soak ({s['minutes']:g} min)</h2>" + table(
            [{"label": k, "requests": v, "errors": s["errors"].get(k)} for k, v in s["requests"].items()],
            [("label", "Model"), ("requests", "Requests"), ("errors", "Errors")]) + table(s["gpus"], [
                ("index", "GPU"), ("name", "Name"), ("max_temp", "Max °C"), ("sm_start", "Clock start MHz"),
                ("sm_end", "Clock end MHz"), ("throttled", "Throttled"), ("vram_creep_mb", "VRAM creep MB")]))
    if "internals" in res:
        i = dict(res["internals"])
        ar = i.pop("agent_run", None)
        parts.append("<h2>App internals</h2>" + table([{"k": k, "v": v} for k, v in i.items()],
                                                     [("k", "Measure"), ("v", "Value")]))
        if isinstance(ar, dict):
            parts.append("<h3>Scripted agent run (no model time)</h3><p>" + _h(json.dumps(ar)) + "</p>")
    temps: dict[str, list[tuple[float, float]]] = {}
    t0 = r.get("started") or 0
    for s in r.get("samples", []):
        for g in s.get("gpus", []):
            temps.setdefault(f"GPU {g['index']} °C", []).append((s["t"] - t0, g.get("temp")))
    if temps:
        parts.append("<h2>GPU temperature during the run</h2>" + _svg_lines(temps, xl="seconds →", yl="°C"))
    css = ("body{font:14px/1.45 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d1f23}"
           "table{border-collapse:collapse;margin:8px 0 18px;width:100%}th,td{border:1px solid #ddd;padding:4px 8px;"
           "text-align:left;font-variant-numeric:tabular-nums}th{background:#f4f5f7}.m{color:#666}"
           ".ok{color:#1d7a46;font-weight:600}.bad{color:#b42318;font-weight:600}")
    return (f"<!doctype html><html><head><meta charset=utf-8><title>SmolAgent performance {when}</title>"
            f"<style>{css}</style></head><body>{''.join(parts)}</body></html>")


class PerfMeter:
    """The live meter in Settings → Performance: samples once a second while someone is looking (stops 30 s
    after the last read), keeps 15 minutes."""

    def __init__(self, base: Callable[[], str | None], gpus: Callable[[], list[dict]] | None = None) -> None:
        self.base, self.gpus = base, gpus or (lambda: perf_gpus())
        self.sys = CpuRam()
        self.hist: list[dict] = []
        self._last_read = 0.0
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _loop(self) -> None:
        n = 0
        while time.monotonic() - self._last_read < 30:
            s = {"t": round(time.time(), 1), "gpus": self.gpus(), **self.sys.sample()}
            if n % 2 == 0:
                s["models"] = perf_loaded(self.base())
            with self._lock:
                self.hist.append(s)
                del self.hist[:-900]
            n += 1
            time.sleep(1)
        self._thread = None

    def read(self, since: float = 0.0) -> list[dict]:
        self._last_read = time.monotonic()
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="perf-meter", daemon=True)
            self._thread.start()
        with self._lock:
            return [s for s in self.hist if s["t"] > since]


class PerfControl:
    """Settings → Performance: the live meter and one stress test at a time (roadmap v0.4 Stage 0)."""

    def __init__(self, core: "Core") -> None:
        self.core = core
        self.meter = PerfMeter(core._base_url)
        self.test: "StressTest | Bakeoff | None" = None

    @property
    def busy(self) -> bool:
        return self.test is not None and not self.test.progress.get("saved")

    def build(self, req: dict) -> StressTest:
        s = self.core.get_settings()
        models = [PerfModel.parse(str(x).strip()) for x in (req.get("models") or []) if str(x).strip()][:12]
        tests = [t for t in (req.get("tests") or []) if t in PERF_TESTS]
        wl = [w for w in (req.get("workloads") or []) if w in PERF_WORKLOAD_IDS] or None

        def num(key: str, default: float) -> float:
            try:
                return float(req.get(key) if req.get(key) not in (None, "") else default)
            except (TypeError, ValueError):
                return default

        env = {"platform": sys.platform, "backend": s.provider, "context": s.num_ctx, "kv cache": s.kv_cache,
               "gpus": ", ".join(g.name for g in self.core.gpus()) or ("CPU only" if s.cpu_only else "none")}
        return StressTest(base=self.core._base_url(), models=models, tests=tests,
                          minutes=num("minutes", s.perf_soak_minutes), num_ctx=s.num_ctx,
                          temp_limit=num("temp_limit", s.perf_temp_limit),
                          cloud_cap=int(num("cloud_cap", s.perf_cloud_cap)),
                          cloud_ok=[p for p in (req.get("cloud_ok") or []) if p in CLOUD_IDS], workloads=wl,
                          library=self.core.library, env=env, settings=s)

    def plan(self, req: dict) -> dict:
        return self.build(req).plan()

    def start(self, req: dict, root: Path | None = None) -> str | None:
        """Starts a run in the background; returns a message instead when it can't start."""
        if self.busy:
            return "A stress test is already running."
        t = self.build(req)
        problems = t.plan()["problems"]
        if problems:
            return " ".join(problems)
        self.test = t

        def run() -> None:
            report = t.run()
            try:
                t.progress["report_id"] = save_perf_report(report, root)
            except OSError as e:
                t.progress["error"] = (t.progress["error"] + " " if t.progress["error"] else "") + \
                    f"Report not saved: {_one_line(e)}"
            t.progress["saved"] = True

        threading.Thread(target=run, name="perf-run", daemon=True).start()
        return None

    def build_bakeoff(self, req: dict) -> "Bakeoff":
        s = self.core.get_settings()
        specs = [PerfModel.parse(str(x).strip()) for x in (req.get("models") or []) if str(x).strip()][:8]
        loops = [x for x in (req["loops"] if "loops" in req else list(AGENT_LOOPS)) or [] if x in AGENT_LOOPS]
        try:
            nq = int(req.get("step_questions", BAKEOFF_STEP_DEFAULT))
        except (TypeError, ValueError):
            nq = BAKEOFF_STEP_DEFAULT
        try:
            cap = int(req.get("cloud_cap") or s.perf_cloud_cap)
        except (TypeError, ValueError):
            cap = s.perf_cloud_cap
        env = {"platform": sys.platform, "backend": s.provider, "kv cache": s.kv_cache,
               "gpus": ", ".join(g.name for g in self.core.gpus()) or ("CPU only" if s.cpu_only else "none")}
        return Bakeoff(base=self.core._base_url(), library=self.core.library, settings=s, loops=loops,
                       local=[m.name for m in specs if m.provider == "local"],
                       vision=str(req.get("vision") or "").strip(),
                       cloud=[m for m in specs if m.provider != "local"],
                       cloud_ok=[p for p in (req.get("cloud_ok") or []) if p in CLOUD_IDS],
                       step_questions=nq, cloud_cap=cap, env=env)

    def bakeoff_plan(self, req: dict) -> dict:
        return self.build_bakeoff(req).plan()

    def start_bakeoff(self, req: dict, root: Path | None = None) -> str | None:
        """T2.2: starts a bake-off in the background (one perf run at a time); a message when it can't start."""
        if self.busy:
            return "A stress test or bake-off is already running."
        b = self.build_bakeoff(req)
        problems = b.plan()["problems"]
        if problems:
            return " ".join(problems)
        self.test = b

        def run() -> None:
            report = b.run()
            try:
                b.progress["report_id"] = save_perf_report(report, root)
            except OSError as e:
                b.progress["error"] = (b.progress["error"] + " " if b.progress["error"] else "") + \
                    f"Report not saved: {_one_line(e)}"
            b.progress["report"] = report
            b.progress["saved"] = True

        threading.Thread(target=run, name="bakeoff-run", daemon=True).start()
        return None

    def stop(self) -> None:
        if self.test is not None:
            self.test.stop("Stopped by you.")

    def status(self) -> dict:
        t = self.test
        if t is None:
            return {"running": False, "progress": None}
        with t._lock:
            return {"running": self.busy, "progress": dict({k: v for k, v in t.progress.items() if k != "report"},
                                                           log=list(t.progress["log"][-60:])),
                    "state": dict(t.state), "calls": list(t.calls[-80:]), "samples": list(t.samples[-180:]),
                    "cloud_used": t.cloud_used,
                    **({"rows": [dict(r) for r in t.rows]} if isinstance(t, Bakeoff) else {})}



# ===== BAKE-OFF =====
# Roadmap v0.4 Stage 2 step 6 (task T2.2): the same questions through each agent loop (own, strands,
# strands-app) on the owner's PC, scored side by side. Local requests go through a recording proxy (WireTap) so the
# think switch, num_ctx and tool images are checked on the wire, not trusted to the adapter. The ruling (T2.3) is
# made from this scorecard.
import importlib.metadata as _imeta  # noqa: E402

BAKEOFF_SHORT_Q = ("What is the tightening torque for the front brake caliper guide bolts? Search the manuals, "
                   "open the page and cite it.")
BAKEOFF_LONG_Q = ("Explain in full detail how to bleed the whole brake system after replacing the master cylinder: "
                  "every step, the order of the wheels, the tools and the checks. Search the manuals first.")
BAKEOFF_VISION_Q = ("Use view_page to look at page {page} of {file}, then say in one sentence what the main figure "
                    "on that page shows.")
BAKEOFF_STEP_QS = (
    "How do I replace the front brake pads? Give the steps and the torque values.",
    "How do I remove and refit the rear brake caliper? Give the steps and the torque values.",
    "How do I drain and refill the engine coolant? Give the steps, the quantities and the checks.",
    "How do I replace the serpentine (ribbed V-) belt? Give the steps.",
    "How do I check and top up the brake fluid level? Give the steps.",
)
BAKEOFF_STEP_DEFAULT = 3
BAKEOFF_CLOUD_EST = 25_000  # tokens one short agent answer may use on a cloud model, at most (plan check)
BAKEOFF_COLUMNS: tuple[tuple[str, str], ...] = (
    ("label", "Loop"),
    ("think_on", "Thinking on, on the wire"),
    ("think_off", "Thinking off, on the wire"),
    ("num_ctx", "num_ctx on every request"),
    ("images", "Tool images reach the model"),
    ("steps", "Step cards schema-valid"),
    ("ttft_s", "First token (s, median)"),
    ("answer_s", "Short answer (s, median)"),
    ("stop_s", "Stop latency (s)"),
    ("checkset", "Check set"),
    ("r1", "R1: 2 local + 2 cloud"),
    ("extra_mb", "Extra install (MB)"),
    ("import_s", "Import (s)"),
    ("lines", "Adapter lines of code"),
)
BAKEOFF_ADAPTER_CODE: dict[str, tuple[str, ...]] = {  # what each loop adds to the app, for its line count
    "own": ("OwnLoop",),
    "strands": ("StrandsLoop", "strands_model", "_strands_kit", "from_strands_messages"),
    "strands-app": ("StrandsLoop", "strands_model", "_strands_kit", "from_strands_messages"),
}
BAKEOFF_DIST = {"own": None, "strands": "strands-agents", "strands-app": "strands-agents"}
_NO_THINK = object()  # a request body without a "think" key


def checkset_path() -> Path:
    """checkset/manual-v1.json next to app.py (or in the bundle): the T2.1 manual check set."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "checkset" / "manual-v1.json"


def load_checkset(path: Path | None = None) -> list[dict]:
    """The check-set cases, or [] while T2.1 hasn't committed them."""
    path = path or checkset_path()
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return []
    cases = data.get("cases") if isinstance(data, dict) else data
    return [c for c in cases or [] if isinstance(c, dict) and c.get("question")]


def wire_summary(body: dict) -> dict:
    """What the bake-off checks in one /api/chat request: the think switch, num_ctx, images and where they sit."""
    msgs = body.get("messages") or []
    img_total, after_tool, seen_tool = 0, 0, False
    for m in msgs:
        n = len(m.get("images") or [])
        img_total += n
        if m.get("role") == "tool":
            seen_tool = True
        if n and seen_tool and m.get("role") in ("tool", "user"):
            after_tool += n
    return {"model": body.get("model"), "think": body.get("think", _NO_THINK),
            "num_ctx": (body.get("options") or {}).get("num_ctx"), "images": img_total,
            "tool_images": after_tool, "tools": len(body.get("tools") or []), "format": bool(body.get("format")),
            "stream": body.get("stream"), "keep_alive": body.get("keep_alive"), "t": time.time()}


class WireTap:
    """A recording proxy in front of an Ollama-compatible engine: every request is passed through unchanged
    (streams included) and each /api/chat body is summarised (wire_summary) for the bake-off's on-the-wire checks.
    Bound to 127.0.0.1 on a free port; close() stops it."""

    def __init__(self, target: str) -> None:
        self.target = target.rstrip("/")
        self.bodies: list[dict] = []
        self._lock = threading.Lock()
        tap = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # the response ends when the connection closes: streams pass as they come

            def log_message(self, *_: Any) -> None:
                pass

            def _forward(self, method: str) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(n) if n else None
                if method == "POST" and self.path.startswith("/api/chat") and data:
                    with contextlib.suppress(ValueError):
                        b = json.loads(data)
                        if isinstance(b, dict):
                            with tap._lock:
                                tap.bodies.append(wire_summary(b))
                try:
                    r = requests.request(method, tap.target + self.path, data=data, stream=True,
                                         headers={"Content-Type": self.headers.get("Content-Type") or
                                                  "application/json"}, timeout=(10, 3600))
                except requests.RequestException as e:
                    raw = json.dumps({"error": f"bake-off proxy: {_one_line(e)}"}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                try:
                    self.send_response(r.status_code)
                    self.send_header("Content-Type", r.headers.get("Content-Type") or "application/json")
                    self.end_headers()
                    for chunk in r.iter_content(chunk_size=None):
                        if chunk:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                except OSError:  # the client stopped reading (Stop): drop the upstream stream too
                    pass
                finally:
                    r.close()

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

            def do_DELETE(self) -> None:
                self._forward("DELETE")

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self._srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, name="bakeoff-tap", daemon=True).start()

    def mark(self) -> int:
        with self._lock:
            return len(self.bodies)

    def since(self, i: int) -> list[dict]:
        with self._lock:
            return list(self.bodies[i:])

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._srv.shutdown()
            self._srv.server_close()


def adapter_lines(loop_id: str) -> int | None:
    """Source lines the loop's adapter adds to app.py (classes and functions in BAKEOFF_ADAPTER_CODE)."""
    total = 0
    for name in BAKEOFF_ADAPTER_CODE.get(loop_id, ()):
        obj = globals().get(name)
        if obj is None:
            continue
        try:
            total += len(inspect.getsourcelines(obj)[0])
        except (OSError, TypeError):
            return None
    return total or None


def _dist_closure(name: str, extras: tuple[str, ...] = ()) -> set[str]:
    """`name` and every distribution it needs (with `extras`), installed ones only, lower-case."""
    seen: set[str] = set()
    todo: list[tuple[str, tuple[str, ...]]] = [(name, extras)]
    while todo:
        n, ex = todo.pop()
        key = re.sub(r"[-_.]+", "-", n).lower()
        if key in seen:
            continue
        try:
            reqs = _imeta.requires(n) or []
        except _imeta.PackageNotFoundError:
            continue
        seen.add(key)
        for r in reqs:
            m = re.match(r"\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?", r)
            if not m:
                continue
            marker = r.split(";", 1)[1] if ";" in r else ""
            want = re.findall(r"extra\s*==\s*['\"]([^'\"]+)['\"]", marker)
            if want and not set(want) & set(ex):
                continue
            if marker and not want:
                with contextlib.suppress(Exception):
                    from packaging.markers import Marker  # pip's vendored copy is not importable; packaging usually is
                    if not Marker(marker).evaluate():
                        continue
            sub = tuple(x.strip() for x in (m.group(2) or "[]")[1:-1].split(",") if x.strip())
            todo.append((m.group(1), sub))
    return seen


def _dist_mb(names: set[str]) -> float:
    total = 0
    for n in names:
        with contextlib.suppress(Exception):
            d = _imeta.distribution(n)
            for f in d.files or []:
                with contextlib.suppress(OSError):
                    total += Path(d.locate_file(f)).stat().st_size
    return round(total / 1e6, 1)


def extra_install_mb(loop_id: str) -> float | None:
    """Installed size of what only this loop needs: its package's dependency closure minus everything the rest of
    the app needs. 0 for the own loop; None when the package metadata isn't there (the exe: see CI's numbers)."""
    dist = BAKEOFF_DIST.get(loop_id)
    if dist is None:
        return 0.0
    if getattr(sys, "frozen", False):  # the bundle has no requirements.txt to subtract: an overcount, so none
        return None
    try:
        _imeta.distribution(dist)
    except _imeta.PackageNotFoundError:
        return None
    req = Path(__file__).resolve().parent / "requirements.txt"
    others: set[str] = set()
    try:
        lines = req.read_text("utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        m = re.match(r"\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?", line.split("#", 1)[0])
        if not m or re.sub(r"[-_.]+", "-", m.group(1)).lower() == dist:
            continue
        ex = tuple(x.strip() for x in (m.group(2) or "[]")[1:-1].split(",") if x.strip())
        others |= _dist_closure(m.group(1), ex)
    mine = _dist_closure(dist, ("ollama", "openai", "anthropic", "gemini"))
    return _dist_mb(mine - others)


def import_seconds(loop_id: str) -> float | None:
    """Seconds to import what only this loop needs, in a fresh interpreter (the exe: the first import in this run,
    or None when it was already imported)."""
    if BAKEOFF_DIST.get(loop_id) is None:
        return 0.0
    code = ("import time;t=time.perf_counter();import strands, strands.models.ollama;"
            "print(round(time.perf_counter()-t,3))")
    if not getattr(sys, "frozen", False):
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
                               **_no_window())
            return float(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None
    if "strands" in sys.modules:
        return None
    t0 = time.perf_counter()
    try:
        _strands_kit()
    except Exception:  # noqa: BLE001 - reported as unknown
        return None
    return round(time.perf_counter() - t0, 3)


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # CREATE_NO_WINDOW


def _yes(v: bool | None, ok: str = "yes", bad: str = "NO") -> str:
    return "–" if v is None else (ok if v else bad)


class Bakeoff:
    """One bake-off run (T2.2): every ticked loop answers the same questions on the same models. run() blocks; call it
    in a thread and read `progress`. stop() ends it within one request (streams are closed). Same shape as
    StressTest (progress, state, calls, samples, cloud_used) so Settings → Performance shows either."""

    def __init__(self, *, base: str | None, library: "Library", settings: Settings, loops: list[str],
                 local: list[str], vision: str = "", cloud: list[PerfModel] | None = None,
                 cloud_ok: list[str] | None = None, step_questions: int = BAKEOFF_STEP_DEFAULT,
                 cloud_cap: int = PERF_CLOUD_TOKEN_CAP, keys: Callable[[str], str | None] = cloud_key,
                 cloud_urls: dict | None = None, checkset: list[dict] | None = None,
                 scorer: Callable[[dict, dict], dict] | None = None,
                 caps: Callable[[str], list[str] | None] | None = None,
                 make_loop: Callable[[str, "ChatModel"], Any] | None = None,
                 static: bool = True, env: dict | None = None) -> None:
        self.base = base.rstrip("/") if base else None
        self.library = library
        self.settings = settings
        self.loops = [x for x in AGENT_LOOPS if x in (loops or [])]
        self.local = list(dict.fromkeys(m for m in local if m))
        self.vision = vision or ""
        self.cloud = list(dict.fromkeys(cloud or []))
        self.cloud_ok = set(cloud_ok or [])
        self.n_steps = max(0, min(int(step_questions), len(BAKEOFF_STEP_QS)))
        self.cloud_cap = int(cloud_cap)
        self.keys = keys
        self.cloud_urls = cloud_urls or {}
        self.checkset = load_checkset() if checkset is None else checkset
        self.scorer = scorer or globals().get("score_case")
        self.caps = caps or self._caps
        self.make_loop = make_loop or (lambda lid, model: build_agent(self.library, model, harness=lid))
        self.static = static
        self.env = env or {}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.reason = ""
        self.cloud_used = 0
        self.samples: list[dict] = []
        self.calls: list[dict] = []
        self.state: dict[str, str] = {AGENT_LOOPS[x][0]: "queued" for x in self.loops}
        self.details: dict[str, dict] = {}
        self.rows: list[dict] = []
        self.progress = {"phase": "", "step": 0, "of": 0, "log": [], "finished": False, "aborted": False,
                         "error": "", "report_id": None, "kind": "bakeoff"}
        self.tap: WireTap | None = None

    # ---- plan ----
    def _cloud_estimate(self) -> int:
        return BAKEOFF_CLOUD_EST * len(self.cloud) * len(self.loops) if self._r1_ready() else 0

    def _r1_ready(self) -> bool:
        return len(self.local) >= 2 and len(self.cloud) >= 2

    def plan(self) -> dict:
        problems: list[str] = []
        if not self.loops:
            problems.append("Tick at least one agent loop.")
        if not self.local:
            problems.append("Pick a model on this PC: the bake-off runs every loop on it.")
        if self.local and not self.base:
            problems.append("The engine isn't running, so local models can't be tested.")
        if self.library is None or not self.library.page_counts():
            problems.append("Add your manuals first: every question searches them.")
        for m in self.cloud:
            if m.provider not in self.cloud_ok:
                problems.append(f"{CLOUD_PROVIDERS[m.provider].label} isn't switched on for this run.")
            elif not self.keys(m.provider):
                problems.append(f"No {CLOUD_PROVIDERS[m.provider].label} API key saved.")
        est = self._cloud_estimate()
        if est > self.cloud_cap:
            problems.append(f"The R1 check would use about {est:,} cloud tokens; the cap is {self.cloud_cap:,}.")
        notes = []
        if not self._r1_ready():
            notes.append("R1 is skipped: pick 2 models on this PC and 2 cloud models to run it.")
        if not self.vision:
            notes.append("Tool images are skipped: pick a vision model to check them.")
        if not self.checkset:
            notes.append("Check set: waiting for T2.1 (questions from your manuals).")
        return {"loops": [AGENT_LOOPS[x][0] for x in self.loops], "models": self.local + [m.label for m in self.cloud],
                "vision": self.vision, "step_questions": self.n_steps, "checkset": len(self.checkset),
                "cloud_tokens": est, "cloud_cap": self.cloud_cap, "problems": problems, "notes": notes}

    # ---- control ----
    def stop(self, reason: str = "Stopped.") -> None:
        if not self._stop.is_set():
            self.reason = reason
            self._stop.set()

    def _check(self) -> None:
        if self._stop.is_set():
            raise PerfAborted(self.reason)

    def _log(self, text: str) -> None:
        TELEMETRY.app("perf", text)
        with self._lock:
            self.progress["log"].append(f"{time.strftime('%H:%M:%S')}  {text}")
            del self.progress["log"][:-200]

    def _set(self, label: str, st: str) -> None:
        with self._lock:
            self.state[label] = st

    def _caps(self, model: str) -> list[str] | None:
        try:
            r = requests.post(self.base + "/api/show", json={"model": model}, timeout=15)
            return list(r.json().get("capabilities") or []) if r.status_code < 400 else None
        except (requests.RequestException, ValueError):
            return None

    # ---- models ----
    def _local_model(self, name: str, think: bool | None, vision: bool = False, base: str | None = None) -> "ChatModel":
        return ChatModel(OllamaBackend(base or (self.tap.url if self.tap else self.base),
                                       num_ctx=self.settings.num_ctx), name, role="bakeoff", think=think,
                         vision=vision)

    def _cloud_model(self, m: PerfModel) -> "ChatModel":
        return _cloud_model(m.provider, m.name, self.keys(m.provider) or "", "bakeoff",
                            base=self.cloud_urls.get(m.provider))

    # ---- one answer ----
    def _answer(self, lid: str, model: "ChatModel", question: str, *, stop: threading.Event | None = None,
                stop_on_first: bool = False, history: list[dict] | None = None) -> dict:
        """One answer through loop `lid`: first token, wall time, requests, tool calls, read pages, the text and,
        with stop_on_first, how long the loop took to end after Stop was pressed at the first streamed word."""
        stop = stop or threading.Event()
        relay = threading.Event()  # the run's Stop also stops this answer

        def watch() -> None:
            while not relay.wait(0.05):
                if self._stop.is_set():
                    stop.set()
                    return
        threading.Thread(target=watch, daemon=True).start()
        out = {"ok": True, "error": "", "ttft_s": None, "seconds": None, "requests": 0, "tool_calls": 0, "text": "",
               "read": [], "tools": [], "stop_s": None, "stopped": False, "tokens_in": 0, "tokens_out": 0}
        msgs = list(history or []) + [{"role": "user", "content": question}]
        t0 = time.perf_counter()
        t_stop = None
        try:
            loop = self.make_loop(lid, model)
            for ev in loop.run(model, msgs, loop_budget(model, self.settings), stop):
                now = time.perf_counter()
                if ev.kind in ("delta", "thinking") and ev.text:
                    if out["ttft_s"] is None:
                        out["ttft_s"] = round(now - t0, 3)
                    if stop_on_first and t_stop is None:
                        t_stop = now
                        stop.set()
                elif ev.kind == "usage":
                    out["requests"] += 1
                    out["tokens_in"] += int(ev.data.get("tokens_in") or 0)
                    out["tokens_out"] += int(ev.data.get("tokens_out") or 0)
                elif ev.kind == "tool_end":
                    out["tool_calls"] += 1
                    out["tools"].append({"name": ev.text, "ok": bool(ev.data.get("ok", True))})
                elif ev.kind == "error":
                    out.update(ok=False, error=ev.text)
                elif ev.kind == "answer":
                    out["text"] = ev.text
                    out["read"] = sorted([list(x) for x in ev.data.get("read") or ()])
                    out["stopped"] = bool(ev.data.get("stopped"))
            if t_stop is not None:
                out["stop_s"] = round(time.perf_counter() - t_stop, 3)
        except Exception as e:  # noqa: BLE001 - one failed answer is a scorecard entry, not a crash
            out.update(ok=False, error=_one_line(e))
        finally:
            relay.set()
        out["seconds"] = round(time.perf_counter() - t0, 2)
        row = {"label": AGENT_LOOPS[lid][0], "model": model.model, "provider": model.provider, "ok": out["ok"],
               "error": out["error"], "ttft_s": out["ttft_s"], "total_s": out["seconds"], "started": time.time() -
               out["seconds"], "ended": time.time(), "gen_tps": None, "test": "bakeoff"}
        TELEMETRY.emit("models", "info" if out["ok"] else "error", "request",
                       f"bake-off {lid} · {model.model}: " + (f"{out['seconds']} s" if out["ok"] else out["error"]),
                       {"purpose": "bake-off", "loop": lid, **{k: v for k, v in out.items() if k != "text"}})
        with self._lock:
            self.calls.append(row)
            if model.provider != "local":
                self.cloud_used += out["tokens_in"] + out["tokens_out"]
        if self._stop.is_set():
            raise PerfAborted(self.reason)
        return out

    # ---- per-loop phases ----
    def _p_wire(self, lid: str, d: dict) -> None:
        """Short answer with thinking on and off: the switch and num_ctx as they reach the engine; first token."""
        name = self.local[0]
        caps = self.caps(name)
        can_think = caps is not None and "thinking" in caps
        runs = []
        for think in ((True, False) if can_think else (None,)):
            i = self.tap.mark()
            r = self._answer(lid, self._local_model(name, think), BAKEOFF_SHORT_Q)
            bodies = [b for b in self.tap.since(i) if b["model"] == name]
            want = _NO_THINK if think is None else think
            seen = bool(bodies) and all(b["think"] is want or b["think"] == want for b in bodies)
            runs.append({"think": think, "answer": r, "requests_seen": len(bodies), "think_ok": seen,
                         "think_sent": sorted({repr(b["think"]) if b["think"] is not _NO_THINK else "absent"
                                               for b in bodies}),
                         "num_ctx_ok": sum(1 for b in bodies if b["num_ctx"] == self.settings.num_ctx),
                         "num_ctx_seen": sorted({str(b["num_ctx"]) for b in bodies})})
            self._log(f"{AGENT_LOOPS[lid][0]} · thinking {'on' if think else 'off' if think is False else 'n/a'}: "
                      f"{len(bodies)} requests, first token {r['ttft_s']} s" + (f" — {r['error']}" if r["error"] else ""))
        d["wire"] = {"model": name, "can_think": can_think, "runs": runs}

    def _p_steps(self, lid: str, d: dict) -> None:
        rows = []
        for q in BAKEOFF_STEP_QS[:self.n_steps]:
            self._check()
            r = structured_answer(self.library, self._local_model(self.local[0], False), lid, q, self._stop)
            rows.append({"question": q, **r})
            self._log(f"{AGENT_LOOPS[lid][0]} · step cards: {'valid' if r['json_ok'] else 'not valid'} "
                      f"({r['wall_s']} s)" + (f" — {r['error']}" if r["error"] else ""))
        d["steps"] = rows

    def _vision_target(self) -> tuple[str, int] | None:
        counts = self.library.page_counts()
        for f, n in sorted(counts.items()):
            if n:
                return f, 1
        return None

    def _p_images(self, lid: str, d: dict) -> None:
        tgt = self._vision_target()
        if not self.vision or tgt is None:
            d["images"] = {"skipped": "no vision model picked" if not self.vision else "no manuals"}
            return
        i = self.tap.mark()
        r = self._answer(lid, self._local_model(self.vision, False, vision=True),
                         BAKEOFF_VISION_Q.format(file=tgt[0], page=tgt[1]))
        bodies = [b for b in self.tap.since(i) if b["model"] == self.vision]
        looked = [t for t in r["tools"] if t["name"] in ("view_page", "view_figure", "zoom") and t["ok"]]
        reached = any(b["tool_images"] for b in bodies)
        d["images"] = {"model": self.vision, "looked": len(looked), "reached": reached, "requests_seen": len(bodies),
                       "answer": r["text"][:300], "error": r["error"]}
        self._log(f"{AGENT_LOOPS[lid][0]} · tool images: " + (
            "reached the model" if reached else "the model didn't call a look tool" if not looked
            else "a look tool ran but no image was in the next request"))

    def _p_stop(self, lid: str, d: dict) -> None:
        r = self._answer(lid, self._local_model(self.local[0], False), BAKEOFF_LONG_Q, stop_on_first=True)
        d["stop"] = {"stop_s": r["stop_s"], "stopped": r["stopped"], "error": r["error"],
                     "note": "" if r["stop_s"] is not None else "the answer ended before its first streamed word"}
        self._log(f"{AGENT_LOOPS[lid][0]} · Stop: " + (f"ended {r['stop_s']} s after Stop" if r["stop_s"] is not None
                                                        else d["stop"]["note"]))

    def _p_checkset(self, lid: str, d: dict) -> None:
        if not self.checkset or self.scorer is None:
            d["checkset"] = {"waiting": "T2.1: the check set from your manuals isn't committed yet"}
            return
        rows = []
        for case in self.checkset:
            self._check()
            hist: list[dict] = []
            r = self._answer(lid, self._local_model(self.local[0], False), case["question"])
            hist += [{"role": "user", "content": case["question"]}, {"role": "assistant", "content": r["text"]}]
            for fu in case.get("follow_ups") or []:
                self._check()
                r = self._answer(lid, self._local_model(self.local[0], False), fu, history=hist)
                hist += [{"role": "user", "content": fu}, {"role": "assistant", "content": r["text"]}]
            try:
                score = self.scorer(case, {"text": r["text"], "read": r["read"], "ok": r["ok"]})
            except Exception as e:  # noqa: BLE001 - a scorer bug fails the case, visibly
                score = {"pass": False, "why": f"scorer error: {_one_line(e)}"}
            rows.append({"id": case.get("id"), "pass": bool(score.get("pass")), "why": score.get("why", ""),
                         "seconds": r["seconds"]})
        d["checkset"] = {"cases": rows, "passed": sum(1 for x in rows if x["pass"]), "total": len(rows)}
        self._log(f"{AGENT_LOOPS[lid][0]} · check set: {d['checkset']['passed']} / {len(rows)} passed")

    def _p_r1(self, lid: str, d: dict) -> None:
        if not self._r1_ready():
            d["r1"] = {"skipped": "pick 2 models on this PC and 2 cloud models"}
            return
        members = [("local", n) for n in self.local[:2]] + [("cloud", m) for m in self.cloud[:2]]
        res: list[dict | None] = [None] * len(members)

        def one(k: int) -> None:
            kind, m = members[k]
            model = self._local_model(m, False) if kind == "local" else self._cloud_model(m)
            label = m if kind == "local" else m.label
            try:
                res[k] = {"member": label, **self._answer(lid, model, BAKEOFF_SHORT_Q)}
            except PerfAborted:
                res[k] = {"member": label, "ok": False, "error": "stopped"}
        t0 = time.perf_counter()
        ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(len(members))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self._check()
        wall = round(time.perf_counter() - t0, 2)
        mem = [{k: v for k, v in (r or {}).items() if k in ("member", "ok", "error", "ttft_s", "seconds", "requests",
                                                            "tool_calls")} for r in res]
        starts = all(r and r.get("ttft_s") is not None for r in res)
        d["r1"] = {"wall_s": wall, "members": mem, "pass": all(r and r.get("ok") for r in res) and starts}
        self._log(f"{AGENT_LOOPS[lid][0]} · R1: {'pass' if d['r1']['pass'] else 'FAIL'} in {wall} s")

    PHASES = (("wire", "Thinking switch and num_ctx on the wire"), ("steps", "Step cards"),
              ("images", "Tool images"), ("stop", "Stop latency"), ("checkset", "Check set"), ("r1", "R1 check"))

    # ---- scorecard ----
    def _row(self, lid: str) -> dict:
        d = self.details.get(lid, {})
        row: dict = {"loop": lid, "label": AGENT_LOOPS[lid][0], "errors": d.get("errors", [])}
        w = d.get("wire") or {}
        runs = w.get("runs") or []
        on = next((r for r in runs if r["think"] is True), None)
        off = next((r for r in runs if r["think"] is False), None)
        if w and not w.get("can_think"):
            row["think_on"] = row["think_off"] = "model can't think"
        else:
            row["think_on"] = _yes(on["think_ok"] if on else None) if on is None or on["requests_seen"] else "no requests"
            row["think_off"] = _yes(off["think_ok"] if off else None) if off is None or off["requests_seen"] else \
                "no requests"
        seen = sum(r["requests_seen"] for r in runs)
        row["num_ctx"] = f"{sum(r['num_ctx_ok'] for r in runs)} / {seen}" if seen else "–"
        row["num_ctx_ok"] = bool(seen) and sum(r["num_ctx_ok"] for r in runs) == seen
        ttfts = [r["answer"]["ttft_s"] for r in runs]
        row["ttft_s"] = _med(ttfts)
        row["answer_s"] = _med([r["answer"]["seconds"] for r in runs if r["answer"]["ok"]])
        im = d.get("images") or {}
        row["images"] = ("skipped: " + im["skipped"]) if im.get("skipped") else ("–" if not im else
                         "yes" if im.get("reached") else "no look-tool call" if not im.get("looked") else "NO")
        st = d.get("steps")
        if st:
            ok = sum(1 for x in st if x.get("json_ok"))
            row["steps"] = f"{round(100 * ok / len(st))} % ({ok} / {len(st)})"
            row["steps_pct"] = round(100 * ok / len(st))
        else:
            row["steps"] = "–"
        sp = d.get("stop") or {}
        row["stop_s"] = sp.get("stop_s") if sp.get("stop_s") is not None else (sp.get("note") or "–")
        cs = d.get("checkset") or {}
        row["checkset"] = ("waiting for T2.1" if cs.get("waiting") else
                           f"{cs['passed']} / {cs['total']}" if cs.get("total") else "–")
        r1 = d.get("r1") or {}
        row["r1"] = ("skipped" if r1.get("skipped") else
                     (("pass" if r1.get("pass") else "FAIL") + f" ({r1.get('wall_s')} s)") if r1 else "–")
        row["extra_mb"] = d.get("extra_mb", "–") if d.get("extra_mb") is not None else "n/a (see CI)"
        row["import_s"] = d.get("import_s") if d.get("import_s") is not None else "n/a"
        row["lines"] = d.get("lines") if d.get("lines") is not None else "–"
        return row

    def _report(self, started: float) -> dict:
        self.rows = [self._row(x) for x in self.loops if x in self.details]
        return {"kind": "bakeoff", "started": started, "ended": time.time(), "loops": self.loops,
                "tests": ["bake-off"], "models": self.local + [m.label for m in self.cloud], "vision": self.vision,
                "env": self.env, "num_ctx": self.settings.num_ctx, "columns": [list(c) for c in BAKEOFF_COLUMNS],
                "rows": self.rows, "details": self.details, "aborted": self.progress["aborted"],
                "error": self.progress["error"], "log": list(self.progress["log"]),
                "summary": [{"label": r["label"], "ttft_s": r["ttft_s"]} for r in self.rows]}

    def run(self) -> dict:
        started = time.time()
        problems = self.plan()["problems"]
        if problems:
            self.progress.update(finished=True, aborted=True, error=" ".join(problems))
            return self._report(started)
        self.progress["of"] = len(self.loops) * len(self.PHASES)
        TELEMETRY.app("perf", "Bake-off started", loops=self.loops, models=self.local, vision=self.vision,
                      cloud=[m.label for m in self.cloud], step_questions=self.n_steps, checkset=len(self.checkset))
        self.tap = WireTap(self.base) if self.base else None
        step = 0
        try:
            for lid in self.loops:
                label = AGENT_LOOPS[lid][0]
                d = self.details.setdefault(lid, {"errors": []})
                if self.static:
                    d.update(lines=adapter_lines(lid), extra_mb=extra_install_mb(lid), import_s=import_seconds(lid))
                self._log(f"— {label} —")
                self._set(label, "running")
                for key, name in self.PHASES:
                    self._check()
                    step += 1
                    self.progress.update(phase=f"{label}: {name}", step=step)
                    try:
                        getattr(self, f"_p_{key}")(lid, d)
                    except PerfAborted:
                        raise
                    except Exception as e:  # noqa: BLE001 - one broken phase doesn't end the run
                        d["errors"].append(f"{name}: {_one_line(e)}")
                        self._log(f"{label} · {name} failed: {_one_line(e)}")
                self._set(label, "done")
        except PerfAborted as e:
            self.progress.update(aborted=True, error=str(e) or "Stopped.")
            self._log(f"Ended early: {e}")
        finally:
            if self.tap:
                self.tap.close()
            self.progress["finished"] = True
        report = self._report(started)
        TELEMETRY.app("perf", "Bake-off finished", aborted=self.progress["aborted"],
                      rows=[{k: v for k, v in r.items() if k != "errors"} for r in self.rows])
        return report


def bakeoff_table_text(report: dict) -> str:
    """The scorecard as plain text, one block per loop (the CLI prints this)."""
    out = []
    for r in report.get("rows") or []:
        out.append(r["label"])
        for key, name in BAKEOFF_COLUMNS[1:]:
            out.append(f"  {name:<32} {r.get(key, '–')}")
        for e in r.get("errors") or []:
            out.append(f"  ! {e}")
    return "\n".join(out)


def bakeoff_report_html(r: dict) -> str:
    """The scorecard page: loops side by side, then the details per loop."""
    rows = r.get("rows") or []
    cols = [tuple(c) for c in r.get("columns") or BAKEOFF_COLUMNS]

    def cell(v) -> str:
        t = "–" if v is None else str(v)
        bad = t.startswith("NO") or t.startswith("FAIL")
        good = t.startswith("yes") or t.startswith("pass")
        cls = ' class="bad"' if bad else ' class="good"' if good else ""
        return f"<td{cls}>{_h(t)}</td>"
    head = "".join(f"<th>{_h(r_['label'])}</th>" for r_ in rows)
    body = "".join(f"<tr><th>{_h(name)}</th>{''.join(cell(x.get(key)) for x in rows)}</tr>" for key, name in cols[1:])
    det = []
    for lid, d in (r.get("details") or {}).items():
        label = AGENT_LOOPS.get(lid, (lid,))[0]
        parts = [f"<h2>{_h(label)}</h2>"]
        for e in d.get("errors") or []:
            parts.append(f'<p class="bad">{_h(e)}</p>')
        for run in (d.get("wire") or {}).get("runs") or []:
            a = run["answer"]
            parts.append(f"<p>Thinking {_h({True: 'on', False: 'off', None: 'n/a'}[run['think']])}: "
                         f"{run['requests_seen']} requests; think sent {_h(', '.join(run['think_sent']) or '–')}; "
                         f"num_ctx {_h(', '.join(run['num_ctx_seen']) or '–')}; first token {_h(a['ttft_s'])} s; "
                         f"{_h(a['seconds'])} s; {a['tool_calls']} tool calls"
                         + (f'; <span class="bad">{_h(a["error"])}</span>' if a["error"] else "") + "</p>")
        if d.get("steps"):
            parts.append("<table><tr><th>Step-card question</th><th>Valid</th><th>Steps</th><th>Requests</th>"
                         "<th>s</th></tr>" + "".join(
                             f"<tr><td>{_h(x['question'])}</td>{cell('yes' if x['json_ok'] else 'NO')}"
                             f"<td>{_h(x['answer_steps'])}</td><td>{_h(x['agent_steps'])}</td><td>{_h(x['wall_s'])}</td>"
                             f"</tr>" for x in d["steps"]) + "</table>")
        r1 = d.get("r1") or {}
        if r1.get("members"):
            parts.append("<table><tr><th>R1 member</th><th>OK</th><th>First token s</th><th>s</th></tr>" + "".join(
                f"<tr><td>{_h(m.get('member'))}</td>{cell('yes' if m.get('ok') else 'NO')}"
                f"<td>{_h(m.get('ttft_s'))}</td><td>{_h(m.get('seconds'))}</td></tr>" for m in r1["members"])
                + "</table>")
        cs = d.get("checkset") or {}
        if cs.get("cases"):
            parts.append("<table><tr><th>Check-set case</th><th>Pass</th><th>Why</th></tr>" + "".join(
                f"<tr><td>{_h(c['id'])}</td>{cell('yes' if c['pass'] else 'NO')}<td>{_h(c['why'])}</td></tr>"
                for c in cs["cases"]) + "</table>")
        det.append("".join(parts))
    when = datetime.fromtimestamp(r.get("started") or time.time()).strftime("%Y-%m-%d %H:%M")
    env = ", ".join(f"{k} {v}" for k, v in (r.get("env") or {}).items())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Bake-off {_h(when)}</title><style>
body{{font:14px/1.5 system-ui,sans-serif;margin:24px;max-width:1100px;color:#222}}table{{border-collapse:collapse;margin:8px 0 16px}}
th,td{{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}}th{{background:#f6f6f6}}
.good{{color:#1e7a46}}.bad{{color:#b3261e;font-weight:600}}p.m{{color:#666}}
@media(prefers-color-scheme:dark){{body{{background:#1b1b1b;color:#ddd}}th{{background:#2a2a2a}}th,td{{border-color:#444}}}}
</style></head><body><h1>Agent loop bake-off</h1><p class="m">{_h(when)} · models {_h(', '.join(r.get('models') or []))}
{(' · vision ' + _h(r['vision'])) if r.get('vision') else ''} · context {_h(r.get('num_ctx'))} · {_h(env)}</p>
{('<p class="bad">Ended early: ' + _h(r.get('error')) + '</p>') if r.get('aborted') else ''}
<table><tr><th></th>{head}</tr>{body}</table>{''.join(det)}</body></html>"""

# ===== SERVER =====
# The HTML UI (ui/index.html, app.css, app.js) talks to Core through this small local HTTP API.
# Bound to 127.0.0.1 only; every /api/ call must carry the per-run token (header or ?t=).

import base64  # noqa: E402
import mimetypes  # noqa: E402
import secrets  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

UI_FILES = {"index.html", "app.css", "app.js", "icons.svg", "fonts.css", "mermaid.min.js"}
UI_FONT = re.compile(r"^fonts/[a-z0-9-]+\.woff2$")  # bundled fonts under ui/fonts/ (Stage 14)
TOKEN_HEADER = "X-SmolAgent-Token"

def _settable() -> dict[str, type]:
    out: dict[str, type] = {}
    for f in fields(Settings):
        if f.name in ("config_version", "gpus_known", "roles_set", "logs_folder", "docling_model_status",
                      "docling_model_error", "chats_folder"):  # these two move files: /api/logs/location, /api/chats/location
            continue
        default = getattr(Settings(), f.name)
        out[f.name] = type(default) if default is not None else list
    return out


def state_dict(core: "Core", with_status: bool = True) -> dict:
    """Everything the HTML UI needs to draw itself. Never contains API keys (keys live in keyring)."""
    s = core.get_settings()
    gpus = core.gpus()
    ticked = set(s.gpus) if s.gpus is not None else {g.uuid for g in gpus}
    vram = 0.0 if s.cpu_only else sum(g.vram_mb for g in gpus if g.uuid in ticked) / 1024
    out = {
        "settings": asdict(s),
        "presets": [{**p, "fits": vram >= p["need_gb"]} for p in HTML_PRESETS],
        "gpus": [{"uuid": g.uuid, "name": g.name, "vram_gb": round(g.vram_mb / 1024, 1),
                  "pcie": f"{g.pcie_gen}.0 x{g.pcie_width}" if g.pcie_gen else "",
                  "display": g.display, "on": (g.uuid in ticked) and not s.cpu_only} for g in gpus],
        "vram_gb": round(vram, 1),
        "notices": core.notices,
        "library": core.library_stats(),
        "manuals": core.library.page_counts(),
        "keys": {**{p: bool(cloud_key(p)) for p in CLOUD_IDS}, "brave": bool(web_key())},
        "engine": {"installed": core.engine.installed_version(), "tested": ENGINE_PINNED,
                   "running": core.engine.running(), "url": core.engine.url if core.engine.running() else None,
                   "job": core.engine_job(), "models_dir": str(core.engine.models_dir())},
        "load_times": dict(core.load_times),
        "docling": core.docling_status(),  # Library → PDF parser: installed, CUDA, 2B model, parser in use
    }
    if with_status:
        st = core.status()
        out["status"] = {"ok": st.ok, "text": st.text}
    return out


def use_model(core: Core, name: str, role_name: str) -> str:
    """Point one role (thorough | quick) at an installed local model."""
    name = (name or "").strip()
    if not name:
        return "Click a row in the table first."
    if role_name not in ROLES:
        return f"Unknown role: {role_name}."

    def edit(s: Settings) -> None:
        setattr(s, f"{role_name}_provider", "local")
        setattr(s, f"{role_name}_model", name)
        s.roles_set = True

    old, new = core.update_settings(edit)
    if role(old, role_name)[:2] != role(new, role_name)[:2]:  # same model again: nothing to reload (R24)
        core.preload_async()  # load both roles now, so the first role switch doesn't reload
    return f"{role_name.capitalize()} now uses {name}."


def models_dict(core: "Core") -> dict:
    """Installed models for Settings → Models: name, size, and whether it can call tools / see images."""
    try:
        base = core._base_url()
        if base is None:
            return {"models": [], "error": core.status().text}
        out = []
        for m in Models(base).installed():
            caps = core._capabilities(base, m.name) or []
            out.append({"name": m.name, "gb": round(m.size_bytes / 1e9, 1), "quant": m.quant, "tools": "tools" in caps,
                        "vision": "vision" in caps, "thinking": "thinking" in caps})
        return {"models": out}
    except Exception as e:
        return {"models": [], "error": f"Couldn't list models: {_one_line(e)}"}


def local_models_dict(core: "Core") -> dict:
    """The user's model folder and the chat models in it, for the setup wizard."""
    folder = core.get_settings().model_folder
    if folder and not Path(folder).is_dir():
        return {"folder": folder, "models": [], "error": "That folder isn't there any more. Choose it again."}
    return {"folder": folder, "models": [
        {"name": m.name, "gb": round(m.size_bytes / 1e9, 1), "quant": m.quant, "vision": m.vision, "error": m.error,
         "file": str(m.files[0].relative_to(folder))} for m in core.local_models()]}


def apply_settings_patch(s: Settings, patch: dict) -> Settings:
    """Validated partial update. Raises ValueError for unknown keys or wrong types."""
    allowed = _settable()
    changes = {}
    for k, v in patch.items():
        if k == "library_folder":
            raise ValueError("library_folder changes with Library → Move, which moves the database")
        if k == "chats_folder":
            raise ValueError("chats_folder changes with Chat settings → Storage, which moves the chats")
        if k not in allowed:
            raise ValueError(f"unknown setting: {k}")
        want = allowed[k]
        if want is float and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise ValueError(f"{k} must be a number")
        if want is float:
            v = float(v)
        if want is bool and not isinstance(v, bool):
            raise ValueError(f"{k} must be true or false")
        if want is int and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError(f"{k} must be a whole number")
        if want is str and not isinstance(v, str):
            raise ValueError(f"{k} must be text")
        if want is list and v is not None and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            raise ValueError(f"{k} must be a list of names")
        if k in _CHOICES and v not in _CHOICES[k]:
            raise ValueError(f"{k} must be one of: {', '.join(_CHOICES[k])}")
        if k == "model_folder":
            v = v.strip().strip('"')
            if v and not Path(v).is_dir():
                raise ValueError("That folder doesn't exist. Pick the folder that holds your model files.")
        if k == "num_ctx" and not 2048 <= v <= 1048576:
            raise ValueError("num_ctx must be between 2048 and 1048576")
        if k == "perf_temp_limit" and not 50 <= v <= 100:
            raise ValueError("perf_temp_limit must be between 50 and 100 °C")
        if k == "perf_cloud_cap" and not 0 <= v <= 10_000_000:
            raise ValueError("perf_cloud_cap must be between 0 and 10,000,000 tokens")
        if k == "perf_soak_minutes" and not 1 <= v <= 240:
            raise ValueError("perf_soak_minutes must be between 1 and 240")
        if k == "logs_keep_sessions" and not 1 <= v <= 1000:
            raise ValueError("logs_keep_sessions must be between 1 and 1,000")
        if k == "logs_keep_mb" and not 10 <= v <= 100_000:
            raise ValueError("logs_keep_mb must be between 10 and 100,000 MB")
        if k == "clip_lead_in_s" and not 3 <= v <= 15:
            raise ValueError("clip_lead_in_s must be between 3 and 15 seconds")
        if k == "chat_max_tools" and not 0 <= v <= 101:
            raise ValueError("chat_max_tools must be between 0 (model default) and 101 (no limit)")
        if k == "chat_max_minutes" and not 0 <= v <= 30:
            raise ValueError("chat_max_minutes must be between 0 (no limit) and 30")
        if k == "chat_image_budget" and not 1 <= v <= 12:
            raise ValueError("chat_image_budget must be between 1 and 12")
        if k == "chat_keep_days" and not 0 <= v <= 3650:
            raise ValueError("chat_keep_days must be between 0 (keep all) and 3650")
        if k == "chat_notify_after_s" and not 0 <= v <= 3600:
            raise ValueError("chat_notify_after_s must be between 0 and 3600 seconds")
        if k == "monitor_items" and (v is None or any(x not in MONITOR_ITEMS for x in v) or len(set(v)) != len(v)):
            raise ValueError(f"monitor_items must be a list from: {', '.join(MONITOR_ITEMS)}")
        changes[k] = v
    if any(k in PRESET_FIELDS for k in changes) and "preset" not in changes:
        changes["preset"] = ""  # editing the custom setup leaves the preset (roadmap Decision 8)
    return replace(s, **changes)


_CHOICES = {"provider": ("engine", "ollama"), "kv_cache": ("f16", "q8_0"),
            "check_mode": ("off", "review", "consensus"), "harness": tuple(AGENT_LOOPS),
            "thorough_provider": ("local",) + CLOUD_IDS,
            "quick_provider": ("local",) + CLOUD_IDS, "preset": ("",) + PRESET_IDS,
            "pack_source_kind": ("", "folder", "address", "github"),
            "log_level_app": LOG_LEVELS, "log_level_models": LOG_LEVELS,
            "chat_mode_default": ("auto", "quick", "thorough"), "chat_cards": CARDS_MODES,
            "chat_thinking_view": ("compact", "expanded", "hidden"), "chat_activity_view": ("compact", "expanded", "hidden"),
            "chat_text_size": ("small", "normal", "large"), "chat_density": ("roomy", "compact"),
            "parser_mode": PARSER_MODES, "docling_ocr": DOCLING_OCR_MODES}


class ChatRun:
    """One chat on the server: its agent session, the stored messages and the events of the current turn."""

    def __init__(self, chat_id: str, private: bool = False):
        self.id = chat_id
        self.private = private  # never saved, never listed, no content in the logs (owner, 2026-12-04)
        self.session = ChatSession()
        self.messages: list[dict] = []
        self.events: list[dict] = []  # events of the current turn, numbered from 0
        self.busy = False
        self.cond = threading.Condition()
        self.title = ""
        self.pinned = False
        self.created = time.time()

    def push(self, ev: dict) -> None:
        with self.cond:
            ev["i"] = len(self.events)
            self.events.append(ev)
            self.cond.notify_all()


CHAT_ID_RE = re.compile(r"[0-9a-f]{12}")
CHAT_EXPORT_FORMATS = ("md", "pdf", "docx", "html", "txt")
CHAT_ACTIONS = ("rename", "pin", "delete", "branch", "export", "window", "cards", "jobsheet")
JOBSHEET_FORMATS = ("pdf", "md", "docx")
CHAT_EXPORT_NAMES = {"md": "Markdown", "pdf": "PDF", "docx": "Word", "html": "HTML", "txt": "Text"}


def chat_title(messages: list[dict]) -> str:
    """A chat's default title: its first question."""
    for m in messages:
        if m.get("who") == "me" and str(m.get("text") or "").strip():
            return _cut(" ".join(str(m["text"]).split()), 80)
    return "New chat"


def _bot_text(m: dict) -> str:
    """A saved answer as plain text: what search and export read."""
    d = m.get("data") or {}
    parts = [d.get("title") or "", d.get("intro") or "", d.get("value") or ""]
    for st in d.get("steps") or []:
        parts += [st.get("title") or "", st.get("text") or ""]
    return "\n".join(x for x in parts if x) or str(m.get("text") or "")


def _cite(page: dict | None) -> str:
    return f" ({page['file']}, p.{page['page']})" if page else ""


def chat_markdown(title: str, messages: list[dict], when: float | None = None) -> str:
    """A chat as Markdown: questions, answers with their steps and page citations, and each answer's numbers."""
    out = [f"# {title}", "", f"_Exported from SmolAgent {datetime.fromtimestamp(when or time.time()):%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m.get("who") == "me":
            out += [f"**You:** {m.get('text') or ''}", ""]
            continue
        if m.get("who") != "bot":
            continue
        d = m.get("data") or {}
        out.append(f"**SmolAgent** · {m.get('header') or ''}" + (" · _stopped_" if m.get("stopped") else ""))
        out.append("")
        if d.get("title") and d.get("title") != "Answer":
            out += [f"## {d['title']}", ""]
        if d.get("intro"):
            out += [d["intro"], ""]
        if d.get("value"):
            out += [f"**{d['value']}**", ""]
        for i, st in enumerate(d.get("steps") or [], 1):
            out.append(f"{i}. **{st.get('title') or ''}** {st.get('text') or ''}{_cite(st.get('page'))}".rstrip())
            for chip in st.get("chips") or []:
                out.append(f"   - {chip}")
        if d.get("steps"):
            out.append("")
        kit = d.get("kit") or {}
        if kit.get("tools"):
            out += ["Tools: " + ", ".join(t["name"] for t in kit["tools"]), ""]
        if kit.get("fasteners"):
            out += ["Fasteners: " + "; ".join(f"{f['qty']} × {f['type']}" + (f" ({f['note']})" if f.get("note") else "")
                                             for f in kit["fasteners"]), ""]
        if d.get("sources"):
            out += ["Sources: " + ", ".join(f"{x['file']} p.{x['page']}" for x in d["sources"]), ""]
        st = m.get("stats") or {}
        if st.get("model"):
            bits = [st["model"]] + [f"{v} {k}" for k, v in (("s total", st.get("total_s")),
                                                              ("tool calls", st.get("tool_calls"))) if v is not None]
            out += [f"_{' · '.join(str(b) for b in bits)}_", ""]
    return "\n".join(out).rstrip() + "\n"


def _md_html(md_text: str) -> str:
    """The small Markdown chat_markdown and jobsheet_markdown write, as HTML: headings, bold, italics, numbered and
    bullet lists (checkboxes too), indented sub-items and tables."""
    html, lst = [], None
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        t = _lh(line)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])_(.+?)_(?!\w)", r"<i>\1</i>", t)
        t = t.replace("[ ] ", "&#9744; ")
        if line.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|[-:| ]+\|", lines[i + 1].strip()):
            if lst:
                html.append(f"</{lst}>")
                lst = None
            cells = lambda x: [c.strip() for c in _lh(x).strip().strip("|").split("|")]
            rows = [cells(line)]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            html.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in rows[0]) + "</tr>"
                        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</table>")
            continue
        m_ol, m_sub, m_ul = re.match(r"^\d+\. (.*)", t), re.match(r"^\s+- (.*)", t), re.match(r"^- (.*)", t)
        want = "ol" if m_ol else "ul" if m_ul else None
        if lst and want != lst and not m_sub:
            html.append(f"</{lst}>")
            lst = None
        if m_ol or m_ul:
            if lst != want:
                html.append(f"<{want}>")
                lst = want
            html.append(f"<li>{(m_ol or m_ul).group(1)}</li>")
        elif m_sub:
            html.append(f"<div class='chip'>– {m_sub.group(1)}</div>")
        elif t.startswith("## "):
            html.append(f"<h2>{t[3:]}</h2>")
        elif t.startswith("# "):
            html.append(f"<h1>{t[2:]}</h1>")
        elif t.strip():
            html.append(f"<p>{t}</p>")
        i += 1
    if lst:
        html.append(f"</{lst}>")
    return "".join(html)


def export_chat(title: str, messages: list[dict], fmt: str) -> bytes:
    md_text = chat_markdown(title, messages)
    if fmt == "md":
        return md_text.encode("utf-8")
    if fmt == "txt":
        return re.sub(r"\*\*|(?<![\w])_|_(?!\w)", "", md_text).encode("utf-8")
    body = _md_html(md_text)
    css = ("body{font-family:sans-serif;font-size:10pt;line-height:1.4}h1{font-size:16pt}h2{font-size:12pt;"
           "margin:6pt 0 2pt}p{margin:0 0 5pt 0}ol{margin:0 0 6pt 0}.chip{color:#5b616b;margin-left:18pt}")
    if fmt == "html":
        return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_lh(title)}</title>"
                f"<style>{css}body{{max-width:820px;margin:24px auto}}</style></head><body>{body}</body></html>").encode()
    if fmt == "pdf":
        import pymupdf as fitz

        story = fitz.Story(html=body, user_css=css)
        buf = io.BytesIO()
        writer = fitz.DocumentWriter(buf)
        page = fitz.paper_rect("a4")
        more = True
        while more:
            dev = writer.begin_page(page)
            more, _ = story.place(page + (48, 48, -48, -48))
            story.draw(dev)
            writer.end_page()
        writer.close()
        return buf.getvalue()
    if fmt == "docx":
        import docx

        d = docx.Document()
        for line in md_text.splitlines():
            plain = re.sub(r"\*\*|(?<![\w])_|_(?!\w)", "", line)
            if line.startswith("# "):
                d.add_heading(plain[2:], level=1)
            elif line.startswith("## "):
                d.add_heading(plain[3:], level=2)
            elif re.match(r"^\d+\. ", line):
                d.add_paragraph(re.sub(r"^\d+\. ", "", plain), style="List Number")
            elif re.match(r"^\s+- ", line):
                d.add_paragraph(plain.strip()[2:], style="List Bullet 2")
            elif line.strip():
                par = d.add_paragraph()
                for i, chunk in enumerate(re.split(r"\*\*", line)):  # **bold** runs
                    run = par.add_run(re.sub(r"(?<![\w])_|_(?!\w)", "", chunk))
                    run.bold = i % 2 == 1
        buf = io.BytesIO()
        d.save(buf)
        return buf.getvalue()
    raise ValueError(f"format must be one of: {', '.join(CHAT_EXPORT_FORMATS)}")


def jobsheet_markdown(data: dict, question: str = "") -> str:
    """A job sheet for the garage (Stage 4.5): steps with their source and tier, job help and the flow."""
    tier = lambda st: SOURCE_TIER_NAMES.get(st.get("tier") or ("manual" if st.get("page") else "general"), "")
    k = data.get("kit") or {}
    out = [f"# {data.get('title') or 'Job sheet'}", ""]
    if question:
        out += [f"_Question: {question}_", ""]
    if data.get("intro"):
        out += [data["intro"], ""]
    if k.get("time") or k.get("difficulty"):
        out += [" · ".join(x for x in (f"Time: {k['time']} (estimate)" if k.get("time") else "",
                                        f"Difficulty: {k['difficulty']} (estimate)" if k.get("difficulty") else "") if x), ""]
    if k.get("before"):
        out += ["## Before you start", *[f"- [ ] {x}" for x in k["before"]], ""]
    out.append("## Steps" if data.get("kind") != "diag" else "## Likely causes")
    for i, st in enumerate(data.get("steps") or [], 1):
        lvl = f"{st['level']}: " if st.get("level") else ""
        out.append(f"{i}. [ ] **{lvl}{st.get('title') or ''}** {st.get('text') or ''} "
                   f"— {tier(st)}{_cite(st.get('page'))}".rstrip())
        for c in st.get("checks") or []:
            out.append(f"   - {c}")
        for chip in st.get("chips") or []:
            out.append(f"   - {chip}")
    out.append("")
    if k.get("tools"):
        out += ["## Tools", *[f"- {t['name']}" + (f" (step{'s' if len(t['steps']) > 1 else ''} {', '.join(map(str, t['steps']))})"
                                 if t.get("steps") else "")
                              for t in k["tools"]], ""]
    if k.get("parts"):
        out += ["## Parts", *[f"- {x['qty']} × {x['name']}" + (f" — {x['note']}" if x.get("note") else "")
                              + _cite(x.get("page")) for x in k["parts"]], ""]
    if k.get("torques") or k.get("fasteners"):
        out += ["## Torque", "| Fastener | Torque | Step | Source |", "|---|---|---|---|"]
        for t in k.get("torques") or []:
            src = f"{t['page']['file']} p.{t['page']['page']}" if t.get("page") else "—"
            out.append(f"| {t['fastener']} | {t['value']}{' — ' + t['note'] if t.get('note') else ''} | "
                       f"{t.get('step') or ''} | {src} |")
        for f in k.get("fasteners") or []:
            if f.get("note"):
                src = f"{f['page']['file']} p.{f['page']['page']}" if f.get("page") else "—"
                out.append(f"| {f['qty']} × {f['type']} | {f['note']} | {f.get('step') or ''} | {src} |")
        out.append("")
    if k.get("after"):
        out += ["## After the job", *[f"- [ ] {x}" for x in k["after"]], ""]
    for d in (data.get("diagram"), data.get("diagram2")):
        if d and d.get("mermaid"):
            out += [f"## {d.get('title') or 'Diagram'}", "```mermaid", d["mermaid"], "```", ""]
    if data.get("sources"):
        out += ["Sources: " + ", ".join(f"{x['file']} p.{x['page']}" for x in data["sources"]), ""]
    return "\n".join(out).rstrip() + "\n"


def export_jobsheet(data: dict, fmt: str, question: str = "", svgs: list[str] | None = None,
                    pngs: list[bytes] | None = None) -> bytes:
    """The job sheet as Markdown, PDF or Word. PDF and Word show the diagrams as pictures: PNGs the app drew
    (exactly as on screen), else SVGs drawn here; without either, the flow is the numbered step list on the sheet."""
    md_text = jobsheet_markdown(data, question)
    if fmt == "md":
        return md_text.encode("utf-8")
    text_only = re.sub(r"(?ms)^## [^\n]*\n```mermaid\n.*?```\n", "", md_text)
    pics: list[bytes] = [x for x in (pngs or []) if x[:8] == b"\x89PNG\r\n\x1a\n"][:3]
    import pymupdf as fitz

    for svg in (svgs or [])[:3 - len(pics)]:
        try:
            doc = fitz.open(stream=svg.encode("utf-8"), filetype="svg")
            pics.append(doc[0].get_pixmap(dpi=150).tobytes("png"))
        except Exception:  # noqa: BLE001 - a diagram that won't draw is left out; the steps are on the sheet
            continue
    if fmt == "pdf":
        body = _md_html(text_only)
        css = ("body{font-family:sans-serif;font-size:10pt;line-height:1.4}h1{font-size:16pt}h2{font-size:12pt;"
               "margin:8pt 0 3pt}p{margin:0 0 4pt 0}ol,ul{margin:0 0 6pt 0}li{margin:0 0 2pt 0}"
               ".chip{color:#5b616b;margin-left:18pt}table{border-collapse:collapse;margin:2pt 0 6pt 0}"
               "th,td{border:0.5pt solid #c9ccd1;padding:2pt 6pt;text-align:left}th{background:#f4f5f7}")
        story = fitz.Story(html=body, user_css=css)
        buf = io.BytesIO()
        writer = fitz.DocumentWriter(buf)
        page = fitz.paper_rect("a4")
        more = True
        while more:
            dev = writer.begin_page(page)
            more, _ = story.place(page + (48, 48, -48, -48))
            story.draw(dev)
            writer.end_page()
        writer.close()
        if not pics:
            return buf.getvalue()
        out = fitz.open(stream=buf.getvalue(), filetype="pdf")
        for png in pics:
            pg = out.new_page(width=page.width, height=page.height)
            pg.insert_text((48, 60), "Diagram", fontsize=13)
            pg.insert_image(fitz.Rect(48, 76, page.width - 48, page.height - 48), stream=png, keep_proportion=True)
        return out.tobytes()
    if fmt == "docx":
        import docx
        from docx.shared import Inches

        d = docx.Document()
        table: list[list[str]] = []

        def flush() -> None:
            if table:
                t = d.add_table(rows=0, cols=len(table[0]))
                t.style = "Table Grid"
                for row in table:
                    cells = t.add_row().cells
                    for i, v in enumerate(row[:len(cells)]):
                        cells[i].text = v
                table.clear()
        for line in text_only.splitlines():
            plain = re.sub(r"\*\*|(?<![\w])_|_(?!\w)", "", line).replace("[ ] ", "☐ ")
            if line.startswith("|"):
                if not re.fullmatch(r"\|[-| ]+\|", line.strip()):
                    table.append([c.strip() for c in plain.strip().strip("|").split("|")])
                continue
            flush()
            if line.startswith("# "):
                d.add_heading(plain[2:], level=1)
            elif line.startswith("## "):
                d.add_heading(plain[3:], level=2)
            elif re.match(r"^\d+\. ", line):
                d.add_paragraph(re.sub(r"^\d+\. ", "", plain), style="List Number")
            elif re.match(r"^\s+- ", line):
                d.add_paragraph(plain.strip()[2:], style="List Bullet 2")
            elif line.startswith("- "):
                d.add_paragraph(plain[2:], style="List Bullet")
            elif line.strip():
                d.add_paragraph(plain)
        flush()
        for png in pics:
            d.add_heading("Diagram", level=2)
            d.add_picture(io.BytesIO(png), width=Inches(6.2))
        buf = io.BytesIO()
        d.save(buf)
        return buf.getvalue()
    raise ValueError(f"format must be one of: {', '.join(JOBSHEET_FORMATS)}")


class Chats:
    """Chats kept in memory and saved to <chats folder>/<id>.json after every answer (private chats never are).
    The folder is Settings → Chat → Storage (default data_dir()/chats)."""

    def __init__(self, core: "Core"):
        self.core = core
        self.runs: dict[str, ChatRun] = {}
        self.lock = threading.Lock()
        self._pruned = 0.0
        self.prune()

    @property
    def dir(self) -> Path:
        s = self.core.get_settings()
        d = Path(s.chats_folder) if s.chats_folder else data_dir() / "chats"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _file(self, chat_id: str) -> Path:
        return self.dir / f"{chat_id}.json"

    def _load(self, chat_id: str) -> dict | None:
        try:
            return json.loads(self._file(chat_id).read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def get(self, chat_id: str | None, private: bool = False) -> ChatRun:
        with self.lock:
            if chat_id and chat_id in self.runs:
                return self.runs[chat_id]
            if chat_id and CHAT_ID_RE.fullmatch(chat_id) and self._file(chat_id).exists():
                run = ChatRun(chat_id)
                raw = self._load(chat_id) or {}
                run.messages = raw.get("messages", []) if isinstance(raw.get("messages"), list) else []
                run.title, run.pinned = str(raw.get("title") or ""), bool(raw.get("pinned"))
                run.created = raw.get("created") or self._file(chat_id).stat().st_mtime
                self._restore(run)
            else:
                run = ChatRun(secrets.token_hex(6), private=private)
            self.runs[run.id] = run
            return run

    @staticmethod
    def _restore(run: ChatRun) -> None:
        """A reopened chat remembers its questions and answers in short form, so a follow-up knows what came before."""
        q = None
        for m in run.messages:
            if m.get("who") == "me":
                q = str(m.get("text") or "")
                logs = [a for a in m.get("att") or [] if a.get("kind") == "csv"][:DATA_MAX_FILES]
                for a in logs:  # Stage 6: the chat's CSV logs stay usable as data1, data2 … (numbered as when asked)
                    path = upload_path(run.id, str(a.get("id") or ""))  # None if deleted: the tool says so
                    run.session.data_files[f"data{len(run.session.data_files) + 1}"] = \
                        {"path": str(path or ""), "name": str(a.get("name") or "log.csv")}
            elif m.get("who") == "bot" and q is not None:
                d = m.get("data") or {}
                run.session.history.append((q[-300:], f"{d.get('title') or 'Answer'}: {(d.get('intro') or '')[:200]}"))
                q = None

    def latest(self) -> str | None:
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return files[0].stem if files else None

    def save(self, run: ChatRun) -> None:
        if run.private:
            return
        tmp = self.dir / f"{run.id}.json.tmp"
        tmp.write_text(json.dumps({"id": run.id, "title": run.title, "pinned": run.pinned, "created": run.created,
                                   "updated": time.time(), "messages": run.messages}), "utf-8")
        os.replace(tmp, self._file(run.id))

    def meta(self, run: ChatRun) -> dict:
        return {"id": run.id, "title": run.title or chat_title(run.messages), "pinned": run.pinned,
                "private": run.private, "busy": run.busy}

    def list(self, query: str = "", limit: int = 300) -> list[dict]:
        """Saved chats, pinned first, then the latest first. A query matches any word of any question or answer."""
        self.prune()
        words = [w for w in query.lower().split() if w]
        out = []
        for f in self.dir.glob("*.json"):
            if not CHAT_ID_RE.fullmatch(f.stem):
                continue
            run = self.runs.get(f.stem)
            raw = {"messages": run.messages, "title": run.title, "pinned": run.pinned} if run else self._load(f.stem)
            if not isinstance(raw, dict):
                continue
            msgs = raw.get("messages") if isinstance(raw.get("messages"), list) else []
            title = str(raw.get("title") or "") or chat_title(msgs)
            if words:
                hay = (title + "\n" + "\n".join(str(m.get("text") or "") if m.get("who") == "me" else _bot_text(m)
                                                for m in msgs)).lower()
                if not all(w in hay for w in words):
                    continue
            try:
                updated = f.stat().st_mtime
            except OSError:
                continue
            out.append({"id": f.stem, "title": title, "pinned": bool(raw.get("pinned")), "updated": updated,
                        "questions": sum(1 for m in msgs if m.get("who") == "me")})
        out.sort(key=lambda r: (not r["pinned"], -r["updated"]))
        for r in out:
            r["updated"] = round(r["updated"])
        return out[:limit]

    def rename(self, run: ChatRun, title: str) -> None:
        run.title = _cut(" ".join(str(title).split()), 120)
        self.save(run)

    def pin(self, run: ChatRun, pinned: bool) -> None:
        run.pinned = bool(pinned)
        self.save(run)

    def delete(self, chat_id: str) -> bool:
        with self.lock:
            run = self.runs.get(chat_id)
            if run is not None and run.busy:
                raise ValueError("the chat is answering; stop it first")
            self.runs.pop(chat_id, None)
        f = self._file(chat_id)
        if f.exists():
            f.unlink()
            return True
        return run is not None

    def branch(self, run: ChatRun, upto: int) -> ChatRun:
        """A new chat holding this one's messages up to and including message `upto` (an answer)."""
        if not 0 <= upto < len(run.messages):
            raise ValueError("no such message")
        new = self.get(None, private=run.private)
        new.messages = json.loads(json.dumps(run.messages[:upto + 1]))
        new.title = _cut(f"{run.title or chat_title(run.messages)} (branch)", 120)
        self._restore(new)
        self.save(new)
        return new

    def prune(self) -> int:
        """Settings → Chat → auto-delete: chats not opened for chat_keep_days are deleted; pinned ones stay.
        Runs at most once an hour."""
        days = self.core.get_settings().chat_keep_days
        if not days or time.time() - self._pruned < 3600:
            return 0
        self._pruned = time.time()
        cut, n = time.time() - days * 86400, 0
        for f in self.dir.glob("*.json"):
            try:
                if f.stat().st_mtime >= cut or f.stem in self.runs:
                    continue
                raw = self._load(f.stem)
                if isinstance(raw, dict) and raw.get("pinned"):
                    continue
                f.unlink()
                n += 1
            except OSError:
                continue
        if n:
            TELEMETRY.app("chat", f"Deleted {n} chat(s) older than {days} days")
        return n

    def move(self, folder: str) -> dict:
        """Settings → Chat → Storage: copy every chat to `folder`, switch, then delete the old copies."""
        old = self.dir
        new = Path(folder).expanduser()
        if not folder or not new.is_absolute():
            raise ValueError("pick a folder")
        if new.resolve() == old.resolve():
            return {"moved": 0, "folder": str(new)}
        new.mkdir(parents=True, exist_ok=True)
        files = [f for f in old.glob("*.json") if CHAT_ID_RE.fullmatch(f.stem)]
        for f in files:
            shutil.copy2(f, new / f.name)
        for f in files:
            if not (new / f.name).exists() or (new / f.name).stat().st_size != f.stat().st_size:
                raise OSError(f"copy of {f.name} didn't verify; nothing was moved")
        self.core.update_settings(lambda st: replace(st, chats_folder=str(new)))
        for f in files:
            with contextlib.suppress(OSError):
                f.unlink()
        TELEMETRY.app("chat", f"Moved {len(files)} chat(s) to {new}")
        return {"moved": len(files), "folder": str(new)}

    def ask(self, run: ChatRun, question: str, mode: str, attachments: list[dict] | None = None,
            refs: list[dict] | None = None, keep_going: bool = False) -> None:
        """Start a turn on a worker thread. Caller has checked run.busy."""
        with run.cond:
            run.busy = True
            run.events = []
        run.session.stop.clear()  # a Stop pressed after the last answer must not end this one
        if keep_going:
            question = KEEP_GOING_LABEL
        me = {"who": "me", "text": question}
        if keep_going:
            me["keep_going"] = True
        if attachments:
            me["att"] = [{"id": a["id"], "name": a["name"], "kind": a["kind"]} for a in attachments]
        if refs:
            me["refs"] = [{"label": str(r.get("label") or "")[:200], "kind": r.get("kind")} for r in refs]
        run.messages.append(me)
        focus = next(({"file": r.get("file"), "page": r.get("page"), "x": r.get("x"), "y": r.get("y")}
                      for r in refs or [] if r.get("kind") == "page"), None)
        started = time.monotonic()

        def work() -> None:
            searched: list[str] = []
            # every App and Models record of this turn; a private chat's records carry no content
            _log_ctx.set({"chat": run.id, "purpose": "answer", **({"private": True} if run.private else {})})
            tools: list[dict] = []  # the turn's tool activity, saved with the answer (Stage 3 owner review)
            TELEMETRY.app("chat", f"Question ({mode}, {len(question)} characters"
                          + (f", {len(attachments)} attachment(s)" if attachments else "")
                          + (f", {len(refs)} pointer(s)" if refs else "") + ")", mode=mode)
            TELEMETRY.app("chat", "Question text", lvl="detail", question=question,
                          attachments=[a["name"] for a in attachments or []], refs=refs or None)
            try:
                for ev in self.core.ask(question, run.session, mode, structured=True, attachments=attachments,
                                        refs=refs, keep_going=keep_going):
                    if ev.kind in ("delta", "thinking"):
                        run.push({"kind": ev.kind, "text": ev.text})
                    elif ev.kind == "who":
                        run.push({"kind": "who", "header": ev.text, "model": (ev.data or {}).get("model")})
                    elif ev.kind in ("tool", "meter"):
                        d = ev.data or {}
                        run.push({"kind": ev.kind, **d})
                        if ev.kind == "tool" and d.get("phase") == "start":
                            tools.append({"id": d.get("id"), "label": d.get("label") or d.get("name")})
                        elif ev.kind == "tool":
                            for t in reversed(tools):
                                if t.get("id") == d.get("id") and "ok" not in t:
                                    t.update(ok=d.get("ok"), summary=d.get("summary"), seconds=d.get("seconds"))
                                    break
                    elif ev.kind == "step":
                        plain = re.sub(r"^\[[^\]]+\] ", "", ev.text)  # "[model] searched …" in a two-model check
                        if plain.startswith("searched ") and plain[len("searched "):].strip('"') not in searched:
                            searched.append(plain[len("searched "):].strip('"'))
                        run.push({"kind": "step", "text": ev.text, "tool": bool((ev.data or {}).get("tool"))})
                    elif ev.kind == "answer":
                        live = ev.live or {}
                        msg = {"who": "bot", "header": ev.header, "data": ev.data,
                               "secs": round(time.monotonic() - started), "searched": searched,
                               "ctx": {"used": run.session.ctx_used, "max": self.core.settings.num_ctx},
                               "stats": {**(live.get("stats") or {}), "total_s": round(time.monotonic() - started, 1)}}
                        if live.get("thinking"):
                            msg["thinking"] = live["thinking"]  # D4: kept in the chat file, never sent back
                        if tools:
                            msg["tools"] = [{k: v for k, v in t.items() if k != "id"} for t in tools]
                        if live.get("stopped"):
                            msg["stopped"] = True
                        if live.get("budget_hit"):
                            msg["budget_hit"] = True
                        if focus:
                            msg["focus"] = focus
                        if refs or attachments:
                            kinds = {a["kind"] for a in attachments or []}
                            msg["badge"] = ("Pointed question" if refs else "Photo" if "image" in kinds
                                            else "Spec sheet" if "pdf" in kinds else "Datalog")
                        run.messages.append(msg)
                        run.push({"kind": "answer", **msg})
                        TELEMETRY.app("chat", f"Answer in {msg['secs']} s: {ev.header}",
                                      kind=(ev.data or {}).get("kind"), steps=len((ev.data or {}).get("steps") or []),
                                      searched=searched, context_used=run.session.ctx_used)
                        st = self.core.settings
                        if (st.web_tips or st.web_exp) and (ev.data or {}).get("kind") in ("howto", "diag"):
                            run.push({"kind": "step", "text": "searching the web for tips and owner experiences"})
                            try:
                                extras = self.core.web_extras(ev.data)
                            except Exception as e:  # the manual answer stands; say why there are no extras
                                extras = {"tips": {}, "exp": {}, "error": f"Web extras failed: {_one_line(e)}"}
                            if extras is not None:
                                msg["extras"] = extras
                                run.push({"kind": "extras", "at": len(run.messages) - 1, "extras": extras})
                    else:
                        TELEMETRY.error("chat", ev.text)
                        run.messages.append({"who": "error", "text": ev.text})
                        run.push({"kind": "error", "text": ev.text})
            except Exception as e:  # never leave the UI waiting
                TELEMETRY.error("chat", f"Something went wrong: {_one_line(e)}", e)
                run.messages.append({"who": "error", "text": f"Something went wrong: {_one_line(e)}"})
                run.push({"kind": "error", "text": f"Something went wrong: {_one_line(e)}"})
            finally:
                try:
                    self.save(run)
                except OSError:
                    pass
                with run.cond:
                    run.busy = False
                run.push({"kind": "done"})

        threading.Thread(target=work, name=f"chat-{run.id}", daemon=True).start()


def open_in_os(path: Path) -> None:
    """Open a file or folder the way a double-click would (Explorer on Windows)."""
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606 - a path the app made itself
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---- phone photos over the local network (roadmap Stage 5) ----
PHONE_LINK_MINUTES = 15  # a QR link works this long, then the listener closes
PHONE_MAX_UPLOADS = 20
PHONE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SmolAgent: send photos</title>
<style>body{font:16px system-ui,sans-serif;margin:0;padding:20px;background:#15171a;color:#eceef1}
h1{font-size:20px;margin:0 0 6px}p{color:#a9aeb6;margin:0 0 18px}label{display:block;text-align:center;padding:16px;
border-radius:12px;margin:0 0 12px;font-weight:600;background:#ff6a13;color:#fff}label.alt{background:#2a2e34;color:#eceef1}
input{display:none}ul{list-style:none;padding:0;margin:16px 0 0}li{padding:8px 0;border-bottom:1px solid #2a2e34;
display:flex;justify-content:space-between;gap:8px}.ok{color:#4cc38a}.bad{color:#ff5c5c}</style></head><body>
<h1>Send photos to SmolAgent</h1><p>They appear as attachments in the chat on your computer.</p>
<label>Take a photo<input type="file" accept="image/*" capture="environment" multiple id="cam"></label>
<label class="alt">Choose from gallery<input type="file" accept="image/*" multiple id="gal"></label>
<ul id="l"></ul><script>
const l=document.getElementById('l');
async function send(files){for(const f of files){const li=document.createElement('li');li.textContent=f.name||'photo';
const s=document.createElement('span');s.textContent='sending…';li.appendChild(s);l.prepend(li);
try{const r=await fetch(location.pathname+'/upload?name='+encodeURIComponent(f.name||'photo.jpg'),{method:'POST',body:f,
headers:{'Content-Type':f.type||'image/jpeg'}});const j=await r.json().catch(()=>({}));
if(!r.ok)throw new Error(j.error||('HTTP '+r.status));s.textContent='sent';s.className='ok'}
catch(e){s.textContent=e.message;s.className='bad'}}}
for(const id of ['cam','gal'])document.getElementById(id).addEventListener('change',e=>{send([...e.target.files]);e.target.value=''});
</script></body></html>"""


def lan_ip() -> str | None:
    """This computer's address on the local network (the interface that would route outward), or None."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # UDP connect sends nothing; it only picks the interface
        ip = s.getsockname()[0]
    except OSError:
        ip = None
    finally:
        s.close()
    return ip if ip and not ip.startswith("127.") else None


def qr_svg(text: str) -> str:
    """A QR code for `text` as inline SVG (segno, BSD-3)."""
    import segno

    buf = io.BytesIO()
    segno.make(text, error="m").save(buf, kind="svg", scale=5, border=2, xmldecl=False, svgns=True,
                                     dark="#111111", light="#ffffff")
    svg = buf.getvalue().decode()
    m = re.search(r'width="(\d+)" height="(\d+)"', svg)  # a viewBox so the page can size it
    return svg.replace(m.group(0), f'{m.group(0)} viewBox="0 0 {m.group(1)} {m.group(2)}"', 1) if m else svg


class PhoneLink:
    """A short-lived upload page for the phone (Stage 5). Listens on the local network only while a link is open: a
    random token in the URL, PHONE_LINK_MINUTES to use it, PHONE_MAX_UPLOADS photos, then the listener closes.
    The page and its upload route are all it serves; the app's own API stays on 127.0.0.1."""

    def __init__(self, port: int = 0, ip: Callable[[], str | None] = lan_ip) -> None:
        self.port, self._ip = port, ip
        self.httpd: ThreadingHTTPServer | None = None
        self.token: str | None = None
        self.chat = ""
        self.expires = 0.0
        self.got: list[dict] = []
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def start(self, chat: str) -> dict:
        if not re.fullmatch(r"[0-9a-f]{12}", chat or ""):
            raise ValueError("unknown chat")
        ip = self._ip()
        if ip is None:
            raise RuntimeError("This computer isn't on a local network, so the phone can't reach it.")
        with self._lock:
            self.token, self.chat, self.got = secrets.token_urlsafe(16), chat, []
            self.expires = time.time() + PHONE_LINK_MINUTES * 60
            if self.httpd is None:
                self.httpd = ThreadingHTTPServer(("0.0.0.0", self.port), self._handler())
                self.httpd.daemon_threads = True
                threading.Thread(target=self.httpd.serve_forever, name="phone-link", daemon=True).start()
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(PHONE_LINK_MINUTES * 60 + 1, self.stop)
            self._timer.daemon = True
            self._timer.start()
            port = self.httpd.server_address[1]
        url = f"http://{ip}:{port}/p/{self.token}"
        logging.getLogger("smolagent").info("phone link open on %s:%s for %d min", ip, port, PHONE_LINK_MINUTES)
        return {"url": url, "svg": qr_svg(url), "expires_in": PHONE_LINK_MINUTES * 60}

    def stop(self) -> None:
        with self._lock:
            self.token = None
            httpd, self.httpd = self.httpd, None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if httpd is not None:
            threading.Thread(target=lambda: (httpd.shutdown(), httpd.server_close()), daemon=True).start()

    def poll(self, since: int = 0) -> dict:
        with self._lock:
            active = self.token is not None and time.time() < self.expires
            return {"active": active, "chat": self.chat, "uploads": self.got[max(0, since):],
                    "count": len(self.got), "expires_in": max(0, round(self.expires - time.time())) if active else 0}

    def _valid(self, token: str) -> bool:
        with self._lock:
            return (self.token is not None and time.time() < self.expires
                    and secrets.compare_digest(token.encode(), self.token.encode()))

    def _handler(self):
        link = self

        class H(BaseHTTPRequestHandler):
            server_version = "SmolAgentPhone"

            def log_message(self, fmt, *args):  # noqa: D102
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj: dict, code: int = 200) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json")

            def _token(self) -> tuple[str, str]:
                parts = urlparse(self.path).path.split("/")  # "", "p", token, [upload]
                if len(parts) < 3 or parts[1] != "p":
                    return "", ""
                return parts[2], "/".join(parts[3:])

            def do_GET(self):  # noqa: N802
                tok, rest = self._token()
                if rest or not link._valid(tok):
                    return self._send(404, b"This link has expired. Make a new one on the computer.",
                                      "text/plain; charset=utf-8")
                self._send(200, PHONE_PAGE.encode(), "text/html; charset=utf-8")

            def do_POST(self):  # noqa: N802
                tok, rest = self._token()
                if rest != "upload" or not link._valid(tok):
                    return self._json({"error": "This link has expired. Make a new one on the computer."}, 404)
                n = int(self.headers.get("Content-Length") or 0)
                if n > UPLOAD_MAX:
                    return self._json({"error": "Photos must be under 25 MB."}, 413)
                with link._lock:
                    if len(link.got) >= PHONE_MAX_UPLOADS:
                        return self._json({"error": f"{PHONE_MAX_UPLOADS} photos per link: make a new link."}, 429)
                    chat = link.chat
                data = self.rfile.read(n) if n else b""
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if not ctype.startswith("image/"):
                    return self._json({"error": "Send a photo (JPEG, PNG or WebP)."}, 400)
                try:
                    uid = save_upload(chat, data, ctype)
                except ValueError as e:
                    msg = str(e) if ctype in UPLOAD_TYPES else "That photo format isn't supported: set the camera to JPEG (Most Compatible)."
                    return self._json({"error": msg}, 400)
                q = parse_qs(urlparse(self.path).query)
                name = Path((q.get("name") or ["photo.jpg"])[0]).name[:120] or "photo.jpg"
                with link._lock:
                    link.got.append({"id": uid, "name": name, "kind": "image"})
                return self._json({"ok": True})

        return H


class Server:
    """Serves ui/ and the JSON API on 127.0.0.1. start() returns the URL to open (it carries the token)."""

    def __init__(self, core: "Core", ui_dir: Path, port: int = 0):
        self.core, self.ui_dir, self.port = core, Path(ui_dir), port
        self.token = secrets.token_urlsafe(32)
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.chats = Chats(core)
        self.perf = PerfControl(core)
        self.phone = PhoneLink()
        self.open_window: Callable[[str, str], None] | None = None  # set by main(): opens a pywebview window
        self.pulls: dict[str, dict] = {}  # model name -> {done, total, status, error, finished}
        self.engine_task: dict = {}  # {action, text, pct, error, finished}
        self.index_task: dict = {}  # {folder, text, pct, report, error, finished}
        self.setup_task: dict = {}  # {items: [{name, pct, status, error}], finished, error}
        self.docling_task: dict = {}  # Download/repair Docling model: {pct, text, status, error, finished}
        self.pick_folder: Callable[[], str | None] | None = None  # set by main(): the Windows folder picker
        self.save_file: Callable[[str, str], str | None] | None = None  # set by main(): Save As (folder, name)
        self.notify: Callable[[], None] | None = None  # set by main(): flash the taskbar button (answer ready)
        self.exported: set[str] = set()  # log exports made this run: the only files /api/logs/open opens
        TELEMETRY.add_secret(self.token)

    # ---- Library and first-run setup (roadmap Stage 13) ----
    def start_index(self, folder: str, force: bool = False) -> str | None:
        """Index the folder in the background; `force` re-reads every manual (Re-index all, after a parser change)."""
        folder = folder.strip().strip('"')
        if not folder or not Path(folder).is_dir():
            return "That folder doesn't exist. Pick the folder that holds your PDF manuals."
        if self.index_task and not self.index_task.get("finished"):
            return "Indexing is already running."
        task = {"folder": folder, "text": "Indexing…", "pct": 0, "report": None, "error": None, "finished": False}
        self.index_task = task
        self.core.update_settings(lambda st: replace(st, pdf_folder=folder))

        def progress(name: str, done: int, total: int, page: int | None = None, pages: int | None = None) -> None:
            if page is None:
                task.update(text=f"Indexed {name} ({done}/{total})", pct=int(done * 100 / total) if total else 100)
            else:
                frac = (done + (page / pages if pages else 0)) / total if total else 0
                task.update(text=f"Reading {name}: page {page} of {pages} ({done + 1}/{total} files)", pct=int(frac * 100))

        def run() -> None:
            try:
                r = self.core.index_folder(folder, progress, force=force)
                task["report"] = {"added": r.added, "updated": r.updated, "removed": r.removed,
                                  "skipped": [list(x) for x in r.skipped], "no_text_pages": len(r.no_text_pages)}
                n = len(r.added) + len(r.updated)
                task["text"] = (f"Done: {len(r.added)} added, {len(r.updated)} updated, {len(r.removed)} removed"
                                + (f", {len(r.skipped)} skipped" if r.skipped else "") + "." if n or r.removed or r.skipped
                                else "Done: no new or changed PDFs.")
                task["pct"] = 100
            except Exception as e:
                task["error"] = f"Indexing failed: {_one_line(e)}"
            finally:
                task["finished"] = True

        threading.Thread(target=run, name="index", daemon=True).start()
        return None

    def start_setup_download(self) -> str | None:
        """Wizard step 4: install + start the built-in engine if needed, then download the missing models."""
        if self.setup_task and not self.setup_task.get("finished"):
            return "The download is already running."
        s = self.core.get_settings()
        want = [m for r in ROLES for p, m, _ in [role(s, r)] if p == "local"]
        if s.check_mode != "off":
            want.append(s.check_model)
        want = list(dict.fromkeys(m for m in want if m))
        items = ([{"name": "engine", "pct": 0, "status": "waiting", "error": None}]
                 if s.provider == "engine" else []) + [{"name": m, "pct": 0, "status": "waiting", "error": None} for m in want]
        if docling_available():  # the 2B is downloaded even on a CPU-only PC: it is the default for a later GPU
            items.append({"name": DOCLING_SETUP_ITEM, "pct": 0, "status": "waiting", "error": None})
        task = {"items": items, "finished": False, "error": None}
        self.setup_task = task

        def run() -> None:
            try:
                if s.provider == "engine":
                    it = items[0]
                    while self.core.engine_job():  # the startup install may already be running
                        it["status"] = f"{self.core.engine_job()}…"
                        time.sleep(0.5)
                    it["status"] = "installing"

                    def prog(*a) -> None:
                        if len(a) >= 3 and a[2]:
                            it["pct"] = int(a[1] * 100 / a[2])
                        elif len(a) == 1:
                            it["status"] = str(a[0])
                    self.core.install_engine(prog, phase=prog)
                    if not self.core.engine.running():
                        it["status"] = "starting"
                        self.core.start_engine()
                    it.update(pct=100, status="running")
                models = self.core.models()
                have = {m.name for m in models.installed()}
                mine = {m.name for m in self.core.local_models()}  # in the user's own folder: added, not downloaded
                for it in items:
                    if it["name"] in ("engine", DOCLING_SETUP_ITEM):
                        continue
                    if it["name"] in have or _tagged(it["name"]) in have:
                        it.update(pct=100, status="already downloaded")
                        continue
                    it["status"] = "downloading"
                    try:
                        for pr in self.core.fetch_model(it["name"]):
                            it["status"] = pr.status if pr.status in ("checking the file", "copying to the engine") \
                                else "downloading"
                            if pr.total:
                                it["pct"] = max(it["pct"], int(pr.completed * 100 / pr.total))
                        it.update(pct=100, status="ready" if it["name"] in mine else "downloaded")
                    except Exception as e:
                        it.update(status="failed", error=_one_line(e))
                self.core.preload_async()
            except Exception as e:
                task["error"] = _one_line(e)
            finally:
                try:  # after the local engine: never blocks the app, a failure only means Docling Standard
                    for it in items:
                        if it["name"] == DOCLING_SETUP_ITEM:
                            self._docling_item(it)
                finally:
                    task["finished"] = True

        threading.Thread(target=run, name="setup-download", daemon=True).start()
        return None

    def _docling_item(self, it: dict) -> dict:
        """Download the Docling 2B model into the progress row `it` ({pct, status, error})."""
        it["status"] = "downloading"

        def prog(pct: int, text: str) -> None:  # text: "Downloading Docling document-understanding model (2B)"
            it.update(pct=max(it.get("pct") or 0, int(pct)), status="downloading" if pct < 100 else "downloaded",
                      text=text)
        st = self.core.ensure_docling(prog)
        if st["status"] in ("present", "downloaded"):
            it.update(pct=100, status="already downloaded" if st["status"] == "present" else "downloaded")
        else:
            it.update(status="failed", error=f"{st.get('error')} (SmolAgent uses Docling Standard)")
        return st

    def start_docling_download(self) -> str | None:
        """Settings → Library: Download/repair Docling model, in the background."""
        if self.docling_task and not self.docling_task.get("finished"):
            return "The Docling model download is already running."
        if not docling_available():
            return "Docling isn't installed in this build (use Start SmolAgent.bat), so the legacy parser is used."
        task = {"name": DOCLING_SETUP_ITEM, "pct": 0, "status": "starting", "error": None, "finished": False}
        self.docling_task = task

        def run() -> None:
            try:
                self._docling_item(task)
            except Exception as e:
                task.update(status="failed", error=_one_line(e))
            finally:
                task["finished"] = True

        threading.Thread(target=run, name="docling-download", daemon=True).start()
        return None

    # ---- background work for Settings (roadmap Stage 8) ----
    def start_pull(self, name: str) -> str | None:
        """Pull a model in the background. Returns an error text, or None when started."""
        name = name.strip()
        if not name or len(name) > 200 or any(c.isspace() for c in name):
            return "Type a model name such as qwen3:8b."
        if any(not p["finished"] for p in self.pulls.values()):
            return "Another download is still running."
        try:
            self.core.models()
        except EngineError as e:
            return str(e)
        job = {"done": 0, "total": 0, "status": "starting", "error": None, "finished": False}
        self.pulls[name] = job

        def run() -> None:
            try:
                for pr in self.core.fetch_model(name):
                    job.update(status=pr.status, done=max(job["done"], pr.completed), total=max(job["total"], pr.total))
                self.core.model_pulled(name)
            except Exception as e:  # shown next to the model in Settings
                job["error"] = f"Download failed: {_one_line(e)}"
            finally:
                job["finished"] = True

        threading.Thread(target=run, name=f"pull-{name}", daemon=True).start()
        return None

    def start_engine_task(self, action: str) -> str | None:
        """install | update | start | restart the built-in engine in the background."""
        if self.core.engine_job() or (self.engine_task and not self.engine_task.get("finished")):
            return ENGINE_BUSY_TEXT.format(job=self.core.engine_job() or "busy")
        task = {"action": action, "text": "Working…", "pct": None, "error": None, "finished": False}
        self.engine_task = task

        def progress(*a) -> None:
            if len(a) == 1:
                task.update(text=str(a[0]), pct=None)
            else:
                name, done, total = a[:3]
                pct = int(done * 100 / total) if total else 0
                task.update(text=f"Downloading {name}… {pct}%", pct=pct)

        def run() -> None:
            try:
                if action == "install":
                    ver = self.core.install_engine(progress, phase=progress)
                    self.core.start_engine()
                    task["text"] = f"Engine {ver} installed and running."
                elif action == "update":
                    task["text"] = f"Engine is at {self.core.update_engine(progress, phase=progress)}."
                else:
                    if action == "restart" and self.core.engine.running():
                        self.core.engine.stop()
                    self.core.start_engine()
                    task["text"] = "Engine running."
                self.core.preload_async()
            except Exception as e:
                task["error"] = _one_line(e)
            finally:
                task["finished"] = True

        threading.Thread(target=run, name=f"engine-{action}", daemon=True).start()
        return None

    # ---- Settings → Logs (roadmap v0.4 Stage 1) ----
    def logs_info(self) -> dict:
        s = self.core.get_settings()
        root = TELEMETRY.root or (Path(s.logs_folder) if s.logs_folder else logs_default_root())
        return {"root": str(root), "default_root": str(logs_default_root()), "current": TELEMETRY.session,
                "sessions": TELEMETRY.sessions(s), "formats": [[f, LOG_EXPORT_NAMES[f]] for f in LOG_EXPORT_FORMATS]}

    @staticmethod
    def _log_query(q: dict) -> tuple[tuple[str, ...], str, str]:
        g = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        streams = tuple(x for x in str(g("streams", "app,models")).split(",") if x in LOG_STREAMS) or LOG_STREAMS
        level = g("level", "everything")
        return streams, level if level in LOG_LEVELS[1:] else "everything", str(g("q"))[:200]

    def logs_read(self, q: dict) -> tuple[dict, int]:
        sid = (q.get("session") or [""])[0] or TELEMETRY.session or ""
        folder = TELEMETRY.session_dir(sid, self.core.get_settings())
        if folder is None:
            return {"error": "no such log session"}, 404
        streams, level, query = self._log_query(q)
        cursor = (q.get("cursor") or [""])[0]
        offsets = None
        if cursor:
            try:
                offsets = {k: int(v) for k, v in (x.split(":") for x in cursor.split(",")) if k in LOG_STREAMS}
            except ValueError:
                offsets = None
        rows, new = read_log_rows(folder, streams, level, query, offsets)
        dropped = max(0, len(rows) - LOG_VIEW_TAIL)
        rows = rows[-LOG_VIEW_TAIL:]
        for r in rows:  # the viewer shows a record up to 20,000 characters; exports have it whole
            if r.get("data") is not None:
                text = json.dumps(r["data"], ensure_ascii=False)
                if len(text) > 20_000:
                    r["data"] = {"note": "Shortened in the viewer: export the session for the full record.",
                                 "start": text[:20_000]}
        return {"session": sid, "rows": rows, "dropped": dropped, "current": sid == TELEMETRY.session,
                "cursor": ",".join(f"{k}:{v}" for k, v in new.items())}, 200

    def logs_export(self, body: dict) -> tuple[dict, int]:
        sid = str(body.get("session") or TELEMETRY.session or "")
        folder = TELEMETRY.session_dir(sid, self.core.get_settings())
        fmt = str(body.get("format") or "")
        if folder is None:
            return {"error": "no such log session"}, 404
        if fmt not in LOG_EXPORT_FORMATS:
            return {"error": f"format must be one of: {', '.join(LOG_EXPORT_FORMATS)}"}, 400
        q = {k: [str(body.get(k) or "")] for k in ("streams", "level", "q")}
        streams, level, query = self._log_query({k: v for k, v in q.items() if v[0]})
        rows, _ = read_log_rows(folder, streams, level, query)
        meta = {"session": sid, "streams": " + ".join(LOG_STREAM_NAMES[x] for x in streams),
                "level": LOG_LEVEL_NAMES[level], "query": query}
        try:
            data = export_log(rows, fmt, meta)
        except Exception as e:
            TELEMETRY.error("logs", f"Export to {LOG_EXPORT_NAMES[fmt]} failed: {_one_line(e)}", e)
            return {"error": f"Couldn't export: {_one_line(e)}"}, 500
        tag = "" if streams == LOG_STREAMS else "_" + "-".join(streams)
        tag += "" if level == "everything" else f"_{level}"
        name = f"smolagent-log_{sid}{tag}.{fmt}"
        out_dir = TELEMETRY.base_dir(self.core.get_settings()) / LOG_EXPORTS_DIR
        target: Path | None = None
        if self.save_file is not None and not body.get("no_dialog"):
            out_dir.mkdir(parents=True, exist_ok=True)
            picked = self.save_file(str(out_dir), name)
            if not picked:
                return {"cancelled": True}, 200
            target = Path(picked)
            if target.suffix.lower() != f".{fmt}":
                target = target.with_name(target.name + f".{fmt}")
        if target is None:
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / name
        try:
            target.write_bytes(data)
        except OSError as e:
            return {"error": f"Couldn't save {target}: {_one_line(e)}"}, 500
        self.exported.add(str(target))
        TELEMETRY.app("logs", f"Exported {len(rows):,} events to {LOG_EXPORT_NAMES[fmt]}", path=str(target))
        return {"path": str(target), "name": target.name, "rows": len(rows), "bytes": len(data)}, 200

    def chat_action(self, action: str, body: dict) -> tuple[dict, int]:
        """The Chat menu and the answer buttons: rename, pin, delete, branch, export, open in a window."""
        cid = str(body.get("chat") or "")
        if not CHAT_ID_RE.fullmatch(cid):
            return {"error": "no such chat"}, 404
        if action == "delete":
            try:
                gone = self.chats.delete(cid)
            except ValueError as e:
                return {"error": str(e)}, 409
            if gone:
                TELEMETRY.app("chat", "Chat deleted")
            return {"deleted": gone}, 200
        run = self.chats.runs.get(cid) or (self.chats.get(cid) if self.chats._file(cid).exists() else None)
        if run is None:
            return {"error": "no such chat"}, 404
        if action == "rename":
            self.chats.rename(run, str(body.get("title") or ""))
            return self.chats.meta(run), 200
        if action == "pin":
            self.chats.pin(run, bool(body.get("pinned", True)))
            return self.chats.meta(run), 200
        if action == "branch":
            upto = body.get("upto")
            if not isinstance(upto, int) or isinstance(upto, bool):
                return {"error": "upto must be a message number"}, 400
            try:
                new = self.chats.branch(run, upto)
            except ValueError as e:
                return {"error": str(e)}, 400
            TELEMETRY.app("chat", f"Branched a chat at message {upto}")
            return {"chat": new.id, **self.chats.meta(new)}, 200
        if action == "window":
            link = f"http://127.0.0.1:{self.port}/?t={self.token}&panel=window&chat={cid}"
            if self.open_window is None:
                return {"opened": False, "url": link}, 200
            self.open_window(link, f"SmolAgent · {_cut(run.title or chat_title(run.messages), 60)}")
            return {"opened": True}, 200
        if action == "export":
            fmt = str(body.get("format") or "")
            if fmt not in CHAT_EXPORT_FORMATS:
                return {"error": f"format must be one of: {', '.join(CHAT_EXPORT_FORMATS)}"}, 400
            title = run.title or chat_title(run.messages)
            try:
                data = export_chat(title, run.messages, fmt)
            except Exception as e:
                TELEMETRY.error("chat", f"Chat export to {CHAT_EXPORT_NAMES[fmt]} failed: {_one_line(e)}", e)
                return {"error": f"Couldn't export: {_one_line(e)}"}, 500
            name = (re.sub(r"[^\w\- ]+", "", title).strip()[:60] or "chat").replace(" ", "_") + f".{fmt}"
            return self._save_export(name, fmt, data, body, f"Exported a chat to {CHAT_EXPORT_NAMES[fmt]}")
        idx = body.get("index")
        msg = run.messages[idx] if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(run.messages) else None
        if msg is None or msg.get("who") != "bot":
            return {"error": "no such answer"}, 404
        question = next((str(m.get("text") or "") for m in reversed(run.messages[:idx]) if m.get("who") == "me"), "")
        if action == "cards":  # Make step cards (D2: on demand)
            md_text = (msg.get("data") or {}).get("markdown") or ""
            if not md_text.strip():
                return {"error": "this answer has no text to turn into step cards"}, 400
            if run.busy:
                return {"error": "the chat is answering; try again when it's done"}, 409
            try:
                with TELEMETRY.context(chat=cid, purpose="step cards", **({"private": True} if run.private else {})):
                    data = self.core.cards_for(run.session.model, question, md_text)
            except Exception as e:
                return {"error": f"Couldn't make step cards: {_one_line(e)}"}, 500
            if data is None:
                return {"error": "The model couldn't turn this answer into step cards."}, 422
            msg["data"] = data
            self.chats.save(run)
            TELEMETRY.app("chat", f"Step cards made on request: {len(data.get('steps') or [])} steps")
            return {"data": data}, 200
        if action == "jobsheet":
            fmt = str(body.get("format") or "")
            if fmt not in JOBSHEET_FORMATS:
                return {"error": f"format must be one of: {', '.join(JOBSHEET_FORMATS)}"}, 400
            data_ = msg.get("data") or {}
            if not data_.get("steps"):
                return {"error": "make step cards first"}, 400
            svgs = [x for x in body.get("svgs") or [] if isinstance(x, str) and len(x) < 2_000_000][:3]
            pngs = []
            for x in body.get("pngs") or []:
                if isinstance(x, str) and x.startswith("data:image/png;base64,") and len(x) < 12_000_000:
                    with contextlib.suppress(ValueError):
                        pngs.append(base64.b64decode(x.split(",", 1)[1], validate=True))
            try:
                blob = export_jobsheet(data_, fmt, question, svgs, pngs[:3])
            except Exception as e:
                TELEMETRY.error("chat", f"Job sheet export failed: {_one_line(e)}", e)
                return {"error": f"Couldn't export: {_one_line(e)}"}, 500
            name = (re.sub(r"[^\w\- ]+", "", data_.get("title") or "job").strip()[:60] or "job").replace(" ", "_")
            return self._save_export(f"{name}_job-sheet.{fmt}", fmt, blob, body, "Exported a job sheet")
        return {"error": "unknown action"}, 404

    def _save_export(self, name: str, fmt: str, data: bytes, body: dict, what: str) -> tuple[dict, int]:
        """Save an export: Save As in the app (starting in <chats>/exports), straight there in a browser."""
        out_dir = self.chats.dir / "exports"
        target: Path | None = None
        if self.save_file is not None and not body.get("no_dialog"):
            out_dir.mkdir(parents=True, exist_ok=True)
            picked = self.save_file(str(out_dir), name)
            if not picked:
                return {"cancelled": True}, 200
            target = Path(picked)
            if target.suffix.lower() != f".{fmt}":
                target = target.with_name(target.name + f".{fmt}")
        if target is None:
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / name
        try:
            target.write_bytes(data)
        except OSError as e:
            return {"error": f"Couldn't save {target}: {_one_line(e)}"}, 500
        self.exported.add(str(target))
        TELEMETRY.app("chat", what, path=str(target))
        return {"path": str(target), "name": target.name, "bytes": len(data)}, 200

    def logs_open(self, body: dict) -> tuple[dict, int]:
        what = body.get("what")
        s = self.core.get_settings()
        if what == "folder":
            path = TELEMETRY.base_dir(s)
            path.mkdir(parents=True, exist_ok=True)
        elif what == "session":
            path = TELEMETRY.session_dir(str(body.get("session") or ""), s)
            if path is None:
                return {"error": "no such log session"}, 404
        elif what in ("export", "export-folder"):
            p = str(body.get("path") or "")
            if p not in self.exported:
                return {"error": "only a file exported in this run can be opened"}, 404
            path = Path(p) if what == "export" else Path(p).parent
        else:
            return {"error": "what must be folder, session, export or export-folder"}, 400
        try:
            open_in_os(path)
        except Exception as e:
            return {"error": f"Couldn't open {path}: {_one_line(e)}", "path": str(path)}, 500
        return {"opened": True, "path": str(path)}, 200

    def logs_location(self, body: dict) -> tuple[dict, int]:
        folder = str(body.get("folder") or "").strip().strip('"')
        if body.get("default"):
            folder = str(logs_default_root())
        if not folder:
            return {"error": "Pick a folder for the logs."}, 400
        try:
            new = TELEMETRY.move(Path(folder))
        except ValueError as e:
            return {"error": str(e)}, 400
        value = "" if new == logs_default_root().resolve() else str(new)
        self.core.update_settings(lambda st: replace(st, logs_folder=value))
        return {**self.logs_info(), "state": state_dict(self.core, with_status=False)}, 200

    def start(self) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # quiet: the UI shows errors itself
                pass

            def log_request(self, code="-", size="-") -> None:
                """Every request into the App log: Detailed, polling at Everything. Never the query string
                (it can carry the token)."""
                path = urlparse(self.path).path
                lvl = "trace" if path.startswith(LOG_POLL_PATHS) or not path.startswith("/api/") else "detail"
                if TELEMETRY.on("app", lvl):
                    TELEMETRY.emit("app", lvl, "server", f"{self.command} {path} {code}",
                                   {"status": code if isinstance(code, int) else str(code)})

            def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj, code: int = 200) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

            def _authorised(self, query: dict) -> bool:
                got = self.headers.get(TOKEN_HEADER) or (query.get("t") or [""])[0]
                return secrets.compare_digest(got, server.token)

            def do_GET(self):  # noqa: N802
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path.startswith("/api/"):
                    if not self._authorised(q):
                        return self._json({"error": "forbidden"}, 403)
                    if url.path == "/api/state":
                        return self._json({**state_dict(server.core), "engine_task": server.engine_task,
                                           "pulls": server.pulls, "index_task": server.index_task,
                                           "setup_task": server.setup_task, "docling_task": server.docling_task})
                    if url.path == "/api/library":
                        return self._json({"folder": server.core.get_settings().pdf_folder,
                                           "manuals": server.core.library.manuals(),
                                           "stats": server.core.library_stats(),
                                           "store": server.core.library_info(),
                                           "pack": server.core.pack_status()})
                    if url.path == "/api/models":
                        return self._json(models_dict(server.core))
                    if url.path == "/api/local-models":
                        return self._json(local_models_dict(server.core))
                    if url.path == "/api/gpu":
                        st = server.core.get_settings()
                        if st.cpu_only:
                            return self._json({"gpus": []})
                        known = {g.uuid for g in server.core.gpus()}
                        ticked = set(st.gpus) if st.gpus is not None else known
                        return self._json({"gpus": [g for g in gpu_live() if g["uuid"] in ticked or not known]})
                    if url.path.startswith("/api/upload/"):
                        parts = url.path.split("/")[3:]
                        path = upload_path(*parts) if len(parts) == 2 else None
                        if path is None:
                            return self._json({"error": "no such attachment"}, 404)
                        ctype = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
                                 ".pdf": "application/pdf", ".csv": "text/csv; charset=utf-8"}[path.suffix]
                        return self._send(200, path.read_bytes(), ctype)
                    if url.path.startswith("/api/page/"):
                        return self._page(url.path[len("/api/page/"):], q)
                    if url.path == "/api/phone/poll":
                        try:
                            since = int((q.get("since") or ["0"])[0])
                        except ValueError:
                            since = 0
                        return self._json(server.phone.poll(since))
                    if url.path == "/api/figure-for":
                        f = (q.get("file") or [""])[0]
                        part = (q.get("part") or [""])[0][:120]
                        near = (q.get("near") or [""])[0]
                        try:
                            lib = server.core.library
                            step = (q.get("step") or [""])[0][:400]
                            own = (q.get("own") or ["1"])[0] != "0"  # own=0: `near` is only the answer's first source
                            got = (pick_figure(lib, f, int(near) if near.isdigit() and own else None, part, step)
                                   if hasattr(lib, "catalogue_outdated") else
                                   find_figure(lib, f, part, int(near) if near.isdigit() else None))
                        except Exception as e:
                            return self._json({"error": _one_line(e)}, 500)
                        return self._json({"found": got})
                    if url.path == "/api/locate":
                        g = lambda k: (q.get(k) or [""])[0]  # noqa: E731
                        page, item, fig = g("page"), g("item"), g("figure")
                        if g("file") not in server.core.library.page_counts() or not page.isdigit():
                            return self._json({"error": "no such page"}, 404)
                        try:
                            got = locate_part(server.core.library, g("file"), int(page), g("part")[:120],
                                              g("text")[:600], int(item) if item.isdigit() else None,
                                              int(fig) if fig.isdigit() else None,
                                              vision=server.core.vision_locator())
                        except Exception as e:
                            return self._json({"error": _one_line(e)}, 500)
                        return self._json({"found": got})
                    if url.path == "/api/perf/live":
                        try:
                            since = float((q.get("since") or ["0"])[0])
                        except ValueError:
                            since = 0.0
                        active = server.perf.busy or any(r.busy for r in list(server.chats.runs.values()))
                        return self._json({"meter": server.perf.meter.read(since), **server.perf.status(),
                                           "active": active})  # the monitor's state icon: green while anything runs
                    if url.path == "/api/perf/status":
                        return self._json(server.perf.status())
                    if url.path == "/api/perf/runs":
                        return self._json({"runs": list_perf_runs()})
                    if url.path.startswith("/api/perf/report/"):
                        rid = url.path[len("/api/perf/report/"):]
                        f = perf_report_file(rid)
                        if f is None:
                            return self._json({"error": "no such report"}, 404)
                        return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
                    if url.path == "/api/logs/sessions":
                        return self._json(server.logs_info())
                    if url.path == "/api/logs/read":
                        body, code = server.logs_read(q)
                        return self._json(body, code)
                    if url.path == "/api/events":
                        return self._events(q)
                    if url.path == "/api/chat":
                        cid = (q.get("id") or [""])[0] or server.chats.latest()
                        if not cid:
                            return self._json({"id": None, "messages": [], "busy": False})
                        run = server.chats.get(cid)
                        return self._json({**server.chats.meta(run), "messages": run.messages})
                    if url.path == "/api/chats":  # the Chat menu: recent chats and search
                        return self._json({"chats": server.chats.list((q.get("q") or [""])[0][:200]),
                                           "folder": str(server.chats.dir)})
                    return self._json({"error": "not found"}, 404)
                name = "index.html" if url.path in ("/", "/index.html") else url.path.lstrip("/")
                if name.startswith("ui/"):
                    name = name[3:]
                if name not in UI_FILES and not UI_FONT.match(name):
                    return self._send(404, b"not found", "text/plain")
                path = server.ui_dir / name
                if not path.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = "font/woff2" if name.endswith(".woff2") else (mimetypes.guess_type(name)[0] or "application/octet-stream")
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                self._send(200, path.read_bytes(), ctype)

            def _page(self, rest: str, q: dict) -> None:
                from urllib.parse import quote, unquote

                parts = rest.split("/")
                want_meta = parts[-1] == "meta"
                if want_meta:
                    parts = parts[:-1]
                trace = None
                if len(parts) == 4 and parts[2] == "trace" and parts[3].removesuffix(".svg").isdigit():
                    trace, parts = int(parts[3].removesuffix(".svg")), parts[:2]
                want_svg = trace is not None or (len(parts) == 2 and parts[1].endswith(".svg"))
                if want_svg:
                    parts = [parts[0], parts[1].removesuffix(".svg")]
                if len(parts) != 2:
                    return self._json({"error": "use /api/page/<file>/<page>[/meta]"}, 404)
                file, num = unquote(parts[0]), parts[1].removesuffix(".jpg")
                counts = server.core.library.page_counts()
                if file not in counts or not num.isdigit() or not 1 <= int(num) <= counts[file]:
                    return self._json({"error": "no such page"}, 404)
                page = int(num)
                lib = server.core.library
                if want_svg:  # catalogue v2: the vector page, or a figure's trace
                    path = lib.vector_path(file, page, trace) if hasattr(lib, "vector_path") else None
                    if path is None:
                        return self._json({"error": "no vector version of this page"}, 404)
                    return self._send(200, path.read_bytes(), "image/svg+xml", {"ETag": '"' + path.stem + '"'})
                try:
                    if want_meta:
                        meta = dict(page_meta(lib, file, page))
                        if hasattr(lib, "vector_path") and lib.vector_path(file, page) is not None:
                            meta["svg"] = f"/api/page/{quote(file)}/{page}.svg"
                        meta["traces"] = lib.vector_figures(file, page) if hasattr(lib, "vector_figures") else []
                        return self._json(meta)
                    dpi = int((q.get("dpi") or ["200"])[0]) if (q.get("dpi") or ["200"])[0].isdigit() else 200
                    path = render_page_jpeg(server.core.library, file, page, dpi)
                except Exception as e:
                    return self._json({"error": f"couldn't render the page: {_one_line(e)}"}, 500)
                etag = '"' + path.stem + '"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return None
                return self._send(200, path.read_bytes(), "image/jpeg", {"ETag": etag})

            def _events(self, q: dict) -> None:
                """Server-Sent Events for the current turn of a chat, from event `since` on; ends after done."""
                run = server.chats.runs.get((q.get("chat") or [""])[0])
                if run is None:
                    return self._json({"error": "no such chat"}, 404)
                since = int((q.get("since") or ["0"])[0]) if (q.get("since") or ["0"])[0].isdigit() else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        with run.cond:
                            if since >= len(run.events):
                                run.cond.wait(timeout=15)
                            batch = run.events[since:]
                        if not batch:
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                            continue
                        for ev in batch:
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                            since = ev["i"] + 1
                        self.wfile.flush()
                        if batch[-1]["kind"] == "done":
                            return None
                except (BrokenPipeError, ConnectionResetError):
                    return None

            def do_POST(self):  # noqa: N802
                url = urlparse(self.path)
                if not url.path.startswith("/api/") or not self._authorised(parse_qs(url.query)):
                    return self._json({"error": "forbidden"}, 403)
                if url.path == "/api/upload":  # raw body (ruling R16): ?chat=<id>&name=<file name>
                    q = parse_qs(url.query)
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > UPLOAD_MAX:
                        return self._json({"error": "Attachments must be under 25 MB."}, 413)
                    data = self.rfile.read(n) if n else b""
                    chat = (q.get("chat") or [""])[0]
                    name = Path((q.get("name") or ["attachment"])[0]).name[:120] or "attachment"
                    try:
                        uid = save_upload(chat, data, self.headers.get("Content-Type") or "", name)
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
                    return self._json({"id": uid, "name": name, "kind": upload_kind(uid)})
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                except (ValueError, json.JSONDecodeError):
                    return self._json({"error": "bad json"}, 400)
                if url.path in ("/api/perf/plan", "/api/perf/run"):
                    if not isinstance(body, dict):
                        return self._json({"error": "bad request"}, 400)
                    if url.path.endswith("/plan"):
                        return self._json(server.perf.plan(body))
                    err = server.perf.start(body)
                    return self._json({"error": err}, 400) if err else self._json({"ok": True})
                if url.path in ("/api/perf/bakeoff", "/api/perf/bakeoff/plan"):
                    if not isinstance(body, dict):
                        return self._json({"error": "bad request"}, 400)
                    if url.path.endswith("/plan"):
                        return self._json(server.perf.bakeoff_plan(body))
                    err = server.perf.start_bakeoff(body)
                    return self._json({"error": err}, 400) if err else self._json({"ok": True})
                if url.path == "/api/perf/stop":
                    server.perf.stop()
                    return self._json({"ok": True})
                if url.path == "/api/perf/open":
                    rid = str(body.get("id") or "") if isinstance(body, dict) else ""
                    if perf_report_file(rid) is None:
                        return self._json({"error": "no such report"}, 404)
                    link = f"http://127.0.0.1:{server.port}/api/perf/report/{rid}?t={server.token}"
                    if server.open_window is None:
                        return self._json({"opened": False, "url": link})
                    title = "Bake-off" if perf_report_file(rid).name == "bakeoff.html" else "Performance report"
                    server.open_window(link, f"{title} {rid}")
                    return self._json({"opened": True})
                if url.path == "/api/ask":
                    question = str(body.get("question") or "").strip() if isinstance(body, dict) else ""
                    mode = body.get("mode") if isinstance(body, dict) else None
                    if not question and not (isinstance(body, dict) and (body.get("attachments") or body.get("refs")
                                                                        or body.get("keep_going"))):
                        return self._json({"error": "empty question"}, 400)
                    if mode not in ("auto", "quick", "thorough"):
                        mode = "auto"
                    run = server.chats.get(body.get("chat"))
                    with run.cond:
                        if run.busy:
                            return self._json({"error": "still answering the last question"}, 409)
                    atts = []
                    for a in (body.get("attachments") or [])[:6] if isinstance(body.get("attachments"), list) else []:
                        uid = a.get("id") if isinstance(a, dict) else None
                        path = upload_path(run.id, str(uid or ""))
                        if path is None:
                            return self._json({"error": "attachment not found: upload it to this chat first"}, 400)
                        atts.append({"id": uid, "path": str(path), "name": str(a.get("name") or uid)[:120],
                                     "kind": upload_kind(path.name)})
                    refs = [r for r in (body.get("refs") or []) if isinstance(r, dict)][:6] \
                        if isinstance(body.get("refs"), list) else []
                    server.chats.ask(run, question[:4000], mode, atts, refs, keep_going=bool(body.get("keep_going")))
                    return self._json({"chat": run.id})
                if url.path == "/api/phone/start":  # Stage 5: QR link for phone photos
                    chat = str(body.get("chat") or "") if isinstance(body, dict) else ""
                    try:
                        return self._json(server.phone.start(chat))
                    except (ValueError, RuntimeError, OSError) as e:
                        return self._json({"error": str(e)}, 400)
                if url.path == "/api/phone/stop":
                    server.phone.stop()
                    return self._json({"ok": True})
                if url.path == "/api/stop":  # Stage 3: Stop (button or Esc) ends the current answer
                    run = server.chats.runs.get(str(body.get("chat") or "")) if isinstance(body, dict) else None
                    if run is None or not run.busy:
                        return self._json({"stopped": False})
                    run.session.stop.set()
                    TELEMETRY.app("chat", "Stop pressed")
                    return self._json({"stopped": True})
                if url.path == "/api/window":
                    file, page = (body.get("file"), body.get("page")) if isinstance(body, dict) else (None, None)
                    counts = server.core.library.page_counts()
                    if file not in counts or not isinstance(page, int) or not 1 <= page <= counts[file]:
                        return self._json({"error": "no such page"}, 404)
                    from urllib.parse import quote

                    link = (f"http://127.0.0.1:{server.port}/api/page/{quote(file)}/{page}?dpi=200&t={server.token}")
                    if server.open_window is None:
                        return self._json({"opened": False, "url": link})
                    server.open_window(link, f"{Path(file).stem} p.{page}")
                    return self._json({"opened": True})
                if url.path == "/api/chat/new":
                    private = isinstance(body, dict) and bool(body.get("private"))
                    run = server.chats.get(None, private=private)
                    return self._json({"chat": run.id, "private": run.private})
                if url.path.startswith("/api/chat/") and url.path[len("/api/chat/"):] in CHAT_ACTIONS:
                    if not isinstance(body, dict):
                        return self._json({"error": "expected an object"}, 400)
                    res, code = server.chat_action(url.path[len("/api/chat/"):], body)
                    return self._json(res, code)
                if url.path == "/api/notify":  # Settings → Chat → notify: a long answer finished, app not in front
                    if server.notify is not None:
                        try:
                            server.notify()
                        except Exception as e:  # noqa: BLE001 - a notification must never break anything
                            TELEMETRY.warning("chat", f"Couldn't flash the taskbar: {_one_line(e)}")
                    return self._json({"ok": True})
                if url.path == "/api/chats/location":
                    try:
                        return self._json(server.chats.move(str((body or {}).get("folder") or "")))
                    except (ValueError, OSError) as e:
                        return self._json({"error": _one_line(e)}, 400)
                if not isinstance(body, dict):
                    return self._json({"error": "expected an object"}, 400)
                if url.path.startswith("/api/logs/"):
                    act = url.path[len("/api/logs/"):]
                    if act == "export":
                        return self._json(*server.logs_export(body))
                    if act == "open":
                        return self._json(*server.logs_open(body))
                    if act == "clear":
                        return self._json(TELEMETRY.clear_old())
                    if act == "location":
                        return self._json(*server.logs_location(body))
                    if act == "ui":
                        evs = body.get("events") if isinstance(body.get("events"), list) else []
                        for ev in evs[:50]:
                            if isinstance(ev, dict) and ev.get("action"):
                                TELEMETRY.app("ui", str(ev["action"])[:200], where=str(ev.get("where") or "")[:80])
                        return self._json({"ok": True})
                    return self._json({"error": "not found"}, 404)
                if url.path in ("/api/library/index", "/api/library/reindex"):  # reindex: every manual again
                    err = server.start_index(str(body.get("folder") or server.core.get_settings().pdf_folder or ""),
                                             force=url.path.endswith("reindex"))
                    return self._json({"error": err} if err else {"started": True}, 409 if err else 200)
                if url.path == "/api/pack/check":  # save the source (if sent), then check it in the background
                    patch = {k: body[k] for k in ("pack_source_kind", "pack_source") if k in body}
                    if patch:
                        try:
                            server.core.update_settings(lambda st: apply_settings_patch(st, patch))
                        except ValueError as e:
                            return self._json({"error": str(e)}, 400)
                    st = server.core.get_settings()
                    if not (st.pack_source_kind and st.pack_source.strip()):
                        return self._json({"error": "Choose where the diagnostic pack comes from first."}, 400)
                    server.core._pack_state = {"state": "checking"}
                    server.core.start_pack_check()
                    return self._json(server.core.pack_status())
                if url.path == "/api/pack/token":
                    tok = body.get("token")
                    if not isinstance(tok, str):
                        return self._json({"error": "token must be text"}, 400)
                    set_pack_token(tok.strip())
                    return self._json({"saved": bool(tok.strip())})
                if url.path in ("/api/library/backup", "/api/library/move"):
                    try:
                        fn = server.core.backup_library if url.path.endswith("backup") else server.core.move_library
                        return self._json(fn(str(body.get("folder") or "")))
                    except (ValueError, StoreLocationError) as e:
                        return self._json({"error": str(e)}, 400)
                    except OSError as e:
                        return self._json({"error": f"Couldn't write there: {_one_line(e)}"}, 500)
                if url.path == "/api/pick-folder":
                    if server.pick_folder is None:
                        return self._json({"error": "no folder picker here: type the folder path"}, 501)
                    return self._json({"folder": server.pick_folder()})
                if url.path == "/api/docling/download":  # Settings → Library: Download/repair Docling model
                    err = server.start_docling_download()
                    return self._json({"error": err} if err else {"started": True}, 409 if err else 200)
                if url.path == "/api/setup/download":
                    err = server.start_setup_download()
                    return self._json({"error": err} if err else {"started": True}, 409 if err else 200)
                if url.path == "/api/preset":
                    try:
                        new = apply_html_preset(server.core.get_settings(), str(body.get("id") or ""))
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
                    server.core.set_settings(new)
                    server.core.preload_async()
                    return self._json(state_dict(server.core, with_status=False))
                if url.path == "/api/models/pull":
                    err = server.start_pull(str(body.get("name") or ""))
                    return self._json({"error": err} if err else {"started": True}, 409 if err else 200)
                if url.path == "/api/models/delete":
                    name = str(body.get("name") or "")
                    try:
                        server.core.models().delete(name)
                    except Exception as e:
                        return self._json({"error": f"Couldn't delete {name}: {_one_line(e)}"}, 500)
                    server.pulls.pop(name, None)
                    return self._json(models_dict(server.core))
                if url.path == "/api/models/use":
                    name, which = str(body.get("name") or ""), body.get("role")
                    if which not in ROLES or not name:
                        return self._json({"error": "role must be thorough or quick"}, 400)
                    use_model(server.core, name, which)
                    server.core.update_settings(lambda st: replace(st, preset=""))
                    return self._json(state_dict(server.core, with_status=False))
                if url.path.startswith("/api/engine/"):
                    action = url.path.rsplit("/", 1)[1]
                    if action not in ("install", "update", "start", "restart"):
                        return self._json({"error": "not found"}, 404)
                    err = server.start_engine_task(action)
                    return self._json({"error": err} if err else {"started": True}, 409 if err else 200)
                if url.path == "/api/keys":
                    prov, key = body.get("provider"), str(body.get("key") or "").strip()
                    if prov == "brave":
                        set_web_key(key)
                        return self._json({"saved": True})
                    if prov not in CLOUD_IDS:
                        return self._json({"error": "unknown provider"}, 400)
                    key = key or (cloud_key(prov) or "")
                    if not key:
                        return self._json({"error": "Paste a key first."}, 400)
                    try:
                        models = list_cloud_models(prov, key)
                    except Exception as e:
                        if is_auth_error(e) or "401" in str(e) or "403" in str(e):
                            return self._json({"error": cloud_key_rejected_text(prov)}, 400)
                        return self._json({"error": f"Couldn't reach {CLOUD_PROVIDERS[prov].label}: {_one_line(e)}"}, 502)
                    try:
                        set_cloud_key(prov, key)
                    except Exception as e:
                        return self._json({"error": f"Couldn't save the key: {_one_line(e)}"}, 500)
                    return self._json({"saved": True, "models": models})
                if url.path == "/api/ollama-test":
                    import ipaddress
                    import socket
                    from urllib.parse import urlparse as _up
                    base = str(body.get("url") or "").rstrip("/")
                    if not re.match(r"^https?://[^\s/@]+(:\d+)?$", base):
                        return self._json({"error": "Use an address like http://localhost:11434"}, 400)
                    parsed = _up(base)
                    host = (parsed.hostname or "").strip().lower()
                    if not host or parsed.username or parsed.password:
                        return self._json({"error": "Use an address like http://localhost:11434"}, 400)
                    def _blocked_ollama_ip(addr: str) -> bool:
                        ip = ipaddress.ip_address(addr)
                        return ip.is_link_local or ip.is_unspecified or ip.is_multicast
                    try:
                        if _blocked_ollama_ip(host):
                            return self._json({"error": "Blocked link-local or unspecified address"}, 400)
                    except ValueError:
                        try:
                            for info in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM):
                                if _blocked_ollama_ip(info[4][0]):
                                    return self._json({"error": "Blocked link-local or unspecified address"}, 400)
                        except OSError:
                            pass
                    try:
                        r = requests.get(base + "/api/tags", timeout=5, allow_redirects=False)
                        if 300 <= r.status_code < 400:
                            return self._json({"error": f"Redirects are not allowed for {base}"}, 502)
                        r.raise_for_status()
                        n = len(r.json().get("models", []))
                    except Exception as e:
                        return self._json({"error": f"No Ollama at {base}: {_one_line(e)}"}, 502)
                    return self._json({"ok": True, "models": n})
                if url.path == "/api/settings":
                    if not isinstance(body, dict):
                        return self._json({"error": "expected an object"}, 400)
                    try:
                        new = apply_settings_patch(server.core.get_settings(), body)
                    except (ValueError, TypeError) as e:
                        return self._json({"error": str(e)}, 400)
                    server.core.set_settings(new)
                    return self._json(state_dict(server.core, with_status=False))
                return self._json({"error": "not found"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="smolagent-http", daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    def stop(self) -> None:
        self.phone.stop()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def ui_dir() -> Path:
    """ui/ next to app.py, or inside the PyInstaller bundle."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "ui"


# ===== ENTRY =====
import argparse  # noqa: E402
import webbrowser  # noqa: E402

# Tiny, tool-capable Ollama library model (about 0.5 GB) so the CI engine selftest downloads little.
ENGINE_SELFTEST_MODEL = "qwen3:0.6b"
ENGINE_SELFTEST_QUESTION = "How do I remove the brake caliper?"
_std_log = None  # keeps the redirected log file open for the life of the process


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="SmolAgent", description="Agentic search over your car-repair PDFs.")
    p.add_argument("--selftest", action="store_true", help="index the sample PDF and check two searches")
    p.add_argument("--gui-selftest", action="store_true",
                   help="Windows only: import the GUI stack (webview, clr, winforms) without opening a window")
    p.add_argument("--engine-selftest", action="store_true",
                   help="install the engine, pull a tiny model, ask a question (needs network)")
    p.add_argument("--model", default=ENGINE_SELFTEST_MODEL, help="model for --engine-selftest")
    p.add_argument("--no-window", action="store_true", help="open in the default browser instead of a window")
    p.add_argument("--stress", action="store_true",
                   help="run the performance stress test (roadmap v0.4 Stage 0) and write a report")
    p.add_argument("--tests", default="cold_load,speed,ramp,context,internals",
                   help="--stress tests, comma list of: " + ",".join(PERF_TESTS))
    p.add_argument("--models", default="",
                   help="--stress models, comma list; cloud as provider/model, e.g. openai/gpt-5-mini "
                        "(default: the role models)")
    p.add_argument("--workloads", default="", help="--stress workloads, comma list (default: all)")
    p.add_argument("--minutes", type=float, default=None, help="--stress soak length in minutes")
    p.add_argument("--cloud", default="", help="--stress cloud providers allowed to run, comma list")
    p.add_argument("--install", action="store_true",
                   help="--stress: install the built-in engine and download missing local models first (CI)")
    p.add_argument("--bakeoff", action="store_true",
                   help="run the agent-loop bake-off (roadmap v0.4 Stage 2, T2.2) and write a scorecard")
    p.add_argument("--loops", default=",".join(AGENT_LOOPS),
                   help="--bakeoff loops, comma list of: " + ",".join(AGENT_LOOPS))
    p.add_argument("--vision-model", default="", help="--bakeoff: a local vision model for the tool-image check")
    p.add_argument("--step-questions", type=int, default=BAKEOFF_STEP_DEFAULT,
                   help=f"--bakeoff: step-card questions per loop (0-{len(BAKEOFF_STEP_QS)})")
    p.add_argument("--store-bench", type=int, default=0, metavar="N",
                   help="build a synthetic knowledge store of N chunks in a temp folder, time searches, write a "
                        "JSON report (roadmap v0.4 Stage 7, scale check)")
    p.add_argument("--prewarm", action="store_true",
                   help="load every heavy module and the embedding model once, then exit (run by the installer)")
    return p.parse_args(argv)


STORE_BENCH_WORDS = ("caliper", "rotor", "bolt", "torque", "sensor", "relay", "fuse", "coolant", "pump", "valve", "hose",
                     "bracket", "gasket", "seal", "pipe", "clamp", "nut", "washer", "cover", "housing", "remove",
                     "install", "tighten", "replace", "check", "connector", "harness", "module", "intake", "turbo",
                     "charge", "air", "pressure", "oil", "filter", "timing", "chain", "tensioner", "engine", "brake")


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3  # peak, KB on Linux
        except Exception:
            return 0.0


def store_bench(n: int, queries: int = 20, seed: int = 7) -> dict:
    """The knowledge store at scale (spec 6.7): a synthetic store of `n` chunks (random unit vectors, manual-like
    words, part codes) in a temp folder, then the first search after opening, p50/p95 over `queries` searches,
    the numpy fallback's time, memory growth and file size. Query embedding is not timed (a fixed vector)."""
    rng = np.random.default_rng(seed)

    class _Emb:
        def embed_docs(self, texts):
            return _unit(rng.standard_normal((len(texts), EMBED_DIM)).astype(np.float32))

        def embed_query(self, text):
            return _unit(np.random.default_rng(abs(hash(text)) % 2 ** 32).standard_normal(EMBED_DIM).astype(np.float32))

    out: dict = {"chunks": n, "dim": EMBED_DIM, "when": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with tempfile.TemporaryDirectory() as tmp:
        lib = Library(Path(tmp) / "home", _Emb())
        out["vector_index"] = lib.vec
        conn = lib._writer()
        words = np.array(STORE_BENCH_WORDS)
        t0 = time.perf_counter()
        conn.execute("BEGIN")
        conn.execute("INSERT INTO sources(id, kind, key, title, pages) VALUES(1, 'manual', 'bench.pdf', 'bench', ?)",
                     (max(1, n // 6),))
        batch = 5000
        for start in range(0, n, batch):
            m = min(batch, n - start)
            vecs = _unit(rng.standard_normal((m, EMBED_DIM)).astype(np.float32))
            picks = rng.integers(0, len(words), (m, 90))
            rows = []
            for i in range(m):
                cid = start + i + 1
                text = " ".join(words[picks[i]]) + f" -G{cid % 997}- item {cid}"
                rows.append((cid, cid // 6 + 1, text, vecs[i].tobytes()))
            conn.executemany("INSERT INTO chunks(id, source_id, kind, page, text, emb) VALUES(?, 1, 'text', ?, ?, ?)",
                             rows)
            if lib.vec:
                conn.executemany("INSERT INTO chunks_vec(rowid, embedding) VALUES(?, ?)", [(r[0], r[3]) for r in rows])
            conn.executemany("INSERT INTO codes(code, kind, target, target_id, source_id) VALUES(?, 'part_code', "
                             "'chunk', ?, 1)", [(f"G{r[0] % 997}", r[0]) for r in rows if r[0] % 50 == 0])
            if start and start % 200_000 == 0:
                conn.execute("COMMIT")
                conn.execute("BEGIN")
        conn.execute("COMMIT")
        out["build_s"] = round(time.perf_counter() - t0, 1)
        lib.close()
        out["db_mb"] = round(sum(p.stat().st_size for p in (Path(tmp) / "home" / "library").glob(STORE_FILE + "*"))
                             / 1e6, 1)
        rss0 = _rss_mb()
        t0 = time.perf_counter()
        lib = Library(Path(tmp) / "home", _Emb())
        out["open_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        qs = [" ".join(rng.choice(words, 4)) for _ in range(queries)]
        t0 = time.perf_counter()
        lib.search(qs[0])
        out["first_search_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        times = []
        for q in qs[1:]:
            t0 = time.perf_counter()
            lib.search(q)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        out["p50_ms"] = round(times[len(times) // 2], 1) if times else None
        out["p95_ms"] = round(times[min(len(times) - 1, int(len(times) * 0.95))], 1) if times else None
        t0 = time.perf_counter()
        lib.search("G341 caliper")
        out["code_search_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["rss_mb"] = round(_rss_mb(), 1)
        out["rss_growth_mb"] = round(out["rss_mb"] - rss0, 1)
        if lib.vec:  # what a build without the extension would pay
            lib.vec = False
            t0 = time.perf_counter()
            lib.search(qs[0])
            out["numpy_fallback_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        lib.close()
    report = data_dir() / "perf" / f"store-bench-{n}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, indent=2), "utf-8")
    out["report"] = str(report)
    return out


def _startup_log(msg: str) -> None:
    """One timed startup phase: the App log (Normal) and the console. Seconds since app.py started importing."""
    secs = time.perf_counter() - _T0
    TELEMETRY.app("startup", msg, seconds=round(secs, 2))
    print(f"{datetime.now().isoformat(timespec='seconds')} startup +{secs:.1f}s: {msg}", flush=True)


PREWARM_MODULES = ("fastembed", "onnxruntime", "rapidocr_onnxruntime", "pymupdf", "PIL.Image",
                   "sqlite_vec", "keyring", "webview")


def _prewarm() -> int:
    """Run once by the installer: import every heavy module, load the bundled embedding model and (on
    Windows) the GUI stack, then exit. Windows scans each DLL and .pyd the first time it is loaded; doing
    that during setup means the first real launch doesn't wait for it. Never fails the install: errors are
    printed and the exit code is still 0. Touches no user data."""
    import importlib

    t = time.perf_counter()
    mods = list(PREWARM_MODULES)
    if sys.platform == "win32":
        mods += ["clr", "webview.platforms.winforms", "webview.platforms.edgechromium"]
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as e:
            print(f"prewarm: {m}: {_one_line(e)}")
    try:
        Embedder().embed_query("warm up")
    except Exception as e:
        print(f"prewarm: embedder: {_one_line(e)}")
    print(f"prewarm done in {time.perf_counter() - t:.1f}s")
    return 0


def _ensure_std_streams() -> None:
    """A windowed exe has no stdout/stderr: send both to data_dir()/logs/app.log (the raw console; the App and
    Models logs are the real record). Over 5 MB it starts again, keeping the previous one as app.log.old."""
    global _std_log
    if sys.stdout is not None and sys.stderr is not None:
        return
    logs = data_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        if (logs / "app.log").stat().st_size > 5 * 1024 * 1024:
            os.replace(logs / "app.log", logs / "app.log.old")
    _std_log = open(logs / "app.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _std_log
    if sys.stderr is None:
        sys.stderr = _std_log


@contextlib.contextmanager
def _temp_home() -> Iterator[Path]:
    """A throwaway SMOLAGENT_HOME; the environment is restored afterwards. Callers close what they
    opened in it first; cleanup errors are still ignored because engine runner files can stay
    locked briefly after the engine's Job Object closes (Windows)."""
    old = os.environ.get("SMOLAGENT_HOME")
    with tempfile.TemporaryDirectory(prefix="smolagent-selftest-", ignore_cleanup_errors=True) as tmp:
        os.environ["SMOLAGENT_HOME"] = tmp
        try:
            yield Path(tmp)
        finally:
            if old is None:
                os.environ.pop("SMOLAGENT_HOME", None)
            else:
                os.environ["SMOLAGENT_HOME"] = old


def _log_result(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {line}\n")


SELFTEST_FAKE_ANSWER = "Unbolt the two caliper guide bolts (sample.pdf, p.1)."


def _agent_roundtrip(library: "Library", harness: str = "own") -> None:
    """Selftest step: one full agent turn the way Core.ask runs it (build_model → the loop picked by `harness`)
    against a fake Ollama on 127.0.0.1 (no network). The fake streams a search call, then an answer. It catches a
    frozen build that lacks any lazily loaded piece of the chat path (for Strands: its Ollama client, hooks and
    OpenTelemetry entry points)."""
    import http.server

    chats: list[str] = []  # the tool each /api/chat reply asked for, in order

    class FakeOllama(http.server.BaseHTTPRequestHandler):
        def _send(self, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            path = self.path.split("?")[0]
            if path == "/api/chat":  # Ollama's own stream shape: first a search call, then the answer
                if not chats:
                    msg = {"role": "assistant", "content": "", "tool_calls": [
                        {"function": {"name": "search_manuals", "arguments": {"query": "remove brake caliper"}}}]}
                    chats.append("search_manuals")
                else:
                    msg = {"role": "assistant", "content": SELFTEST_FAKE_ANSWER}
                    chats.append("answer")
                self._send({"model": "selftest", "created_at": "2026-01-01T00:00:00Z", "message": msg,
                            "done": True, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1,
                            "total_duration": 1_000_000, "eval_duration": 500_000})
            elif path == "/api/show":
                self._send({"capabilities": ["completion", "tools"], "model_info": {}})
            else:
                self._send({})

        def do_GET(self) -> None:
            self._send({})

        def log_message(self, *args) -> None:  # keep the selftest output quiet
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, name="fake-ollama", daemon=True).start()
    saved = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
    try:
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"  # never route the loopback via a proxy
        url = f"http://127.0.0.1:{server.server_address[1]}"
        model = build_model(Settings(provider="ollama", ollama_url=url, thorough_model="selftest"), "thorough")
        # no completion check: the fake answer cites an unread page
        loop = AGENT_LOOPS[harness][1](store_tools(library))
        searched, answer, observed = False, None, ""
        for ev in loop.run(model, [{"role": "user", "content": ENGINE_SELFTEST_QUESTION}]):
            if ev.kind == "tool_start" and ev.text == "search_manuals":
                searched = True
            elif ev.kind == "tool_end" and ev.text == "search_manuals":
                observed = ev.data.get("preview") or ""
            elif ev.kind == "error":
                raise AssertionError(f"agent round-trip ({harness}): {ev.text}")
            elif ev.kind == "answer":
                answer = ev.text
        assert searched and "(sample.pdf, p.1)" in observed, \
            f"agent round-trip: search_manuals didn't run or found nothing (chat replies: {chats})"
        assert answer == SELFTEST_FAKE_ANSWER, f"agent round-trip: expected the fake answer, got {answer!r}"
    finally:
        server.shutdown()
        server.server_close()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


SELFTEST_UNREACHABLE = "http://127.0.0.1:9"  # the discard port: nothing listens there


def _cloud_imports_check() -> None:
    """Selftest step: one request per cloud provider through build_model's cloud path, aimed at a closed loopback
    port (no network, no real key). Each must fail with a connection error, not a missing piece of the build."""
    saved = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
    try:
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"  # never route the loopback via a proxy
        for provider in CLOUD_IDS:
            model = _cloud_model(provider, "selftest", "sk-selftest", base=SELFTEST_UNREACHABLE)
            model.backend._sleep = lambda s: None  # no backoff waits in a selftest
            try:
                model.complete("ping")
            except BackendError:
                pass
            except ImportError as e:
                raise AssertionError(f"cloud-imports: the {provider} path can't import: {_one_line(e)}") from e
            else:
                raise AssertionError(f"cloud-imports: {provider} answered from {SELFTEST_UNREACHABLE}")
            try:  # Strands' own provider for it: its client library is bundled and imports
                strands_model(model)
            except ImportError as e:
                raise AssertionError(f"cloud-imports: Strands' {provider} provider can't import: {_one_line(e)}") from e
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _selftest_body() -> None:
    log = data_dir() / "logs" / "selftest.log"  # the real data dir, resolved before the temp home
    with _temp_home() as tmp:
        folder = tmp / "pdfs"
        folder.mkdir()
        make_sample_pdf(folder / "sample.pdf")
        lib = Library(tmp / "home", Embedder())
        try:
            lib.index_folder(folder)
            got = lib.search("relay 167")
            assert got and got[0].page == 2, f"'relay 167' should hit page 2, got {got[:1]}"
            got = lib.search("remove brake caliper")
            assert got and got[0].page == 1, f"'remove brake caliper' should hit page 1, got {got[:1]}"
            _agent_roundtrip(lib)
            _log_result(log, "selftest step agent-roundtrip OK")
            _agent_roundtrip(lib, "strands")  # the bundled challenger loop (Stage 2 bake-off)
            _log_result(log, "selftest step strands-roundtrip OK")
            jpg = render_page_jpeg(lib, "sample.pdf", 2, 100)  # the viewer's page images and figure boxes
            assert jpg.is_file() and jpg.read_bytes()[:2] == b"\xff\xd8", "page render: no JPEG"
            meta = page_meta(lib, "sample.pdf", 2, ocr=None)
            assert len(meta["figures"]) == 1, f"page render: expected 1 figure on p.2, got {len(meta['figures'])}"
            _log_result(log, "selftest step page-render OK")
            # the knowledge store: the vector extension is bundled and loads, and pages render from the store
            assert lib.vec, "store: the sqlite-vec extension didn't load (is vec0 bundled with the exe?)"
            assert lib.page_record("sample.pdf", 2) is not None, "store: page 2 has no stored render"
            _log_result(log, f"selftest step store OK (sqlite-vec {lib._db.execute('SELECT vec_version()').fetchone()[0]})")
        finally:
            lib.close()  # before the temp dir is deleted (Windows can't delete open files)
    _cloud_imports_check()
    _log_result(log, "selftest step cloud-imports OK")
    _server_roundtrip()
    _log_result(log, "selftest step server-roundtrip OK")
    _log_result(log, "selftest step docling OK (" + _docling_selftest() + ")")


def _docling_selftest() -> str:
    """The PDF parser layer: what is installed and in use on this PC. With Docling installed, both converters build
    from the presets this version verified (granite_docling_v2_2b); nothing is downloaded or converted."""
    st = docling_status(load_settings())
    if st["installed"]:
        build_standard_converter(docling_models_dir())
        build_vlm_converter(docling_models_dir())
    return (f"docling {'installed' if st['installed'] else 'not installed: legacy parser'}, "
            f"2B model {'present' if st['model_present'] else 'not downloaded'}, CUDA {st['cuda']}, "
            f"parser {st['active']}")


def _server_roundtrip() -> None:
    """The HTML UI server starts, serves index.html, refuses the API without the token, answers with it."""
    with _temp_home():
        core = Core()
        server = Server(core, ui_dir())
        try:
            url = server.start()
            base = url.split("/?")[0]
            r = requests.get(base + "/", timeout=5)
            assert r.status_code == 200 and "<html" in r.text.lower(), f"index.html: HTTP {r.status_code}"
            r = requests.get(base + "/api/state", timeout=5)
            assert r.status_code == 403, f"/api/state without token should be 403, got {r.status_code}"
            r = requests.get(base + "/api/state", headers={TOKEN_HEADER: server.token}, timeout=10)
            assert r.status_code == 200 and "settings" in r.json(), f"/api/state: HTTP {r.status_code}"
        finally:
            server.stop()
            core.library.close()


def _engine_selftest_body(model: str) -> None:
    """Smoke-test the bundled engine and live inference. _agent_roundtrip checks tool execution."""
    real_logs = data_dir() / "logs"  # the real data dir, resolved before the temp home replaces it

    def step(msg: str) -> None:
        print(f"[engine-selftest] {msg}", flush=True)

    with _temp_home() as tmp:
        core = Core(home=tmp / "home")
        try:
            step(f"installing engine {ENGINE_PINNED}")
            core.install_engine()
            step("starting engine")
            core.start_engine()
            step(f"pulling {model}")
            last = ""
            for p in core.models().pull(model):
                if p.status != last:
                    step(p.status)
                    last = p.status
            if last != "success":
                raise AssertionError(f"pulling {model} didn't finish (last status: {last!r})")
            s = core.get_settings()
            s.provider = "engine"
            s.thorough_provider = s.quick_provider = "local"
            s.thorough_model = s.quick_model = model
            s.roles_set = True
            core.set_settings(s)
            step("checking live inference")
            chat, _ = core._prepare("thorough")
            chat.options = {**chat.options, "temperature": 0, "num_predict": 32}
            reply = chat.complete("Reply with the word ready.", think=False, purpose="engine-selftest")
            if not reply.strip():
                raise AssertionError("the engine returned an empty reply")
            step(f"live inference OK: {len(reply.strip())} characters")
        finally:
            core.shutdown()
            try:  # the workflow's log step and upload read the real logs folder
                src = tmp / "home" / "logs" / "engine.log"
                if src.exists():
                    real_logs.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, real_logs / "engine.log")
            except OSError as e:
                step(f"couldn't copy engine.log: {e}")
        if core.engine.running():
            raise AssertionError("the engine process is still running after shutdown")
        step("engine stopped")


def _gui_selftest_body() -> None:
    """Import every GUI module the frozen Windows exe needs; no window is created."""
    import importlib
    import importlib.util

    mods = ["webview", "clr", "webview.platforms.winforms"]
    try:
        if importlib.util.find_spec("webview.platforms.edgechromium"):
            mods.append("webview.platforms.edgechromium")
    except (ImportError, ValueError):
        pass
    for m in mods:
        importlib.import_module(m)


def _gui_selftest() -> int:
    if sys.platform != "win32":
        log = data_dir() / "logs" / "selftest.log"
        print("gui-selftest skipped (not Windows)")
        _log_result(log, "gui-selftest skipped (not Windows)")
        return 0
    return _run_selftest("gui-selftest", _gui_selftest_body)


def _run_selftest(name: str, body: Callable[[], None]) -> int:
    log = data_dir() / "logs" / "selftest.log"  # the real data dir, resolved before any temp home
    try:
        body()
    except BaseException as e:  # a selftest reports every failure, including a crash
        if isinstance(e, KeyboardInterrupt):
            raise
        reason = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        print(f"{name} FAILED: {reason}")
        _log_result(log, f"{name} FAILED: {reason}")
        return 1
    print(f"{name} OK")
    _log_result(log, f"{name} OK")
    return 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _background_startup(core: Core, index: Callable[[str], object]) -> None:
    """Thread A: install (if needed) then start the engine. Thread B: index the PDF folder (through the
    server's index task, so the Library screen shows its progress). They run in parallel. Indexing runs at
    every startup: it is incremental (cheap once done) and so also resumes an interrupted first run."""
    s = core.get_settings()

    def engine_job() -> None:
        try:
            core.install_engine()  # a no-op when the engine is installed
            if core.get_settings().provider != "engine":  # switched to External Ollama while downloading
                return
            t = time.perf_counter()
            core.start_engine()
            _startup_log(f"engine ready in {time.perf_counter() - t:.1f}s")
            preload()
        except Exception as e:
            print(f"engine startup failed: {_one_line(e)}", file=sys.stderr)

    def preload() -> None:
        if core.missing_role_models():  # never load (or pull) what isn't installed
            _startup_log("role models not installed: no preload")
            return
        t = time.perf_counter()
        report = core.preload_roles()
        loads = ", ".join(f"{m} {s:.1f}s" for m, s in (report.load_s.items() if report else ()))
        _startup_log(f"role models ready in {time.perf_counter() - t:.1f}s" + (f" ({loads})" if loads else ""))

    def warm_job() -> None:
        w = core.warm_up()
        _startup_log(f"first-question warm-up done: "
                     f"search indexes + embedder {w.get('search', 0):.1f}s ({int(w.get('chunks', 0))} chunks)")

    def ollama_job() -> None:
        try:
            preload()
        except Exception as e:
            TELEMETRY.error("model", f"Model preload failed: {_one_line(e)}", e)
            print(f"model preload failed: {_one_line(e)}", file=sys.stderr)

    local_role = any(role(s, r)[0] not in CLOUD_IDS for r in ROLES)
    if s.provider == "engine" and local_role:  # all-cloud roles: no engine to install or start (R20)
        threading.Thread(target=engine_job, name="engine-startup", daemon=True).start()
    elif s.provider == "ollama":
        threading.Thread(target=ollama_job, name="role-preload", daemon=True).start()
    if s.pdf_folder and Path(s.pdf_folder).is_dir():
        index(s.pdf_folder)
    threading.Thread(target=warm_job, name="warm-up", daemon=True).start()  # after the index task started
    if docling_available() and not s.docling_model_status and not docling_model_present():
        # first launch: fetch Granite-Docling-v2-2B in the background (even on CPU: it is the default for a later GPU).
        # A failure is recorded and logged; the app and indexing go on with Docling Standard.
        threading.Thread(target=core.ensure_docling, name="docling-download", daemon=True).start()
    core.start_pack_check()  # the diagnostic pack's live link: imports only when the pack changed


def _show(url: str, no_window: bool, width: int = 1200, height: int = 850) -> None:
    """Open the UI: a pywebview window, or the default browser with --no-window (blocks until closed)."""
    if no_window:
        print(f"SmolAgent is running at {url} (Ctrl+C to quit)", flush=True)
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        return
    import webview  # imported here only: tests and selftests never need a GUI toolkit

    win = webview.create_window("SmolAgent", url, width=width, height=height, min_size=(1000, 640))
    with contextlib.suppress(Exception):  # timing only: never let it stop the window opening
        win.events.loaded += lambda *_: _startup_log("window loaded")
    webview.start()


def _stress_cli(args: argparse.Namespace, core: "Core | None" = None, root: Path | None = None) -> int:
    """--stress: run the chosen tests, print progress, write report.json + report.html."""
    if core is None:
        core = Core()
        try:
            return _stress_cli(args, core, root)
        finally:
            core.shutdown()
    s = core.get_settings()
    split = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]  # noqa: E731
    models = split(args.models)
    if s.provider == "engine" and getattr(args, "install", False) and not core.engine.installed_version():
        print("Installing the built-in engine…")
        core.install_engine()
    if s.provider == "engine" and not core.engine.running():
        with contextlib.suppress(Exception):
            core.start_engine()
    if getattr(args, "install", False):
        have = {m.name for m in core.models().installed()}
        for spec in models:
            m = PerfModel.parse(spec)
            if m.provider == "local" and _tagged(m.name) not in have and m.name not in have:
                print(f"Downloading {m.name}…")
                for _ in core.models().pull(m.name):
                    pass
    if not models:
        for r in ROLES:
            prov, model, _ = role(s, r)
            spec = model if prov not in CLOUD_IDS else f"{prov}/{model}"
            if model and spec not in models:
                models.append(spec)
    req = {"tests": split(args.tests), "models": models, "workloads": split(args.workloads),
           "minutes": args.minutes, "cloud_ok": split(args.cloud)}
    ctl = PerfControl(core)
    plan = ctl.plan(req)
    print(f"Stress test: {', '.join(plan['tests'])} on {', '.join(plan['models']) or 'no models'}")
    if plan["cloud_tokens"]:
        print(f"Cloud tokens, at most: {plan['cloud_tokens']:,} (cap {plan['cloud_cap']:,})")
    err = ctl.start(req, root)
    if err:
        print(err)
        return 2
    seen = 0
    try:
        while not ctl.test.progress.get("saved"):
            log = ctl.test.progress["log"]
            for line in log[seen:]:
                print(line)
            seen = len(log)
            time.sleep(0.5)
    except KeyboardInterrupt:
        ctl.stop()
        while not ctl.test.progress.get("saved"):
            time.sleep(0.2)
    for line in ctl.test.progress["log"][seen:]:
        print(line)
    p = ctl.test.progress
    if p.get("report_id"):
        print(f"Report: {(root or perf_root()) / p['report_id'] / 'report.html'}")
    if p.get("aborted"):
        print(f"Ended early: {p.get('error')}")
        return 1
    return 0


def _bakeoff_cli(args: argparse.Namespace, core: "Core | None" = None, root: Path | None = None) -> int:
    """--bakeoff: run every chosen loop on the chosen models, print the scorecard, write bakeoff.json + .html."""
    if core is None:
        core = Core()
        try:
            return _bakeoff_cli(args, core, root)
        finally:
            core.shutdown()
    s = core.get_settings()
    split = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]  # noqa: E731
    models = split(args.models)
    if s.provider == "engine" and not core.engine.running():
        with contextlib.suppress(Exception):
            core.start_engine()
    if not models:
        for r in ROLES:
            prov, model, _ = role(s, r)
            if model and prov not in CLOUD_IDS and model not in models:
                models.append(model)
    req = {"loops": split(args.loops), "models": models, "vision": args.vision_model, "cloud_ok": split(args.cloud),
           "step_questions": args.step_questions}
    ctl = PerfControl(core)
    plan = ctl.bakeoff_plan(req)
    print(f"Bake-off: {', '.join(plan['loops']) or 'no loops'} on {', '.join(plan['models']) or 'no models'}"
          + (f", vision {plan['vision']}" if plan["vision"] else ""))
    for n in plan["notes"]:
        print(n)
    err = ctl.start_bakeoff(req, root)
    if err:
        print(err)
        return 2
    seen = 0
    try:
        while not ctl.test.progress.get("saved"):
            log = ctl.test.progress["log"]
            for line in log[seen:]:
                print(line)
            seen = len(log)
            time.sleep(0.5)
    except KeyboardInterrupt:
        ctl.stop()
        while not ctl.test.progress.get("saved"):
            time.sleep(0.2)
    p = ctl.test.progress
    for line in p["log"][seen:]:
        print(line)
    print()
    print(bakeoff_table_text(p.get("report") or {}))
    if p.get("report_id"):
        print(f"\nScorecard: {(root or perf_root()) / p['report_id'] / 'bakeoff.html'}")
    if p.get("aborted"):
        print(f"Ended early: {p.get('error')}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    _ensure_std_streams()
    args = parse_args(argv)
    if args.selftest:
        return _run_selftest("selftest", _selftest_body)
    if args.gui_selftest:
        return _gui_selftest()
    if args.engine_selftest:
        return _run_selftest("engine-selftest", lambda: _engine_selftest_body(args.model))
    if args.prewarm:
        return _prewarm()
    if args.store_bench:
        print(json.dumps(store_bench(args.store_bench), indent=2), flush=True)
        return 0
    start_telemetry()
    try:
        if args.stress:
            return _stress_cli(args)
        if args.bakeoff:
            return _bakeoff_cli(args)
        return _run_app(args)
    finally:
        TELEMETRY.stop()


def start_telemetry(s: Settings | None = None) -> Path | None:
    """Open this run's App and Models logs (Settings → Logs) and hook Python logging and crashes into them.
    Saved keys are read once so they are redacted by value from the first line on."""
    s = s or load_settings()
    try:
        folder = TELEMETRY.start(s=s)
    except OSError as e:  # an unwritable log folder must not stop the app: fall back to the default
        print(f"logs: {s.logs_folder}: {_one_line(e)}; using the default folder", file=sys.stderr)
        try:
            folder = TELEMETRY.start(logs_default_root(), s=s)
        except OSError:
            return None
    install_log_hooks()
    for p in CLOUD_IDS:
        cloud_key(p)
    web_key()
    return folder


def _run_app(args: argparse.Namespace) -> int:
    _startup_log("modules loaded")
    core = Core()
    server = Server(core, ui_dir())
    url = server.start()
    _startup_log("interface server up; opening the window")
    if not args.no_window:
        def _open_window(link: str, title: str) -> None:
            import webview

            webview.create_window(title, link, width=900, height=1100)

        server.open_window = _open_window

        def _pick_folder() -> str | None:
            import webview

            if not webview.windows:
                return None
            kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or webview.FOLDER_DIALOG
            got = webview.windows[0].create_file_dialog(kind)
            return got[0] if got else None

        server.pick_folder = _pick_folder

        def _save_file(folder: str, name: str) -> str | None:
            import webview

            if not webview.windows:
                return None
            kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG
            got = webview.windows[0].create_file_dialog(kind, directory=folder, save_filename=name)
            if not got:
                return None
            return got if isinstance(got, str) else got[0]

        server.save_file = _save_file

        def _notify() -> None:
            """Flash the main window's taskbar button until it comes to the front (Windows)."""
            if sys.platform != "win32":
                return
            import ctypes
            from ctypes import wintypes

            import webview

            hwnd = int(webview.windows[0].native.Handle.ToInt64())

            class FLASHWINFO(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.UINT), ("hwnd", wintypes.HWND), ("dwFlags", wintypes.DWORD),
                            ("uCount", wintypes.UINT), ("dwTimeout", wintypes.DWORD)]

            fi = FLASHWINFO(ctypes.sizeof(FLASHWINFO), hwnd, 0x3 | 0xC, 0, 0)  # FLASHW_ALL | FLASHW_TIMERNOFG
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(fi))

        server.notify = _notify
    _background_startup(core, server.start_index)
    try:
        _show(url, args.no_window, 1400, 900)
    finally:
        core.shutdown()
        server.stop()
    return 0

if __name__ == "__main__":
    sys.exit(main())

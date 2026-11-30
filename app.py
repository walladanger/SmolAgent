"""SmolAgent: agentic search over car-repair PDFs (single-file app)."""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

# Before smolagents/LiteLLM are imported: use LiteLLM's bundled model cost map instead of fetching it
# from the internet at import time.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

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


CONFIG_VERSION = 2
ROLES = ("thorough", "quick")
CLOUD_IDS = ("anthropic", "openai", "gemini")
_Q8, _Q4 = "qwen3.8:27b-q8_0", "qwen3.8:27b-q4_K_M"
PRESETS: dict[str, tuple[str, str]] = {  # name -> (thorough model, quick model)
    "A": (_Q8, DEFAULT_ENGINE_MODEL),
    "B": (_Q8, _Q4),
    "C": (_Q8, _Q8),
}


@dataclass
class Settings:
    config_version: int = CONFIG_VERSION
    pdf_folder: str = ""
    provider: str = "engine"  # local backend: engine | ollama
    engine_port: int = 11435
    engine_models_dir: str = ""  # "" means data_dir()/models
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
    check_mode: str = "off"  # off | review | consensus (roadmap Stage 8/9)
    check_model: str = "inkling-2-mini"
    preset: str = "both"  # the preset card last applied (roadmap Stage 8)
    web_tips: bool = True  # Stage 11: community tips from the web
    web_exp: bool = True  # Stage 11: owner experiences from the web
    gpus: list[str] | None = None  # None = all detected GPUs
    gpus_known: list[str] = field(default_factory=list)
    cpu_only: bool = False
    theme: str = "Soft"
    k: int = 8


def role(s: Settings, name: str) -> tuple[str, str, bool]:
    """(provider, model, think) for a role name in ROLES."""
    return getattr(s, f"{name}_provider"), getattr(s, f"{name}_model"), getattr(s, f"{name}_think")


def apply_preset(s: Settings, name: str) -> Settings:
    thorough, quick = PRESETS[name]
    return replace(s, thorough_provider="local", thorough_model=thorough, thorough_think=True,
                   quick_provider="local", quick_model=quick, quick_think=False, roles_set=True)


def default_roles(total_vram_gb: float) -> tuple[str, str]:
    """First-run (thorough, quick) models by total VRAM of the GPUs the engine may use."""
    if total_vram_gb >= 44:
        return PRESETS["A"]
    if total_vram_gb >= 22:
        return (_Q4, _Q4)
    return (DEFAULT_ENGINE_MODEL, DEFAULT_ENGINE_MODEL)


def migrate_v1(raw: dict) -> tuple[dict, str | None]:
    """v1 config dict -> (v2 dict, cloud provider id whose keyring key must move, or None)."""
    out = {k: v for k, v in raw.items() if k not in ("engine_model", "ollama_model", "cloud_model")}
    out["config_version"] = CONFIG_VERSION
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
    if migrated:
        raw, move_key = migrate_v1(raw)
        if move_key:
            _move_cloud_key(move_key)
    known = {f.name for f in fields(Settings)}
    s = Settings(**{k: v for k, v in raw.items() if k in known})
    if migrated:
        with contextlib.suppress(OSError):  # best effort: a read-only folder must not stop the app
            save_settings(s)
    return s


def save_settings(s: Settings) -> None:
    _config_path().write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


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
    kind: str  # "text" | "diagram"
    text: str


_ocr_engine = None


def ocr_png(png: bytes) -> list[str]:
    """OCR a PNG and return its text lines (RapidOCR, loaded lazily)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(png)
    return [item[1] for item in result or [] if item[1].strip()]


def ocr_boxes(png: bytes) -> list[tuple[str, float, float, float, float]]:
    """OCR a PNG and return (text, x, y, w, h) word boxes in pixels (RapidOCR, loaded lazily). Used for
    locating legend item numbers inside figure crops (roadmap Stage 7)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(png)
    out: list[tuple[str, float, float, float, float]] = []
    for item in result or []:
        box, text = item[0], (item[1] or "").strip()
        if not text or not box:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        out.append((text, x0, y0, x1 - x0, y1 - y0))
    return out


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


# ===== INDEX =====

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
RRF_K = 60
CANDIDATES = 30
SNIPPET_CHARS = 400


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
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        return _unit(np.array(list(self._get().embed(texts)), dtype=np.float32))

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


@dataclass
class IndexReport:
    added: list[str]
    updated: list[str]
    removed: list[str]
    skipped: list[tuple[str, str]]
    no_text_pages: list[tuple[str, int]]


_SCHEMA = """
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
"""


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


class Library:
    def __init__(self, home: Path, embedder: Embedder) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.RLock()  # database access
        self._index_lock = threading.Lock()  # one index_folder() run at a time
        self._db = sqlite3.connect(self.home / "index.db", check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._cache = None  # (rows, matrix, bm25) built lazily, dropped on any index change

    def close(self) -> None:
        """Close index.db (and its WAL files). Idempotent; later use raises sqlite3.ProgrammingError.
        Windows can't delete a folder while these files are open."""
        with self._lock:
            self._cache = None
            self._db.close()

    # -- indexing ---------------------------------------------------------

    def index_folder(self, folder: Path, progress: Callable[..., None] | None = None) -> IndexReport:
        """Index new and changed PDFs under `folder` and purge the ones that are gone.

        progress(file, done, total) is called after each file. A callback that also accepts
        (page, pages) is called while a file is read too: progress(file, done, total, page, pages),
        where `done` counts the files already finished and page 0 means the file was just opened.
        Raises IngestError, leaving the index unchanged, if the folder is missing, can't be fully
        listed, or holds no PDFs while the index has some. Listing and hashing run without the
        library lock; only database reads and writes take it."""
        folder = Path(folder)
        if not folder.is_dir():
            raise IngestError(f"PDF folder not found: {folder}")
        with self._index_lock:  # one run at a time (startup indexing vs the Index now button)
            return self._index(folder, progress)

    def _index(self, folder: Path, progress: Callable[..., None] | None) -> IndexReport:
        on_disk = _list_pdfs(folder)
        with self._lock:
            known = {r[0]: r[1:] for r in self._db.execute("SELECT file, sha256, mtime, path FROM files")}
        if known and not on_disk:
            raise IngestError(f"No PDFs found in {folder}; index left unchanged.")
        report = IndexReport([], [], [], [], [])
        gone = sorted(set(known) - set(on_disk))
        if gone:
            with self._lock:
                for rel in gone:
                    self._delete_file(rel)
            report.removed += gone
        todo: list[tuple[str, Path, str, float, bool]] = []
        for rel in sorted(on_disk):
            path, old = on_disk[rel], known.get(rel)
            try:  # an unreadable file is skipped; the rest of the run goes on
                mtime = path.stat().st_mtime
                digest = None if old and old[1] == mtime else _sha256(path)
            except Exception as e:
                report.skipped.append((rel, f"{type(e).__name__}: {e}"))
                continue
            if old and digest in (None, old[0]):  # same content: keep mtime and path current
                if (old[1], old[2]) != (mtime, str(path)):  # e.g. the folder was moved or re-lettered
                    with self._lock:
                        self._db.execute("UPDATE files SET mtime=?, path=? WHERE file=?", (mtime, str(path), rel))
                continue
            todo.append((rel, path, digest, mtime, old is not None))
        pages_cb = progress if progress is not None and _wants_pages(progress) else None
        total = len(todo)
        for done, (rel, path, digest, mtime, existed) in enumerate(todo):
            on_page = None
            if pages_cb is not None:
                def on_page(page: int, pages: int, rel=rel, done=done) -> None:
                    pages_cb(rel, done, total, page, pages)
            try:
                pages = list(extract_pages(path, rel, on_page=on_page))
                chunks = [c for p in pages for c in chunk_page(p)]
                embs = self.embedder.embed_docs([c.text for c in chunks])
                self._write_file(rel, path, digest, mtime, pages, chunks, embs)
            except Exception as e:  # one bad file must not stop the run (KeyboardInterrupt still propagates)
                msg = str(e) if isinstance(e, IngestError) else f"{type(e).__name__}: {e}"
                report.skipped.append((rel, msg))
            else:
                (report.updated if existed else report.added).append(rel)
                report.no_text_pages += [(rel, p.page) for p in pages
                                         if not p.text.strip() and not p.diagram_text.strip()]
            if progress:
                progress(rel, done + 1, total)
        return report

    def _delete_file(self, rel: str) -> None:
        for t in ("chunks", "pages", "files"):
            self._db.execute(f"DELETE FROM {t} WHERE file=?", (rel,))
        self._cache = None

    def _write_file(self, rel, path, digest, mtime, pages, chunks, embs) -> None:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                for t in ("chunks", "pages", "files"):
                    self._db.execute(f"DELETE FROM {t} WHERE file=?", (rel,))
                self._db.executemany(
                    "INSERT INTO pages VALUES(?,?,?,?,?)",
                    [(p.file, p.page, p.text, p.diagram_text, int(p.has_images)) for p in pages])
                self._db.executemany(
                    "INSERT INTO chunks(file,page,chunk_idx,kind,text,emb) VALUES(?,?,?,?,?,?)",
                    [(c.file, c.page, c.chunk_idx, c.kind, c.text, embs[j].astype(np.float32).tobytes())
                     for j, c in enumerate(chunks)])
                self._db.execute(
                    "INSERT INTO files VALUES(?,?,?,?,?,?)",
                    (rel, str(path), digest, mtime, len(pages), datetime.now(timezone.utc).isoformat()))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            finally:
                self._cache = None

    # -- search -----------------------------------------------------------

    def _load(self):
        if self._cache is None:
            from rank_bm25 import BM25Okapi

            rows = self._db.execute("SELECT file, page, kind, text, emb FROM chunks ORDER BY id").fetchall()
            if not rows:
                self._cache = ([], None, None)
            else:
                matrix = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
                bm25 = BM25Okapi([_tokens(r[3]) or ["\0"] for r in rows])
                self._cache = (rows, matrix, bm25)
        return self._cache

    def search(self, query: str, k: int = 8) -> list[Hit]:
        with self._lock:
            rows, matrix, bm25 = self._load()
        if not rows or not query.strip():
            return []
        q = _tokens(query)
        fused: dict[int, float] = {}
        if q:
            scores = bm25.get_scores(q)
            order = [int(i) for i in np.argsort(-scores)[:CANDIDATES] if scores[i] > 0]
            for rank, i in enumerate(order, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        sims = matrix @ self.embedder.embed_query(query)
        for rank, i in enumerate(np.argsort(-sims)[:CANDIDATES], 1):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        best: dict[tuple[str, int], tuple[int, float]] = {}
        for i, sc in sorted(fused.items(), key=lambda kv: -kv[1]):
            best.setdefault((rows[i][0], rows[i][1]), (i, sc))
        hits = []
        for rank, (i, sc) in enumerate(list(best.values())[:k], 1):
            f, page, kind, text, _ = rows[i]
            hits.append(Hit(rank, f, page, kind, " ".join(text.split())[:SNIPPET_CHARS], sc))
        return hits

    # -- lookups ----------------------------------------------------------

    def page_text(self, file: str, page: int) -> tuple[str, str]:
        with self._lock:
            r = self._db.execute("SELECT text, diagram_text FROM pages WHERE file=? AND page=?", (file, page)).fetchone()
        if r is None:
            raise KeyError((file, page))
        return r[0], r[1]

    def page_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._db.execute("SELECT file, pages FROM files ORDER BY file").fetchall())

    def diagram_pages(self, file: str) -> set[int]:
        with self._lock:
            rows = self._db.execute("SELECT page FROM pages WHERE file=? AND diagram_text<>''", (file,)).fetchall()
        return {r[0] for r in rows}

    def pdf_path(self, file: str) -> Path:
        with self._lock:
            r = self._db.execute("SELECT path FROM files WHERE file=?", (file,)).fetchone()
        if r is None:
            raise KeyError(file)
        return Path(r[0])

    def stats(self) -> dict:
        with self._lock:
            q = lambda sql: self._db.execute(sql).fetchone()[0]  # noqa: E731
            return {
                "files": q("SELECT COUNT(*) FROM files"),
                "pages": q("SELECT COUNT(*) FROM pages"),
                "chunks": q("SELECT COUNT(*) FROM chunks"),
                "ocr_pages": q("SELECT COUNT(*) FROM pages WHERE diagram_text<>''"),
                "last_indexed": q("SELECT MAX(indexed_at) FROM files"),
            }


# ===== AGENT =====
import keyring  # noqa: E402
import requests  # noqa: E402
from smolagents import LiteLLMModel, Model, Tool, ToolCallingAgent  # noqa: E402
from smolagents.monitoring import LogLevel  # noqa: E402

SYSTEM_PROMPT = """You are a repair-manual assistant. Answer only from the user's PDF manuals using your tools.
1. Decide if the question is a DIAGNOSIS (symptom/fault code) or a HOW-TO (a job to do).
2. Search with 2-3 different phrasings: include part names, component codes, fault codes and synonyms.
3. Before writing steps, open the most relevant pages with read_page.
4. DIAGNOSIS answer: "Likely causes", most likely first, each with the checks to do.
   HOW-TO answer: numbered steps, then tools/parts if the manual lists them.
5. Cite every point as (File.pdf, p.N) using the exact file names from the tools.
6. If the manuals don't cover it, say so and list what you searched for.
7. If you add anything from general knowledge, label it "(general knowledge)"."""


READ_PAGE_MAX_CHARS = 6000
TRUNCATED_MARK = "\n[…truncated]"


class SearchManualsTool(Tool):
    name = "search_manuals"
    description = ("Search the user's repair manuals. Returns numbered hits as: [n] (File.pdf, p.N) [text|diagram] "
                   "snippet. Cite pages exactly as written there: (File.pdf, p.N).")
    inputs = {
        "query": {"type": "string", "description": "What to look for: part names, component codes, fault codes, synonyms."},
        "k": {"type": "integer", "description": "Max number of hits (default 8).", "nullable": True},
    }
    output_type = "string"

    def __init__(self, library: "Library") -> None:
        super().__init__()
        self.library = library

    def forward(self, query: str, k: int | None = None) -> str:
        hits = self.library.search(query, k=k or 8)
        if not hits:
            return f'No matches for "{query}".'
        return "\n".join(f"[{h.rank}] ({h.file}, p.{h.page}) [{h.kind}] {h.snippet}" for h in hits)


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


def _point_litellm_at(base: str | None) -> None:
    """LiteLLM's Ollama model-info lookups (POST /api/show) ignore api_base and fall back to
    $OLLAMA_API_BASE, else localhost:11434 (the user's own Ollama). Aim that fallback at our base too."""
    if base:
        os.environ["OLLAMA_API_BASE"] = base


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
    """`e`, then the exceptions it was raised from or during (smolagents and LiteLLM both wrap errors)."""
    seen: set[int] = set()
    x: BaseException | None = e
    while x is not None and id(x) not in seen and len(seen) < limit:
        seen.add(id(x))
        yield x
        x = x.__cause__ or x.__context__


def is_auth_error(e: BaseException) -> bool:
    """True when a provider rejected the API key (LiteLLM AuthenticationError, or any HTTP 401)."""
    return any(getattr(x, "status_code", None) == 401 or type(x).__name__ == "AuthenticationError"
               for x in _exc_chain(e))


def cloud_key_rejected_text(provider: str) -> str:
    return (f"{CLOUD_PROVIDERS[provider].label} rejected the API key. "
            "Paste a new one under Settings → Cloud and press Test.")


def cloud_key(provider: str) -> str | None:
    try:
        return keyring.get_password("SmolAgent", CLOUD_PROVIDERS[provider].key_user) or None
    except Exception:  # noqa: BLE001 - keyring backends raise assorted errors
        return None


def set_cloud_key(provider: str, key: str) -> None:
    keyring.set_password("SmolAgent", CLOUD_PROVIDERS[provider].key_user, key)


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


def build_model(s: Settings, role_name: str, engine_url: str | None = None, can_think: bool = True) -> Model:
    """LiteLLM model for one role. Local roles always carry keep_alive=-1 and num_ctx; reasoning_effort is
    sent only when `can_think` (the model reports the "thinking" capability). Cloud roles send neither."""
    provider, model, think = role(s, role_name)
    if provider in CLOUD_PROVIDERS:
        key = cloud_key(provider)
        if not key:
            raise CloudError(f"No {CLOUD_PROVIDERS[provider].label} API key set. Add an API key in Settings.")
        return _cloud_model(provider, model, key)
    base = engine_url if s.provider == "engine" else s.ollama_url
    _point_litellm_at(base)
    kw: dict = {"num_ctx": s.num_ctx, "keep_alive": -1}
    if can_think:
        kw["reasoning_effort"] = "high" if think else "none"
    return LiteLLMModel(model_id=f"ollama_chat/{model}", api_base=base, **kw)


def _cloud_model(provider: str, model: str, key: str, **extra) -> Model:
    """The cloud path of build_model (also run by --selftest): a LiteLLM model for a cloud provider id,
    with a request timeout and no reasoning_effort (ruling R2)."""
    return LiteLLMModel(model_id=CLOUD_PROVIDERS[provider].prefix + model, api_key=key, timeout=CLOUD_TIMEOUT_S,
                        **extra)


# ---- structured answers (HTML UI, roadmap Stage 3) ----
STRUCTURED_PROMPT = """
OUTPUT FORMAT (required): call final_answer with ONE JSON object (no prose around it):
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
Rules: every step cites a page you opened with read_page. Torques, sizes and counts only from pages you read.
"detail" lines must come from the pages; leave out any you cannot support. Steps are numbered from 1 in the
order given; kit "steps" and "step" use those numbers. HOW-TO: steps in work order. DIAGNOSIS: steps are the
likely causes, most likely first, each with "checks". LOOK-UP: kind "look", one step with the page."""

ANSWER_KINDS = ("howto", "diag", "look")


def _json_blob(raw) -> dict | None:
    """The JSON object a model put in final_answer: a dict already, or text that holds one (fences ok)."""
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
    kind = obj.get("kind") if obj.get("kind") in ANSWER_KINDS else ("howto" if n > 1 else "look")
    sources, seen = [], set()
    for ref in [s["page"] for s in steps if s["page"]] + [{"file": f, "page": p} for f, p in sorted(read)]:
        key = (ref["file"], ref["page"])
        if key not in seen:
            seen.add(key)
            sources.append(ref)
    return {"kind": kind, "title": str(obj.get("title") or "Answer").strip(), "intro": str(obj.get("intro") or "").strip(),
            "value": str(obj.get("value") or "").strip(), "steps": steps,
            "kit": {"tools": tools, "fasteners": fasteners}, "sources": sources, "structured": True}


def build_agent(library: "Library", model: Model, structured: bool = False) -> ToolCallingAgent:
    tools = [SearchManualsTool(library), ReadPageTool(library), ListManualsTool(library)]
    prompt = SYSTEM_PROMPT + (STRUCTURED_PROMPT if structured else "")
    return ToolCallingAgent(tools=tools, model=model, max_steps=8 if structured else 6, instructions=prompt,
                             verbosity_level=LogLevel.OFF)  # a desktop app: no console output


def _step_key(step: dict) -> tuple[str | None, int | None, str]:
    """(file, page, title) used to align steps across two models."""
    pg = step.get("page")
    file = (pg or {}).get("file") if isinstance(pg, dict) else None
    page = (pg or {}).get("page") if isinstance(pg, dict) else None
    return file, page, (step.get("title") or "").strip().lower()


def merge_answers(a: dict, b: dict, a_header: str, b_header: str) -> dict:
    """Combine two structured answers (roadmap Stage 9). The lead model's steps are kept; the partner's
    matching steps are noted as agreed and its extra steps are appended and flagged `from_b`. A plain
    `agree` list summarises what the two models read and where they differed."""
    steps_a = [s for s in a.get("steps") or []]
    steps_b = [s for s in b.get("steps") or []]
    used_a: set[int] = set()
    matched_b: set[int] = set()
    for bi, sb in enumerate(steps_b):
        kb = _step_key(sb)
        for ai, sa in enumerate(steps_a):
            if ai in used_a:
                continue
            ka = _step_key(sa)
            if ka[2] and ka[2] == kb[2]:
                used_a.add(ai)
                matched_b.add(bi)
                break
    extras = [s for bi, s in enumerate(steps_b) if bi not in matched_b]
    for s in extras:
        s = dict(s)
        s["from_b"] = True
        steps_a.append(s)
    pages_a = sorted({f"{p.get('file')} p.{p.get('page')}" for p in a.get("sources") or [] if isinstance(p, dict)})
    pages_b = sorted({f"{p.get('file')} p.{p.get('page')}" for p in b.get("sources") or [] if isinstance(p, dict)})
    lead = len(a.get("steps") or [])
    agree = [
        f"Both searched and answered on their own. {a_header} read {len(pages_a)} page(s); {b_header} read {len(pages_b)}.",
        f"Agreed on {lead - len(extras)} of {lead} steps, and the pages back them.",
    ]
    if extras:
        agree.append(f"{len(extras)} step(s) only {b_header} listed; they are shown with their evidence for you to judge.")
    if b.get("value") and a.get("value") and str(b["value"]).strip() != str(a["value"]).strip():
        agree.append(f"The two models differed on the value: {a_header} said {a['value']}, {b_header} said {b['value']}.")
    out = dict(a)
    out["steps"] = steps_a
    out["agree"] = agree
    out["consensus"] = True
    return out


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


# ===== ENGINE =====
import shutil  # noqa: E402
import socket  # noqa: E402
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
                self._stop_locked()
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
            out.append(ModelInfo(name, int(m.get("size") or 0), tools))
        return out

    def pull(self, name: str, cancel: threading.Event | None = None) -> Iterator[PullProgress]:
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

    def delete(self, name: str) -> None:
        r = requests.delete(f"{self.base}/api/delete", json={"model": name}, timeout=10)
        r.raise_for_status()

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
        r = requests.post(f"{self.base}/api/generate",
                          json={"model": name, "keep_alive": -1, "options": {"num_ctx": num_ctx}},
                          timeout=(10, 600))
        d = self._generate_json(r)
        ns = d.get("load_duration")
        if isinstance(ns, (int, float)) and ns > 0:
            return float(ns) / 1e9
        return time.perf_counter() - t0  # Ollama may omit load_duration for an empty-prompt load

    def unload(self, name: str) -> None:
        r = requests.post(f"{self.base}/api/generate", json={"model": name, "keep_alive": 0},
                          timeout=(10, 600))
        self._generate_json(r)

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
        if len(names) > 1 and not self._fits({m.name: m for m in self.models.loaded()}, names):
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
            return Ensure(want, None, False)
        if not swapping:
            if other is not None and other in present:
                return Ensure(other, None, True)  # never load mid-chat
            return Ensure(want, None, False)  # Ollama loads it on the chat request
        if not both_fit and other is not None and other != want and other in present:
            self.models.unload(other)
        return Ensure(want, self.models.load(want, self.num_ctx), False)


# ===== CORE =====
from dataclasses import field, replace  # noqa: E402

from smolagents.memory import FinalAnswerStep, ToolCall  # noqa: E402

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
    kind: str  # "step" | "answer" | "error"
    text: str
    pages: list[tuple[str, int, Path]] = field(default_factory=list)
    header: str = ""  # "answer" events: who answered, e.g. "Thorough · qwen3:8b · thinking on"
    data: dict | None = None  # "answer" events with structured=True: the parse_answer() dict


@dataclass
class Status:
    ok: bool
    text: str


def render_page(library: "Library", file: str, page: int) -> Path:
    """PNG of one manual page (zoom 1.5), cached under data_dir()/page_cache."""
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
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
    viewer zooms in). Cached under data_dir()/page_cache; the key includes the PDF's size and mtime."""
    from PIL import Image, ImageFilter
    import pymupdf as fitz

    dpi = max(72, min(int(dpi), 300))
    pdf = library.pdf_path(file)
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{_file_tag(pdf)}_{page}_{dpi}.jpg"
    if out.exists():
        return out
    with fitz.open(pdf) as doc:
        pix = doc[page - 1].get_pixmap(dpi=dpi)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    im.save(tmp, "JPEG", quality=85, optimize=True)
    os.replace(tmp, out)
    return out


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
    items: list[LegendItem] = []
    note_open = False
    for _, x, text in lines:
        m = _ITEM_RE.match(text)
        if m and x < fig_left and len(m.group(2)) <= 80:
            n = int(m.group(1))
            if items and n <= items[-1].n:  # numbering restarted: a second list or a body paragraph
                if n == 1:
                    items = []
                else:
                    continue
            items.append(LegendItem(n, m.group(2).strip()))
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


def page_meta(library: "Library", file: str, page: int, ocr: Callable[[bytes], list[str]] | None = ocr_png,
              ocr_boxes: Callable | None = None) -> dict:
    """{w, h, title, figures, legend} for one page, coordinates in UNIT_DPI pixels. Cached as JSON next to
    the renders (computing it OCRs each figure's corner once). With `ocr_boxes`, each figure also gets a
    `marks` list of [n, x, y] legend-number positions (roadmap Stage 7)."""
    import pymupdf as fitz

    pdf = library.pdf_path(file)
    cache = data_dir() / "page_cache"
    cache.mkdir(parents=True, exist_ok=True)
    suffix = "meta3" if ocr_boxes is not None else "meta2"
    out = cache / f"{_file_tag(pdf)}_{page}.{suffix}.json"
    if out.exists():
        try:
            return json.loads(out.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    k = UNIT_DPI / 72
    with fitz.open(pdf) as doc:
        p = doc[page - 1]
        figs = figure_boxes(p, ocr)
        legend = parse_legend(p, figs)
        title = ""
        for b in p.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if spans and max(s["size"] for s in spans) >= 12 and 70 < ln["bbox"][1] < p.rect.height * 0.92:
                    title = "".join(s["text"] for s in spans).strip()
                    break
            if title:
                break
        marks = legend_marks(p, figs, legend, ocr_boxes) if ocr_boxes is not None else [[] for _ in figs]
        figures = [{"x": round(f.x * k), "y": round(f.y * k), "w": round(f.w * k), "h": round(f.h * k),
                    "code": f.code, "marks": marks[i]} for i, f in enumerate(figs)]
        meta = {
            "w": round(p.rect.width * k), "h": round(p.rect.height * k), "title": title,
            "figures": figures,
            "legend": [asdict(i) for i in legend],
            # text lines [x, y, w, h]: the viewer frames a figure together with the instructions beside it
            "lines": [[round(ln["bbox"][0] * k), round(ln["bbox"][1] * k), round((ln["bbox"][2] - ln["bbox"][0]) * k),
                       round((ln["bbox"][3] - ln["bbox"][1]) * k)]
                      for b in p.get_text("dict")["blocks"] for ln in b.get("lines", [])
                      if "".join(sp["text"] for sp in ln["spans"]).strip()],
        }
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(meta), "utf-8")
    os.replace(tmp, out)
    return meta



def _name_score(part: str, name: str) -> float:
    """How well a legend name matches the part a step is about (token overlap, 0..1)."""
    a = {t for t in _tokens(part) if len(t) > 2}
    b = {t for t in _tokens(name) if len(t) > 2}
    if not a or not b:
        return 0.0
    stem = lambda t: t[:-1] if t.endswith("s") else t  # noqa: E731
    a, b = {stem(t) for t in a}, {stem(t) for t in b}
    return len(a & b) / len(b)


def legend_marks(pdf_page, figures: list[Figure], legend: list[LegendItem],
                 ocr_boxes: Callable[[bytes], list[tuple[str, float, float, float, float]]]) -> list[list]:
    """For each figure, the in-figure pixel position of each legend item number (roadmap Stage 7).

    The manuals draw legend numbers as raster text inside the figures; RapidOCR on the figure crop gives
    digit boxes, which locate item `n` inside the figure without a vision model. Returns one list per
    figure of [n, x, y] in UNIT_DPI page pixels; empty where OCR finds nothing."""
    import pymupdf as fitz

    want = {it.n for it in legend}
    k = UNIT_DPI / 72
    out: list[list] = []
    for f in figures:
        marks: list[list] = []
        try:
            png = pdf_page.get_pixmap(dpi=300, clip=fitz.Rect(f.x, f.y, f.x + f.w, f.y + f.h)).tobytes("png")
            for text, x, y, w, h in ocr_boxes(png):
                if text.isdigit():
                    n = int(text)
                    if n in want:
                        # centroid of the digit, mapped back to page coordinates in UNIT_DPI units
                        cx = f.x * k + (x + w / 2) * (f.w * k / (f.w * 300 / 72))
                        cy = f.y * k + (y + h / 2) * (f.h * k / (f.h * 300 / 72))
                        marks.append([n, round(cx), round(cy)])
        except Exception:  # OCR is a nicety; a figure without marks is still a figure
            pass
        out.append(marks)
    return out


def find_figure(library: "Library", file: str, part: str, near: int | None = None, max_pages: int = 12,
                ocr: Callable[[bytes], list[str]] | None = ocr_png) -> dict | None:
    """The manual figure that best shows `part` (roadmap Stage 6): pages of `file` that the search finds for the
    part, plus the overview pages just before `near`, scored by how well a legend item names the part.
    Returns {file, page, figure, item, legend} or None. Never invents: no matching legend item, no figure."""
    if not part.strip() or file not in library.page_counts():
        return None
    n = library.page_counts()[file]
    pages: list[int] = [p for p in range(near, max(0, near - 8), -1) if 1 <= p <= n] if near else []
    for h in library.search(part, k=16):  # overview pages just before the step first, then search hits
        if h.file == file and h.page not in pages:
            pages.append(h.page)
    import pymupdf as fitz

    code_re = re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]{1,5}(?:-[A-Z0-9]{1,4})?\b")
    with fitz.open(library.pdf_path(file)) as doc:
        def codes(pg: int) -> list[str]:  # variant codes such as FN3, FNR-G, C60 printed on a page
            text = re.sub(r"\b([A-Z]{2,})\s(\d)\b", r"\1\2", doc[pg - 1].get_text())  # "FN 3" -> "FN3"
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


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", v))


def _tagged(name: str) -> str:
    """Ollama always reports tagged names: a bare role model "qwen3" is "qwen3:latest" on the wire."""
    return name if ":" in name else f"{name}:latest"


def _one_line(e: BaseException) -> str:
    msg = " ".join(str(e).split())
    return (msg or type(e).__name__)[:300]


class ChatSession:
    """One conversation: holds one agent (and so its memory) for the model it was built with."""

    def __init__(self) -> None:
        self.agent: ToolCallingAgent | None = None
        self.model: Model | None = None
        self.structured = False  # the agent was built for the HTML UI's JSON answers


class Core:
    """The only thing the UI talks to. Construction never starts the engine or touches the network."""

    def __init__(self, home: Path | None = None, model: Model | None = None, engine: "Engine | None" = None,
                 detect: Callable[[], list[GpuInfo]] = detect_gpus,
                 models_by_role: dict[str, Model] | None = None):
        self.home = Path(home) if home is not None else data_dir()
        self.settings = load_settings()
        self.library = Library(self.home, Embedder())  # Embedder loads its model on first use
        self.engine = engine or Engine(self.home, self.settings)
        self._detect = detect  # test seam; only called from start_engine
        self._gpus: list[GpuInfo] = []
        self._gpu_telemetry_cache: list[dict] | None = None
        self._gpu_telemetry_at: float = 0.0
        self.gpu_notices: list[str] = []  # one-time GPU notices (detection), kept for the session
        self.load_notices: list[str] = []  # fit / load notices: each preload replaces them
        # (base url, tagged model) -> "engine" | "ollama": models this session pinned (keep_alive -1)
        self._pinned: dict[tuple[str, str], str] = {}
        self.preload_thread: threading.Thread | None = None  # the last background preload (tests join it)
        self.unload_thread: threading.Thread | None = None  # the last background unload (tests join it)
        # test seam, kept across set_settings(): `model` stands in for both roles, models_by_role per role
        self._injected: dict[str, Model] = {r: model for r in ROLES} if model is not None else {}
        self._injected.update(models_by_role or {})
        self._role_models: dict[str, tuple[tuple, Model]] = {}  # role -> (cache key, model)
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
                self._role_models.clear()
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
        try:
            self.engine.install(version, rec, phase=rec_phase)
        finally:
            self._install_text = None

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

    def gpu_telemetry(self, run: Callable = subprocess.run) -> list[dict]:
        """Live VRAM / utilisation / temperature for the GPUs the engine may use (roadmap Stage 12).

        Reads nvidia-smi once per second at most (cached). Returns [] when CPU-only, when there is no
        NVIDIA GPU, or when nvidia-smi is missing. ``run`` is a test seam, like ``detect_gpus``."""
        s = self.settings
        if s.cpu_only or not self._gpus:
            return []
        ticked = set(s.gpus) if s.gpus is not None else {g.uuid for g in self._gpus}
        uuids = [g.uuid for g in self._gpus if g.uuid in ticked]
        if not uuids:
            return []
        now = time.monotonic()
        if self._gpu_telemetry_cache is not None and now - self._gpu_telemetry_at < 1.0:
            return self._gpu_telemetry_cache
        query = ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            r = run(query, capture_output=True, text=True, timeout=5, creationflags=flags)
        except (OSError, subprocess.SubprocessError):
            return []
        if r.returncode != 0:
            return []
        rows: dict[str, dict] = {}
        for line in (r.stdout or "").splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 5 or not parts[0]:
                continue
            try:
                used, total, util = int(float(parts[1])), int(float(parts[2])), int(float(parts[3]))
            except ValueError:
                continue  # a line we can't parse shouldn't hide the other GPUs
            try:
                temp = int(float(parts[4]))
            except ValueError:
                temp = 0  # nvidia-smi reports "[N/A]" when a sensor is missing; don't drop the card for it
            rows[parts[0]] = {"uuid": parts[0], "used_mb": used, "total_mb": total, "util": util, "temp": temp}
        out = [rows[u] for u in uuids if u in rows]
        self._gpu_telemetry_cache, self._gpu_telemetry_at = out, now
        return out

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
        with self._engine_op("starting"):
            self._apply_gpus()
            url = self.engine.start()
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
    def index_folder(self, folder: str, progress: Callable[[str, int, int], None] | None = None) -> IndexReport:
        return self.library.index_folder(Path(folder), progress)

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
                return None
            finally:
                self._set_loading(None)
            self.load_times = {r: report.load_s[m] for r, m in zip(ROLES, (thorough, quick))
                               if m in report.load_s}
            self.both_fit = report.both_fit if gen == self._gen else None  # settings changed meanwhile
            notes = list(dict.fromkeys(report.notices + self._spill_notices(slots, report.resident, targets)))
            self.load_notices = notes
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

    def _model_for(self, role_name: str, base: str | None, can_think: bool, model_name: str | None = None) -> Model:
        """The chat model for a role, cached by (role, provider, backend url, model, think, can_think)."""
        s = self.settings
        if model_name is not None:
            s = replace(s, **{f"{role_name}_model": model_name})
        provider, model, think = role(s, role_name)
        key = (role_name, provider, base, model, think, can_think)
        with self._lock:
            hit = self._role_models.get(role_name)
            if hit is not None and hit[0] == key:
                return hit[1]
            m = build_model(s, role_name, base, can_think)
            self._role_models[role_name] = (key, m)
            return m

    def _header(self, role_name: str, can_think: bool) -> str:
        provider, model, think = role(self.settings, role_name)
        head = role_name.capitalize()
        if provider in CLOUD_IDS:
            return f"{head} · {CLOUD_PROVIDERS[provider].label} · {model}"
        return f"{head} · {model} · thinking {'on' if think and can_think else 'off'}"

    def _prepare(self, role_name: str) -> tuple[Model, str]:
        """(model, answer header) for a role, with its model loaded. Raises EngineError / CloudError /
        ModelError / requests errors; ask() turns them into one error event."""
        return self._prepare_model(role_name)

    def _prepare_model(self, role_name: str, model_name: str | None = None) -> tuple[Model, str]:
        s = self.settings
        provider, model, think = role(s, role_name)
        if model_name is not None:
            model = model_name
        if provider in CLOUD_IDS:
            if not cloud_key(provider):
                raise CloudError(f"No {CLOUD_PROVIDERS[provider].label} API key set. Add an API key in Settings.")
            if self._injected.get(role_name) is not None:
                return self._injected[role_name], self._header(role_name, False)
            return self._model_for(role_name, None, False), self._header(role_name, False)
        if self._injected.get(role_name) is not None:
            return self._injected[role_name], self._header(role_name, False)
        # Never build a local model without a reachable backend: LiteLLM would fall back to the
        # user's own Ollama on port 11434.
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
            chat = self._model_for(used, base, used_think, ens.model)
            return chat, (f"{role_name.capitalize()} model isn't loaded; answered with {used.capitalize()} "
                          f"({ens.model}), thinking {'on' if o_think and used_think else 'off'}.")
        return self._model_for(role_name, base, can_think), self._header(role_name, can_think)

    def ask(self, question: str, session: ChatSession, mode: str = "auto", structured: bool = False) -> Iterator[Event]:
        if not self.library.page_counts():
            yield Event("error", EMPTY_LIBRARY_TEXT)
            return
        if structured and self.settings.check_mode == "consensus":
            yield from self._ask_consensus(question, session, mode)
            return
        role_name = route(question, mode)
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
        try:
            if session.agent is None or session.structured != structured:
                session.agent = build_agent(self.library, model, structured)
                session.structured = structured
            elif session.model is not model:
                session.agent.model = model  # keeps the conversation memory
            session.model = model
            answer = None
            read: set[tuple[str, int]] = set()
            counts = self.library.page_counts()
            for item in session.agent.run(question, stream=True, reset=False):
                if isinstance(item, ToolCall):
                    text = self._step_text(item)
                    if text:
                        yield Event("step", text)
                    args = item.arguments if isinstance(item.arguments, dict) else {}
                    if item.name == "read_page":
                        ref = _page_ref(args, counts)
                        if ref:
                            read.add((ref["file"], ref["page"]))
                elif isinstance(item, FinalAnswerStep):
                    answer = item.output
            if answer is None:
                raise RuntimeError("the model gave no answer")
            if structured:
                data = parse_answer(answer, counts, read)
                yield Event("answer", data["intro"] or data["title"], [], header, data)
                return
            answer = str(answer)
            yield Event("answer", answer, self._pages_for(answer), header)
        except Exception as e:
            yield Event("error", self._answer_error(role_name, e))

    def _run_agent_turn(self, model: Model, question: str, header: str, yield_steps: bool) -> Iterator[Event]:
        """One agent turn on its own (fresh) agent. Yields step events when `yield_steps` (the lead model),
        and ends with a single answer event carrying the parsed dict in `data`."""
        counts = self.library.page_counts()
        read: set[tuple[str, int]] = set()
        agent = build_agent(self.library, model, structured=True)
        answer = None
        for item in agent.run(question, stream=True, reset=False):
            if isinstance(item, ToolCall):
                if yield_steps:
                    text = self._step_text(item)
                    if text:
                        yield Event("step", text)
                args = item.arguments if isinstance(item.arguments, dict) else {}
                if item.name == "read_page":
                    ref = _page_ref(args, counts)
                    if ref:
                        read.add((ref["file"], ref["page"]))
            elif isinstance(item, FinalAnswerStep):
                answer = item.output
        if answer is None:
            raise RuntimeError("the model gave no answer")
        data = parse_answer(answer, counts, read)
        yield Event("answer", data["intro"] or data["title"], [], header, data)

    def _check_model(self) -> tuple[Model, str]:
        """The consensus partner model (roadmap Stage 9): a second, different local model, or the injected
        test seam."""
        if self._injected.get("check") is not None:
            return self._injected["check"], "Check · scripted"
        model, _ = self._prepare_model("thorough", self.settings.check_model)
        return model, f"Check · {self.settings.check_model}"

    def _ask_consensus(self, question: str, session: ChatSession, mode: str) -> Iterator[Event]:
        role_name = route(question, mode)
        try:
            a_model, a_header = self._prepare(role_name)
            b_model, b_header = self._check_model()
        except (EngineError, CloudError, ModelError, requests.RequestException) as e:
            yield Event("error", str(e))
            return
        except Exception as e:
            yield Event("error", self._answer_error(role_name, e))
            return
        yield Event("step", f"Two-model consensus: {a_header} and {b_header}")
        try:
            a_data: dict | None = None
            b_data: dict | None = None
            for ev in self._run_agent_turn(a_model, question, a_header, yield_steps=True):
                if ev.kind == "step":
                    yield ev
                elif ev.kind == "answer":
                    a_data = ev.data
            for ev in self._run_agent_turn(b_model, question, b_header, yield_steps=False):
                if ev.kind == "answer":
                    b_data = ev.data
            if a_data is None or b_data is None:
                raise RuntimeError("a model gave no answer")
            merged = merge_answers(a_data, b_data, a_header, b_header)
            yield Event("answer", merged["intro"] or merged["title"], [], a_header, merged)
        except Exception as e:
            yield Event("error", self._answer_error(role_name, e))

    def _answer_error(self, role_name: str, e: BaseException) -> str:
        """One line for a failed answer; a cloud role whose key was rejected says what to do about it."""
        provider = role(self.settings, role_name)[0]
        if provider in CLOUD_IDS and is_auth_error(e):
            return cloud_key_rejected_text(provider)
        return f"Couldn't get an answer from the model: {_one_line(e)}. Check Settings → Test connection."

    @staticmethod
    def _step_text(call: "ToolCall") -> str | None:
        args = call.arguments if isinstance(call.arguments, dict) else {}
        if call.name == "search_manuals":
            return f'searched "{args.get("query", "")}"'
        if call.name == "read_page":
            return f'read {args.get("file", "")} p.{args.get("page", "")}'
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


def _stats_text(core: Core) -> str:
    s = core.library_stats()
    if not s["files"]:
        return "No manuals indexed yet."
    last = f" · last indexed {s['last_indexed'][:16].replace('T', ' ')} UTC" if s["last_indexed"] else ""
    n = s["files"]
    return f"{n} manual{'' if n == 1 else 's'} · {s['pages']} pages · {s['chunks']} chunks · {s['ocr_pages']} OCR pages{last}"


def _report_text(r: IndexReport) -> str:
    out = [f"Added {len(r.added)}, updated {len(r.updated)}, removed {len(r.removed)}, skipped {len(r.skipped)}."]
    out += [f"+ {f}" for f in r.added] + [f"~ {f}" for f in r.updated] + [f"- {f}" for f in r.removed]
    out += [f"skipped {f}: {why}" for f, why in r.skipped]
    if r.no_text_pages:
        out.append(f"{len(r.no_text_pages)} pages had no readable text (blank or unreadable scans).")
    return "\n".join(out)


def _progress_text(name: str, done: int, total: int, page: int | None = None, pages: int | None = None) -> str:
    """After a file: "Indexing a.pdf (1/2)". While one is read: "Indexing b.pdf — page 3/40 (2/2 files)"."""
    if page is None:
        return f"Indexing {name} ({done}/{total})"
    return f"Indexing {name} — page {page}/{pages} ({done + 1}/{total} files)"


class IndexJob:
    """A background index run (at startup). The UI polls text/log. first_run: the library was empty."""

    def __init__(self, core: Core):
        self.core = core
        self.text = ""
        self.log = ""
        self.first_run = False
        self._thread: threading.Thread | None = None
        self._finished_unseen = False

    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def take_finished(self) -> bool:
        was, self._finished_unseen = self._finished_unseen, False
        return was

    def start(self, folder: str, first_run: bool = True) -> None:
        if self.active():
            return
        self.first_run = first_run
        self.text, self.log = "Indexing…", ""
        self._thread = threading.Thread(target=self._run, args=(folder,), name="first-index", daemon=True)
        self._thread.start()

    def _run(self, folder: str) -> None:
        try:
            def on_progress(name: str, done: int, total: int, page: int | None = None,
                            pages: int | None = None) -> None:
                self.text = _progress_text(name, done, total, page, pages)

            report = self.core.index_folder(folder, on_progress)
            self.text, self.log = "Done.", _report_text(report)
        except Exception as e:
            self.text = f"Indexing failed: {_one_line(e)}"
        finally:
            self._finished_unseen = True


EXPERIMENTAL = " (experimental)"


def _plain_model_name(name: str) -> str:
    """A table cell back to the real model name (drops the experimental suffix)."""
    name = (name or "").strip()
    return name[:-len(EXPERIMENTAL)] if name.endswith(EXPERIMENTAL) else name


def use_model(core: Core, name: str, role_name: str) -> str:
    """Point one role (thorough | quick) at an installed local model."""
    name = _plain_model_name(name)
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


def load_times_md(core: Core) -> str:
    """Each role's last load time, then the current fit / load notices (as in the Chat banner)."""
    times = dict(core.load_times)  # a copy: an ask may record a load time while we read
    lines = [f"{r.capitalize()}: {times[r]:.1f} s" for r in ROLES if r in times]
    if not lines:
        lines = ["Load times show here once the role models have loaded."]
    notes = [n for n in core.load_notices if not n.startswith(SLOW_NOTICE_PREFIX)]
    if core.get_settings().swapping and times and max(times.values()) > SLOW_LOAD_S:
        notes.append(slow_load_notice(max(times.values())))
    return "\n\n".join(lines + [f"ℹ {n}" for n in notes])


class PullManager:
    """One background model pull at a time, cancellable; the UI polls its fields."""

    def __init__(self, core: Core):
        self.core = core
        self.cancel = threading.Event()
        self.name = ""
        self.done = self.total = 0
        self.status = ""
        self.message = ""
        self._thread: threading.Thread | None = None
        self._finished_unseen = False

    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def percent(self) -> int:
        return min(100, int(self.done * 100 / self.total)) if self.total else 0

    def take_finished(self) -> bool:
        """True once after a pull ends, so the UI refreshes the installed table exactly then."""
        was, self._finished_unseen = self._finished_unseen, False
        return was

    def start(self, name: str) -> str:
        """Begin pulling `name`. Returns an error text, or "" when the pull is running."""
        name = (name or "").strip()
        if self.active():
            return f"Already pulling {self.name}."
        if not name:
            return "Type or pick a model name first."
        try:
            models = self.core.models()
        except EngineError as e:
            self.message = str(e)
            return self.message
        self.cancel = threading.Event()
        self.name, self.done, self.total, self.status, self.message = name, 0, 0, "starting…", ""
        self._thread = threading.Thread(target=self._run, args=(models, name, self.cancel), daemon=True)
        self._thread.start()
        return ""

    def _run(self, models: "Models", name: str, cancel: threading.Event) -> None:
        try:
            cancelled = False
            for p in models.pull(name, cancel):
                self.status, self.done, self.total = p.status, p.completed, p.total
                cancelled = p.status == "cancelled"
            if cancelled:
                self.message = f"Cancelled pulling {name}."
            else:
                self.message = f"Pulled {name}."
                try:
                    if "tools" not in models.capabilities(name):
                        self.message += f" {NO_TOOLS_WARNING}"
                except requests.RequestException:
                    pass  # capabilities unknown: don't alarm the user
                self.core.model_pulled(name)  # preloads the roles once none is missing
        except (ModelError, EngineError) as e:
            self.message = f"Pull failed: {_one_line(e)}"
        except Exception as e:
            self.message = f"Pull failed: {_one_line(e)}"
        finally:
            self._finished_unseen = True

    def progress_html(self) -> str:
        if not self.name:
            return ""
        pct = self.percent() if self.active() else (100 if self.total and self.done >= self.total else self.percent())
        return (f"<div><b>{self.name}</b> · {self.status} · {pct}%"
                f"<progress value='{pct}' max='100' style='width:100%'></progress></div>")


# ===== SERVER =====
# The HTML UI (ui/index.html, app.css, app.js) talks to Core through this small local HTTP API.
# Bound to 127.0.0.1 only; every /api/ call must carry the per-run token (header or ?t=).

import mimetypes  # noqa: E402
import secrets  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

UI_FILES = {"index.html", "app.css", "app.js", "icons.svg"}
TOKEN_HEADER = "X-SmolAgent-Token"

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
     "desc": "Smaller 27B for a single 3090 or 4090.",
     "thorough": _Q4, "quick": _Q4, "ctx": 32768, "kv": "f16", "swap": False, "gpus": "One card"},
    {"id": "xchk", "name": "Dual model consensus, two GPUs", "consensus": True, "need_gb": 40,
     "desc": "Two different models, one per card. Both research and answer, then debate any difference "
             "until they agree.",
     "thorough": _Q4, "quick": _Q4, "partner": "inkling-2-mini", "ctx": 32768, "kv": "f16", "swap": False,
     "gpus": "Qwen 27B Q4 (18 GB) on card 1, Inkling (16 GB) on card 2"},
]

def _settable() -> dict[str, type]:
    out: dict[str, type] = {}
    for f in fields(Settings):
        if f.name in ("config_version", "gpus_known", "roles_set"):
            continue
        default = getattr(Settings(), f.name)
        out[f.name] = type(default) if default is not None else list
    return out


WEB_CACHE_DAYS = 30
WEB_UA = "SmolAgent/0.3"


class WebSearch:
    """Web extras (roadmap Stage 11): DuckDuckGo by default, cached per query for 30 days. Never touches
    the network in tests (a runner seam); both switches off means the UI never calls it."""

    def __init__(self, run: Callable | None = None):
        self._run = run or requests.get

    @staticmethod
    def _cache_file(query: str) -> Path:
        return data_dir() / "web_cache" / f"{hashlib.sha256(query.encode()).hexdigest()[:16]}.json"

    def search(self, query: str, n: int = 5) -> list[dict]:
        """[{title, url, snippet}] from DuckDuckGo's HTML endpoint, cached for WEB_CACHE_DAYS days."""
        cache = self._cache_file(query)
        if cache.exists():
            try:
                saved = json.loads(cache.read_text("utf-8"))
                if time.time() - saved.get("at", 0) < WEB_CACHE_DAYS * 86400:
                    return saved.get("results", [])[:n]
            except (OSError, json.JSONDecodeError):
                pass
        results = self._ddg(query)
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            cache.write_text(json.dumps({"at": time.time(), "results": results}), "utf-8")
        except OSError:
            pass
        return results[:n]

    def fetch(self, url: str) -> str:
        """Page text, capped at 300 KB and 10 s. Returns '' on any error, a non-http(s) scheme, or when the
        content type isn't text. The scheme guard blocks file:// and other SSRF-friendly schemes."""
        if not url.lower().startswith(("http://", "https://")):
            return ""
        try:
            r = self._run(url, timeout=10, headers={"User-Agent": WEB_UA})
            ctype = (r.headers.get("Content-Type") or "").lower()
            if r.status_code != 200 or ("text" not in ctype and "html" not in ctype):
                return ""
            return (r.text or "")[:300 * 1024]
        except requests.RequestException:
            return ""

    def _ddg(self, query: str) -> list[dict]:
        import html as _html
        import re as _re

        try:
            r = self._run("https://html.duckduckgo.com/html/",
                          params={"q": query}, timeout=10, headers={"User-Agent": WEB_UA})
            text = r.text or ""
        except requests.RequestException:
            return []
        out: list[dict] = []
        # DDG result anchors: <a class="result__a" href="...">title</a> then a snippet in the next block.
        anchors = _re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', text, _re.S)
        snippets = _re.findall(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', text, _re.S)
        for i, (href, title) in enumerate(anchors):
            t = _html.unescape(_re.sub(r"<[^>]+>", "", title)).strip()
            s = _html.unescape(_re.sub(r"<[^>]+>", "", snippets[i])).strip() if i < len(snippets) else ""
            if t and href.startswith("http"):
                out.append({"title": t, "url": href, "snippet": s})
        return out


def apply_html_preset(s: Settings, preset_id: str) -> Settings:
    """Apply one of the five v0.3 preset cards (roadmap Stage 8): roles, context, KV cache, swapping and
    check mode together. Unknown ids are a no-op (returns a copy unchanged)."""
    p = next((x for x in HTML_PRESETS if x["id"] == preset_id), None)
    if p is None:
        return replace(s)
    return replace(s,
                   thorough_provider="local", thorough_model=p["thorough"], thorough_think=True,
                   quick_provider="local", quick_model=p["quick"], quick_think=False,
                   check_mode="consensus" if p.get("consensus") else "off",
                   check_model=p.get("partner", "inkling-2-mini"),
                   num_ctx=p.get("ctx", 32768), kv_cache=p.get("kv", "f16"),
                   swapping=bool(p.get("swap")), preset=preset_id, roles_set=True)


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
        "keys": {p: bool(cloud_key(p)) for p in CLOUD_IDS},
    }
    if with_status:
        st = core.status()
        out["status"] = {"ok": st.ok, "text": st.text}
    return out


def apply_settings_patch(s: Settings, patch: dict) -> Settings:
    """Validated partial update. Raises ValueError for unknown keys or wrong types."""
    allowed = _settable()
    changes = {}
    for k, v in patch.items():
        if k not in allowed:
            raise ValueError(f"unknown setting: {k}")
        want = allowed[k]
        if want is bool and not isinstance(v, bool):
            raise ValueError(f"{k} must be true or false")
        if want is int and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError(f"{k} must be a whole number")
        if want is str and not isinstance(v, str):
            raise ValueError(f"{k} must be text")
        if want is list and v is not None and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            raise ValueError(f"{k} must be a list of names")
        changes[k] = v
    return replace(s, **changes)


class ChatRun:
    """One chat on the server: its agent session, the stored messages and the events of the current turn."""

    def __init__(self, chat_id: str):
        self.id = chat_id
        self.session = ChatSession()
        self.messages: list[dict] = []
        self.events: list[dict] = []  # events of the current turn, numbered from 0
        self.busy = False
        self.cond = threading.Condition()

    def push(self, ev: dict) -> None:
        with self.cond:
            ev["i"] = len(self.events)
            self.events.append(ev)
            self.cond.notify_all()


class Chats:
    """Chats kept in memory and saved to data_dir()/chats/<id>.json after every answer."""

    def __init__(self, core: "Core"):
        self.core = core
        self.dir = data_dir() / "chats"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runs: dict[str, ChatRun] = {}
        self.lock = threading.Lock()

    def get(self, chat_id: str | None) -> ChatRun:
        with self.lock:
            if chat_id and chat_id in self.runs:
                return self.runs[chat_id]
            if chat_id and re.fullmatch(r"[0-9a-f]{12}", chat_id) and (self.dir / f"{chat_id}.json").exists():
                run = ChatRun(chat_id)
                try:
                    run.messages = json.loads((self.dir / f"{chat_id}.json").read_text("utf-8")).get("messages", [])
                except (OSError, json.JSONDecodeError):
                    run.messages = []
            else:
                run = ChatRun(secrets.token_hex(6))
            self.runs[run.id] = run
            return run

    def latest(self) -> str | None:
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return files[0].stem if files else None

    def save(self, run: ChatRun) -> None:
        tmp = self.dir / f"{run.id}.json.tmp"
        tmp.write_text(json.dumps({"id": run.id, "messages": run.messages}), "utf-8")
        os.replace(tmp, self.dir / f"{run.id}.json")

    def upload(self, run: ChatRun, name: str, data: bytes, kind: str) -> dict:
        """Store one attachment under data_dir()/uploads/<chat>/ and return its metadata (roadmap Stage 10)."""
        folder = data_dir() / "uploads" / run.id
        folder.mkdir(parents=True, exist_ok=True)
        if kind == "pdf":
            ext = ".pdf"  # whitelist: kind decides the extension, never the user's filename
        else:
            ext = Path(name).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                ext = ".png"
        ident = secrets.token_hex(8) + ext
        (folder / ident).write_bytes(data)
        return {"id": ident, "name": name, "kind": kind, "url": f"/api/upload/{run.id}/{ident}"}

    def ask(self, run: ChatRun, question: str, mode: str, refs: list | None = None, attachments: list | None = None) -> None:
        """Start a turn on a worker thread. Caller has checked run.busy."""
        with run.cond:
            run.busy = True
            run.events = []
        prompt = question
        refs = refs or []
        attachments = attachments or []
        if refs:
            labels = []
            for r in refs[:8]:
                kind = r.get("kind") if isinstance(r, dict) else None
                label = str((r or {}).get("label") or "").strip()
                if kind == "step":
                    labels.append(label or "a step in the previous answer")  # label already says "Step N · …"
                elif kind == "page":
                    labels.append(f"the point {label}" if label else "a point on a manual page")
                elif kind == "text":
                    labels.append(label or "text in the previous answer")
                elif label:
                    labels.append(label)
            if labels:
                prompt = (f"The user pointed at {', '.join(labels)} and asked: {question}")
        if attachments:
            files = [a.get("name") for a in attachments if isinstance(a, dict) and a.get("name")]
            if files:
                prompt = (f"{prompt}\n\nAttached by the user: {', '.join(files)}. "
                          "Use the attachment together with the manuals to answer.")
        run.messages.append({"who": "me", "text": question, "refs": refs, "attachments": attachments})
        started = time.monotonic()

        def work() -> None:
            searched: list[str] = []
            try:
                for ev in self.core.ask(prompt, run.session, mode, structured=True):
                    if ev.kind == "step":
                        if ev.text.startswith("searched "):
                            searched.append(ev.text[len("searched "):].strip('"'))
                        run.push({"kind": "step", "text": ev.text})
                    elif ev.kind == "answer":
                        msg = {"who": "bot", "header": ev.header, "data": ev.data,
                               "secs": round(time.monotonic() - started), "searched": searched}
                        run.messages.append(msg)
                        run.push({"kind": "answer", **msg})
                    else:
                        run.messages.append({"who": "error", "text": ev.text})
                        run.push({"kind": "error", "text": ev.text})
            except Exception as e:  # never leave the UI waiting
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


class Server:
    """Serves ui/ and the JSON API on 127.0.0.1. start() returns the URL to open (it carries the token)."""

    def __init__(self, core: "Core", ui_dir: Path, port: int = 0):
        self.core, self.ui_dir, self.port = core, Path(ui_dir), port
        self.token = secrets.token_urlsafe(32)
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.chats = Chats(core)
        self.web = WebSearch()
        self.open_window: Callable[[str, str], None] | None = None  # set by main(): opens a pywebview window
        self.pick_folder: Callable[[], str | None] | None = None  # set by main(): pywebview folder dialog
        self._reindex_lock = threading.Lock()

    def start(self) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # quiet: the UI shows errors itself
                pass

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

            @staticmethod
            def _multipart_file(raw: bytes, content_type: str) -> tuple[str, bytes | None, str]:
                """(name, data, kind) from a multipart/form-data body; kind is 'image' or 'pdf'. data None
                when no file part is found. Standard-library only (email parser), no new dependency."""
                import email
                import email.policy

                m = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type)
                if not m:
                    return "", None, ""
                boundary = (m.group(1) or m.group(2)).strip().encode()
                raw = raw or b""
                delim = b"--" + boundary
                for chunk in raw.split(delim):
                    if not chunk.strip(b"\r\n") or chunk.strip(b"\r\n") == b"--":
                        continue
                    part = chunk.split(b"\r\n\r\n", 1)
                    if len(part) != 2:
                        continue
                    head, data = part[0], part[1]
                    head = head.decode("latin-1", "replace")
                    name = (re.search(r'filename="([^"]*)"', head) or [None, "file"])[1] or "file"
                    ctype = (re.search(r'Content-Type:\s*([^\r\n;]+)', head, re.I) or [None, ""])[1] or ""
                    kind = "pdf" if "pdf" in ctype.lower() or name.lower().endswith(".pdf") else "image"
                    return name, data.rstrip(b"\r\n"), kind
                return "", None, ""

            def do_GET(self):  # noqa: N802
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path.startswith("/api/"):
                    if not self._authorised(q):
                        return self._json({"error": "forbidden"}, 403)
                    if url.path == "/api/state":
                        return self._json(state_dict(server.core))
                    if url.path == "/api/library":
                        stats = server.core.library_stats()
                        return self._json({"stats": stats, "manuals": server.core.library.page_counts(),
                                           "folder": server.core.get_settings().pdf_folder})
                    if url.path == "/api/gpu":
                        return self._json({"gpus": server.core.gpu_telemetry()})
                    if url.path.startswith("/api/upload/"):
                        return self._upload(url.path[len("/api/upload/"):])
                    if url.path.startswith("/api/page/"):
                        return self._page(url.path[len("/api/page/"):], q)
                    if url.path == "/api/figure-for":
                        f = (q.get("file") or [""])[0]
                        part = (q.get("part") or [""])[0][:120]
                        near = (q.get("near") or [""])[0]
                        try:
                            got = find_figure(server.core.library, f, part, int(near) if near.isdigit() else None)
                        except Exception as e:
                            return self._json({"error": _one_line(e)}, 500)
                        return self._json({"found": got})
                    if url.path == "/api/events":
                        return self._events(q)
                    if url.path == "/api/chat":
                        cid = (q.get("id") or [""])[0] or server.chats.latest()
                        if not cid:
                            return self._json({"id": None, "messages": [], "busy": False})
                        run = server.chats.get(cid)
                        return self._json({"id": run.id, "messages": run.messages, "busy": run.busy})
                    if url.path == "/api/library/index":
                        return self._reindex(q)
                    if url.path == "/api/web/search":
                        s = server.core.get_settings()
                        if not (s.web_tips or s.web_exp):  # both off: never go online
                            return self._json({"results": [], "off": True})
                        query = (q.get("q") or [""])[0][:200]
                        if not query:
                            return self._json({"results": [], "off": True})
                        n = int((q.get("n") or ["5"])[0]) if (q.get("n") or ["5"])[0].isdigit() else 5
                        try:
                            return self._json({"results": server.web.search(query, min(n, 8)), "off": False})
                        except Exception as e:
                            return self._json({"results": [], "off": False, "error": _one_line(e)})
                    return self._json({"error": "not found"}, 404)
                name = "index.html" if url.path in ("/", "/index.html") else url.path.lstrip("/")
                if name.startswith("ui/"):
                    name = name[3:]
                if name not in UI_FILES:
                    return self._send(404, b"not found", "text/plain")
                path = server.ui_dir / name
                if not path.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                self._send(200, path.read_bytes(), ctype)

            def _page(self, rest: str, q: dict) -> None:
                from urllib.parse import unquote

                parts = rest.split("/")
                want_meta = parts[-1] == "meta"
                if want_meta:
                    parts = parts[:-1]
                if len(parts) != 2:
                    return self._json({"error": "use /api/page/<file>/<page>[/meta]"}, 404)
                file, num = unquote(parts[0]), parts[1].removesuffix(".jpg")
                counts = server.core.library.page_counts()
                if file not in counts or not num.isdigit() or not 1 <= int(num) <= counts[file]:
                    return self._json({"error": "no such page"}, 404)
                page = int(num)
                try:
                    if want_meta:
                        return self._json(page_meta(server.core.library, file, page, ocr_boxes=ocr_boxes))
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

            def _upload(self, rest: str) -> None:
                """Serve one uploaded attachment: /api/upload/<chat>/<id>. Rejects anything that isn't two
                path-safe segments."""
                parts = rest.split("/")
                if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{12}", parts[0]) or \
                        not re.fullmatch(r"[0-9a-f]{16}\.(png|jpg|jpeg|webp|gif|pdf)", parts[1]):
                    return self._json({"error": "not found"}, 404)
                path = data_dir() / "uploads" / parts[0] / parts[1]
                if not path.is_file():
                    return self._json({"error": "not found"}, 404)
                ctype = "application/pdf" if path.suffix == ".pdf" else mimetypes.guess_type(path.name)[0] or "image/png"
                self._send(200, path.read_bytes(), ctype)

            def _reindex(self, q: dict) -> None:
                """Re-index the saved PDF folder over SSE (roadmap Stage 13). One run at a time."""
                with server._reindex_lock:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def send(kind: str, data: dict) -> None:
                        try:
                            self.wfile.write(f"data: {json.dumps({'kind': kind, **data})}\n\n".encode())
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass

                    try:
                        folder = server.core.get_settings().pdf_folder
                        if not folder or not Path(folder).is_dir():
                            send("error", {"text": "Pick a PDF folder first (Library → Change folder)."})
                            return None
                        send("step", {"text": "Indexing…"})

                        def progress(name: str, done: int, total: int, page: int | None = None,
                                      pages: int | None = None) -> None:
                            send("progress", {"text": _progress_text(name, done, total, page, pages)})

                        report = server.core.index_folder(folder, progress)
                        send("done", {"text": "Done.", "summary": _report_text(report)})
                    except Exception as e:
                        send("error", {"text": f"Indexing failed: {_one_line(e)}"})
                    return None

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
                if url.path == "/api/upload":
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    name, data, kind = self._multipart_file(raw, self.headers.get("Content-Type") or "")
                    if data is None:
                        return self._json({"error": "expected a file"}, 400)
                    if len(data) > 25 * 1024 * 1024:
                        return self._json({"error": "file too large (25 MB max)"}, 413)
                    chat = (parse_qs(url.query).get("chat") or [None])[0]
                    run = server.chats.get(chat)
                    return self._json({"attachment": server.chats.upload(run, name, data, kind), "chat": run.id})
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                except (ValueError, json.JSONDecodeError):
                    return self._json({"error": "bad json"}, 400)
                if url.path == "/api/ask":
                    question = str(body.get("question") or "").strip() if isinstance(body, dict) else ""
                    mode = body.get("mode") if isinstance(body, dict) else None
                    if not question:
                        return self._json({"error": "empty question"}, 400)
                    if mode not in ("auto", "quick", "thorough"):
                        mode = "auto"
                    refs = body.get("refs") if isinstance(body, dict) else None
                    attachments = body.get("attachments") if isinstance(body, dict) else None
                    run = server.chats.get(body.get("chat"))
                    with run.cond:
                        if run.busy:
                            return self._json({"error": "still answering the last question"}, 409)
                    server.chats.ask(run, question[:4000], mode, refs, attachments)
                    return self._json({"chat": run.id})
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
                    return self._json({"chat": server.chats.get(None).id})
                if url.path == "/api/pick-folder":
                    if server.pick_folder is None:
                        return self._json({"folder": None})
                    folder = server.pick_folder()
                    if folder:
                        s = server.core.get_settings()
                        s.pdf_folder = folder
                        server.core.set_settings(s)
                    return self._json({"folder": folder})
                if url.path == "/api/settings":
                    if not isinstance(body, dict):
                        return self._json({"error": "expected an object"}, 400)
                    try:
                        new = apply_settings_patch(server.core.get_settings(), body)
                    except (ValueError, TypeError) as e:
                        return self._json({"error": str(e)}, 400)
                    server.core.set_settings(new)
                    return self._json(state_dict(server.core, with_status=False))
                if url.path == "/api/preset":
                    pid = body.get("id") if isinstance(body, dict) else None
                    if pid not in {p["id"] for p in HTML_PRESETS}:
                        return self._json({"error": "unknown preset"}, 400)
                    server.core.set_settings(apply_html_preset(server.core.get_settings(), pid))
                    return self._json(state_dict(server.core, with_status=False))
                return self._json({"error": "not found"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="smolagent-http", daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    def stop(self) -> None:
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
    return p.parse_args(argv)


def _ensure_std_streams() -> None:
    """A windowed exe has no stdout/stderr: send both to data_dir()/logs/app.log."""
    global _std_log
    if sys.stdout is not None and sys.stderr is not None:
        return
    logs = data_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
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


def _agent_roundtrip(library: "Library") -> None:
    """Selftest step: one full agent turn the way Core.ask runs it (build_model → build_agent →
    agent.run(stream=True)) against a fake Ollama on 127.0.0.1 (no network). The fake asks for a
    search_manuals call, then a final_answer. It catches a frozen build that lacks litellm,
    smolagents' prompt templates, or any other lazily loaded piece of the chat path."""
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
            if path == "/api/chat":  # tool calls in Ollama's own shape: first search, then answer
                if not chats:
                    call = {"name": "search_manuals", "arguments": {"query": "remove brake caliper"}}
                else:
                    call = {"name": "final_answer", "arguments": {"answer": SELFTEST_FAKE_ANSWER}}
                chats.append(call["name"])
                self._send({"model": "selftest", "created_at": "2026-01-01T00:00:00Z",
                            "message": {"role": "assistant", "content": "", "tool_calls": [{"function": call}]},
                            "done": True, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})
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
    saved = {k: os.environ.get(k) for k in ("OLLAMA_API_BASE", "NO_PROXY", "no_proxy")}
    try:
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"  # never route the loopback via a proxy
        url = f"http://127.0.0.1:{server.server_address[1]}"
        model = build_model(Settings(provider="ollama", ollama_url=url, thorough_model="selftest"), "thorough")
        agent = build_agent(library, model)
        searched, answer = False, None
        for item in agent.run(ENGINE_SELFTEST_QUESTION, stream=True):
            if isinstance(item, ToolCall) and item.name == "search_manuals":
                searched = True
            elif isinstance(item, FinalAnswerStep):
                answer = item.output
        observed = " ".join(  # only the search step's output: the final answer also cites the page
            getattr(s, "observations", None) or "" for s in agent.memory.steps
            if any(tc.name == "search_manuals" for tc in (getattr(s, "tool_calls", None) or [])))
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


def _import_failure(e: BaseException) -> str | None:
    """The import problem behind `e` (an ImportError, or LiteLLM's wrapped "No module named ..."), else None."""
    for x in _exc_chain(e):
        if isinstance(x, ImportError) or "No module named" in str(x):
            return f"{type(x).__name__}: {_one_line(x)}"
    return None


def _cloud_imports_check() -> None:
    """Selftest step: one LiteLLM completion per cloud provider through build_model's cloud path, aimed at
    a closed loopback port (no network, no real key). Each must fail with a connection / API error; an
    import error means the frozen build lacks a lazily imported piece of that provider's code."""
    import litellm
    from smolagents import ChatMessage

    saved = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
    quiet = litellm.suppress_debug_info
    try:
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"  # never route the loopback via a proxy
        litellm.suppress_debug_info = True  # no "Give Feedback / Get Help" banner per expected failure
        for provider in CLOUD_IDS:
            model = _cloud_model(provider, "selftest", "sk-selftest", api_base=SELFTEST_UNREACHABLE, num_retries=0)
            try:
                model.generate([ChatMessage(role="user", content=[{"type": "text", "text": "ping"}])])
            except Exception as e:
                missing = _import_failure(e)
                assert missing is None, f"cloud-imports: the {provider} path can't import: {missing}"
            else:
                raise AssertionError(f"cloud-imports: {provider} answered from {SELFTEST_UNREACHABLE}")
    finally:
        litellm.suppress_debug_info = quiet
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
        finally:
            lib.close()  # before the temp dir is deleted (Windows can't delete open files)
    _log_result(log, "selftest step agent-roundtrip OK")
    _cloud_imports_check()
    _log_result(log, "selftest step cloud-imports OK")
    _server_roundtrip()
    _log_result(log, "selftest step server-roundtrip OK")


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


def check_engine_selftest(events: list[Event], page_counts: dict[str, int]) -> tuple[list[str], list[str]]:
    """Judge an --engine-selftest answer: (failures, warnings). Only mechanics fail (a tool really ran,
    the run ended in an answer). Answer quality only warns: a tiny model on a CPU runner words it
    unpredictably (ruling R13)."""
    failures: list[str] = []
    warnings: list[str] = []
    if not any(e.kind == "step" for e in events):
        failures.append("no tool was executed (no step events)")
    last = events[-1] if events else None
    if last is None or last.kind != "answer":
        failures.append(f"the run didn't end in an answer: {last.text if last else 'no events'}")
    else:
        if "caliper" not in last.text.lower():
            warnings.append("the answer doesn't mention the caliper")
        if not find_citations(last.text, page_counts):
            warnings.append("the answer cites no manual page")
    return failures, warnings


def _engine_selftest_body(model: str) -> None:
    real_logs = data_dir() / "logs"  # the real data dir, resolved before the temp home replaces it

    def step(msg: str) -> None:
        print(f"[engine-selftest] {msg}", flush=True)

    with _temp_home() as tmp:
        folder = tmp / "pdfs"
        folder.mkdir()
        make_sample_pdf(folder / "sample.pdf")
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
            step("indexing the sample PDF")
            core.index_folder(str(folder))
            step(f"asking: {ENGINE_SELFTEST_QUESTION}")
            events = list(core.ask(ENGINE_SELFTEST_QUESTION, core.new_session(), mode="thorough"))
            for e in events:
                step(f"{e.kind}: {e.text[:300]}")
            failures, warnings = check_engine_selftest(events, core.library.page_counts())
        finally:
            core.shutdown()
            try:  # the workflow's log step and upload read the real logs folder
                src = tmp / "home" / "logs" / "engine.log"
                if src.exists():
                    real_logs.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, real_logs / "engine.log")
            except OSError as e:
                step(f"couldn't copy engine.log: {e}")
        for w in warnings:
            step(f"WARNING: {w}")
            _log_result(real_logs / "selftest.log", f"engine-selftest WARNING: {w}")
        if core.engine.running():
            failures.append("the engine process is still running after shutdown")
        if failures:
            raise AssertionError("; ".join(failures))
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


def _background_startup(core: Core, job: IndexJob) -> None:
    """Thread A: install (if needed) then start the engine. Thread B: index the PDF folder. They run in
    parallel. Indexing runs at every startup: it is incremental (cheap once done) and so also resumes
    an interrupted first run. The UI opens on the Library tab only when the library was empty."""
    s = core.get_settings()

    def engine_job() -> None:
        try:
            core.install_engine()  # a no-op when the engine is installed
            if core.get_settings().provider != "engine":  # switched to External Ollama while downloading
                return
            core.start_engine()
            preload()
        except Exception as e:
            print(f"engine startup failed: {_one_line(e)}", file=sys.stderr)

    def preload() -> None:
        if not core.missing_role_models():  # never load (or pull) what isn't installed
            core.preload_roles()

    def ollama_job() -> None:
        try:
            preload()
        except Exception as e:
            print(f"model preload failed: {_one_line(e)}", file=sys.stderr)

    local_role = any(role(s, r)[0] not in CLOUD_IDS for r in ROLES)
    if s.provider == "engine" and local_role:  # all-cloud roles: no engine to install or start (R20)
        threading.Thread(target=engine_job, name="engine-startup", daemon=True).start()
    elif s.provider == "ollama":
        threading.Thread(target=ollama_job, name="role-preload", daemon=True).start()
    if s.pdf_folder and Path(s.pdf_folder).is_dir():
        job.start(s.pdf_folder, first_run=not core.library.page_counts())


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

    webview.create_window("SmolAgent", url, width=width, height=height, min_size=(1000, 640))
    webview.start()


def main(argv: list[str] | None = None) -> int:
    _ensure_std_streams()
    args = parse_args(argv)
    if args.selftest:
        return _run_selftest("selftest", _selftest_body)
    if args.gui_selftest:
        return _gui_selftest()
    if args.engine_selftest:
        return _run_selftest("engine-selftest", lambda: _engine_selftest_body(args.model))

    core = Core()
    job = IndexJob(core)
    server = Server(core, ui_dir())
    url = server.start()
    if not args.no_window:
        def _open_window(link: str, title: str) -> None:
            import webview

            webview.create_window(title, link, width=900, height=1100)

        server.open_window = _open_window

        def _pick_folder() -> str | None:
            import webview

            folder = webview.windows[0].create_file_dialog(webview.FOLDER_DIALOG)
            return folder[0] if folder else None

        server.pick_folder = _pick_folder
    _background_startup(core, job)
    try:
        _show(url, args.no_window, 1400, 900)
    finally:
        core.shutdown()
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

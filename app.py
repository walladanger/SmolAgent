"""SmolAgent: agentic search over car-repair PDFs (single-file app)."""
from __future__ import annotations

import io
import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Iterator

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


@dataclass
class Settings:
    pdf_folder: str = ""
    provider: str = "engine"  # engine | ollama | cloud
    engine_port: int = 11435
    engine_models_dir: str = ""  # "" means data_dir()/models
    engine_model: str = DEFAULT_ENGINE_MODEL
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = DEFAULT_ENGINE_MODEL
    num_ctx: int = 16384
    cloud_model: str = ""
    theme: str = "Soft"
    k: int = 8


def _config_path() -> Path:
    return data_dir() / "config.json"


def load_settings() -> Settings:
    """Missing keys get defaults; a missing or corrupt file gives all defaults."""
    try:
        raw = json.loads(_config_path().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config is not an object")
    except (OSError, ValueError):
        return Settings()
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in raw.items() if k in known})


def save_settings(s: Settings) -> None:
    _config_path().write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


# ===== INGEST =====

OCR_MIN_TEXT_CHARS = 50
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


def _norm(s: str) -> str:
    return "".join(s.upper().split())


def extract_pages(pdf_path: Path, rel_name: str, ocr: Callable[[bytes], list[str]] = ocr_png) -> Iterator[Page]:
    import pymupdf as fitz

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise IngestError(f"cannot open {rel_name}: {e}") from e
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise IngestError(f"{rel_name} is encrypted")
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            has_images = bool(page.get_images())
            diagram_text = ""
            if has_images or len(text) < OCR_MIN_TEXT_CHARS:
                png = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
                layer = _norm(text)
                lines = [ln for ln in ocr(png) if _norm(ln) and _norm(ln) not in layer]
                diagram_text = "\n".join(lines)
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

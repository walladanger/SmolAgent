# PyInstaller spec: onedir, windowed. Build from the repo root:  pyinstaller packaging/smolagent.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # SPECPATH = packaging/
WIN = sys.platform == "win32"

datas = []
for pkg in ("rapidocr_onnxruntime", "fastembed", "docx"):  # docx: the blank Word template
    datas += collect_data_files(pkg)
datas += [
    (str(ROOT / "packaging" / "models"), "models"),
    (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(ROOT / "ui"), "ui"),  # the HTML interface (v0.3): ui_dir() finds it under sys._MEIPASS
]

hiddenimports = []
for pkg in ("keyring.backends",):
    hiddenimports += collect_submodules(pkg)
hiddenimports += ["webview", "docx", "openpyxl", "segno"]  # docx, openpyxl: Settings → Logs exports (imported on use)
binaries = []
# sqlite_vec loads its vec0 extension (a DLL next to its __init__) with SQLite's load_extension: collect it.
# (Stage 2 removed smolagents and LiteLLM: the own loop's model calls go through app.py's own backends.)
for pkg in ("sqlite_vec", "vtracer"):  # vtracer: a compiled abi3 module (catalogue v2 figure traces)
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
# Strands (Stage 2 challenger loop, Settings → Agent loop): imported lazily by app._strands_kit(), so name its
# pieces. model_info.json is data; OpenTelemetry finds its context through entry points and Strands reads package
# versions, so their metadata goes in too. The selftest's strands-roundtrip step runs it in the frozen build.
datas += collect_data_files("strands")
for dist in ("strands-agents", "opentelemetry-api", "opentelemetry-sdk", "opentelemetry-instrumentation",
             "opentelemetry-instrumentation-threading", "ollama", "anthropic", "openai", "google-genai", "mcp"):
    try:
        datas += copy_metadata(dist)
    except Exception:  # noqa: BLE001 - a missing optional dist must not stop the build
        pass
hiddenimports += ["strands", "strands.agent.conversation_manager", "strands.hooks", "strands.tools.tools",
                  "strands.models.ollama", "strands.models.openai", "strands.models.anthropic", "strands.models.gemini",
                  "opentelemetry.context.contextvars_context", "ollama", "anthropic", "openai", "google.genai"]
hiddenimports += collect_submodules("opentelemetry.sdk")
if WIN:
    hiddenimports += ["webview.platforms.edgechromium", "webview.platforms.winforms", "clr"]
    for pkg in ("webview", "clr_loader", "pythonnet"):  # WebView2 loader + .NET interop DLLs, Python.Runtime.dll
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    # Docling (and torch/transformers under it) is left out of the installer build on purpose: it would add several
    # GB. The frozen app finds no docling and uses the legacy parser; Start SmolAgent.bat installs the full Docling.
    excludes=["tkinter", "torch", "torchvision", "transformers", "docling", "docling_core", "matplotlib.tests",
              "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SmolAgent",
    console=False,
    icon=str(ROOT / "packaging" / "icon.ico") if WIN else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="SmolAgent")

# PyInstaller spec: onedir, windowed. Build from the repo root:  pyinstaller packaging/smolagent.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # SPECPATH = packaging/
WIN = sys.platform == "win32"

datas = []
# smolagents: its prompt templates (smolagents/prompts/*.yaml, a data-only folder with no __init__.py) are
# loaded at agent creation via importlib.resources; static analysis can't see them.
for pkg in ("rapidocr_onnxruntime", "fastembed", "smolagents", "docx"):  # docx: the blank Word template
    datas += collect_data_files(pkg)
datas += [
    (str(ROOT / "packaging" / "models"), "models"),
    (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(ROOT / "ui"), "ui"),  # the HTML interface (v0.3): ui_dir() finds it under sys._MEIPASS
]

hiddenimports = []
for pkg in ("smolagents", "keyring.backends"):
    hiddenimports += collect_submodules(pkg)
hiddenimports += ["webview", "docx", "openpyxl"]  # docx, openpyxl: Settings → Logs exports (imported on use)
binaries = []
# litellm imports most of its submodules lazily/dynamically, and tiktoken finds its encodings through the
# tiktoken_ext namespace plugin; PyInstaller's static analysis sees neither, so collect them whole.
# (tokenizers and jinja2 are already picked up by PyInstaller's hooks/analysis: the frozen --selftest passes.)
# sqlite_vec loads its vec0 extension (a DLL next to its __init__) with SQLite's load_extension: collect it.
for pkg in ("litellm", "tiktoken", "tiktoken_ext", "sqlite_vec"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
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
    excludes=["tkinter", "torch", "matplotlib.tests", "pytest"],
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

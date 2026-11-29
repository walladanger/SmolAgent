# SmolAgent

Local desktop chat that agentically searches your car-repair PDFs (text and OCR'd diagrams) with Hugging Face smolagents. It runs its own headless Ollama engine, so nothing leaves your PC unless you pick a cloud provider.

## Install

The repo is private. Sign in to GitHub, open **Releases**, and download `SmolAgent-Setup-<version>.exe`.

1. Run the installer (no admin needed). Pick your PDF folder, or leave it blank and choose it in the app.
2. Windows SmartScreen may warn that the app is unrecognized (it is unsigned). Click **More info**, then **Run anyway**.
3. First launch downloads the engine (about 1.5 GB). Then click **Pull recommended model** (`qwen3:8b`). Models are never pulled without a click.

## Runs alongside normal Ollama

SmolAgent's engine listens on `127.0.0.1:11435` (fallback 11436-11460), never on 11434. A normal Ollama install is untouched. The engine shows up in Task Manager as `smolagent-engine.exe`.

## Data

Everything lives in `%LOCALAPPDATA%\SmolAgent` (index, engine, models, logs, config). Uninstalling the app leaves it in place; delete it by hand to remove everything. Override the location with the `SMOLAGENT_HOME` environment variable.

## Run from source

Python 3.12.

```
pip install -r requirements.txt
python app.py                 # opens the window
python app.py --no-window     # prints a local URL to open in a browser
python app.py --selftest      # index a sample PDF and check two searches
```

Tests: `pip install -r requirements-dev.txt` then `python -m pytest -q`.

## Build

GitHub Actions (`.github/workflows/build-windows.yml`) builds the installer on a tag push (`v*`) or manual run, and attaches it to the Release. Packaging files are in `packaging/`.

## Roadmap

- HTML window instead of the Gradio UI
- Hugging Face model search

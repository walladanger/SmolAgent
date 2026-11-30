# SmolAgent

Local desktop chat that agentically searches your car-repair PDFs (text and OCR'd diagrams) with Hugging Face smolagents. It runs its own headless Ollama engine, so nothing leaves your PC unless you pick a cloud provider for a role.

## Install

The repo is private. Sign in to GitHub, open **Releases**, and download `SmolAgent-Setup-<version>.exe`.

1. Run the installer (no admin needed). Pick your PDF folder, or leave it blank and choose it in the app.
2. Windows SmartScreen may warn that the app is unrecognized (it is unsigned). Click **More info**, then **Run anyway**.
3. First launch downloads the engine (about 1.5 GB). Then click **Pull role models** in Chat (or pull from Settings). Models are never pulled without a click.

## What's new in v0.2

- **GPU picker.** Tick which NVIDIA GPUs the engine may use, or choose CPU only.
- **Two roles, Thorough and Quick.** Each has its own provider, model and thinking switch. Chat routes each question automatically, or you pick Auto / Quick / Thorough.
- **Presets A, B, C** fill both roles in one click. Model swapping can be turned off for slow drives.
- **Cloud providers per role.** Anthropic, OpenAI and Google Gemini, one key each, kept in the system keyring.
- **Bigger context and KV cache choice.** Local context defaults to 32768 tokens; KV cache can be q8_0 to halve its memory.
- **Help on every Settings control.** A one-line hint, a hover tip and a full explanation behind the small info button.

## GPUs

Settings > GPUs lists each NVIDIA GPU found by `nvidia-smi` (name, memory in GB, PCIe link, and a screen mark if it drives a display). GPUs are detected when the engine starts, so on a first run the list appears once the engine download has finished and the engine has started. When both roles use a cloud provider the engine isn't started at all, and the list stays empty until a role is Local and the engine is started. Models run only on the ticked GPUs; unticked ones are hidden from the engine. **CPU only** ignores every GPU (much slower). By default all GPUs are used. With no NVIDIA GPU the engine runs on the CPU.

On the first run, the role models are chosen from the total GPU memory in use: 44 GB or more gets preset A, 22 GB or more gets `qwen3.8:27b-q4_K_M` for both roles, anything less (or CPU only) gets `qwen3:8b` for both.

## Thorough and Quick roles, presets, swapping

- **Thorough** answers diagnosis questions (why, intermittent, noise, fault codes such as `P0301`, and similar). **Quick** answers look-ups (torque, capacity, fuse, part number). In Chat, **Auto** picks one from the question; Quick or Thorough forces it.
- Thinking is on for Thorough and off for Quick by default. It applies to local models that support it.
- **Presets** (all local, Thorough thinking on, Quick off):
  - **A**: Thorough `qwen3.8:27b-q8_0`, Quick `qwen3:8b`. Both stay loaded. Needs about 44 GB of GPU memory or more.
  - **B**: Thorough `qwen3.8:27b-q8_0`, Quick `qwen3.8:27b-q4_K_M`. One loaded at a time; needs Model swapping.
  - **C**: `qwen3.8:27b-q8_0` for both roles. Never reloads.
- **Role models stay loaded** while SmolAgent runs (v0.1 unloaded a model after 10 idle minutes), so answers start without a reload. A model that stops being a role model is unloaded; on quit, the built-in engine stops and an external Ollama is asked to unload the models SmolAgent loaded.
- **Model swapping** unloads one role's model to load the other when both do not fit. Settings shows each role's load time, and says so when the two role models don't both fit or one runs partly on the CPU. If swapping is on and a load takes over 20 seconds, turn swapping off or move the models to an SSD.
- **Context** defaults to 32768 tokens (an old 16384 setting is upgraded once). Lower it if answers are slow on CPU.

## Cloud providers

Each role can use Local or a cloud provider: Anthropic (Claude), OpenAI or Google Gemini. Paste a key under Settings > Cloud and press **Test** to check it and list that provider's models. Keys live in the system keyring (Windows Credential Manager), never in the config file. A key saved by v0.1 is moved to its provider automatically. Cloud roles send your question and the manual pages found to that provider.

## Settings help

Every Settings control has three layers of help: a one-line hint under its label, a longer tip when you hover it, and a full explanation (what it does, when to change it, trade-offs, plus a note about this PC for GPUs, presets and context) in a side panel when you click its small info button.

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

# SmolAgent

Local desktop app that answers car-repair questions from your own PDF workshop manuals (text, tables, figures
and OCR'd diagrams, read with Docling) with its own agent loop and a knowledge-store database. It runs its own hidden Ollama engine, so nothing leaves your PC unless
you pick a cloud model for a role or turn on the web extras.

## Install

The repo is private. Sign in to GitHub, open **Releases**, and download `SmolAgent-Setup-<version>.exe`.

1. Run the installer (no admin needed). It asks for your PDF folder; you can leave it blank and choose it in
   the app.
2. Windows SmartScreen may warn that the app is unrecognized (it is unsigned). Click **More info**, then
   **Run anyway**.
3. The first launch opens **Set up SmolAgent**: cloud providers (optional) → models → engine → GPUs → download → your manuals
   folder. Already have GGUF models on this PC? Choose their folder on the Models step and nothing is downloaded.
   The engine (about 1.5 GB) and the models download with progress bars; then SmolAgent reads your PDFs once.
   You can run the wizard again from Settings.

## What's new in v0.3

- **A new interface** (replaces the v0.2 Gradio UI): a chat on the left, the manual page on the right.
- **Step cards with the manual's real diagrams.** Each step links to its page; the viewer opens zoomed on the
  step's figure and the instruction lines next to it. Zoom, pan, snap back, pop a figure out into its own
  window, or open the page in a new window.
- **Orange markup on the real figures.** The ring goes on the part: on the manual's black arrows for
  "-arrows-" steps, else on the part's legend number followed along its leader line, or wherever a loaded
  vision model finds it. Notes are built from the step. Approximate: for finding parts, never for measuring.
- **AI diagrams.** When a step's page has no drawing of its part, the closest real manual figure is shown,
  enlarged, with the manual's own legend (the matched item first). Never invented art.
- **Tools and fasteners** for the whole job and per step, **Expand** for the full instructions of a step.
- **Preset cards** (Large + small model, Swap models, Long context, One model one GPU, Dual model consensus)
  with a "Fits" badge for your ticked GPUs, and a Custom setup.
- **Two-model check.** Review (a second model checks every value against the cited page) or Consensus (both
  models research and answer, every difference is debated and only a quote from the manual page settles it).
- **Attachments and point-and-ask.** Attach a photo of a part (needs a vision model) or a spec sheet PDF
  (every value is checked against the manuals). Point at a step, a fastener row or a spot on a page and ask
  about it.
- **Web extras** (off by default): community tips and owner experiences under each expanded step, with links,
  clearly marked as not from the manual. DuckDuckGo, or Brave Search with your API key. Both off = SmolAgent
  never goes online.
- **Context meter** (real token counts from the engine; older turns are summarised at 85 %) and a live
  **GPU readout** (VRAM, load, temperature from `nvidia-smi`).
- **Library screen**: choose the folder, index with progress, open any manual.
- Fonts are bundled: the interface works fully offline.

## PDF parser: Docling and Granite-Docling 2B

SmolAgent reads manuals with [Docling](https://github.com/docling-project/docling), which keeps a manual's
structure: tables (stored as Markdown with their caption and section), figures with their captions, headings,
page numbers and the box on the page each piece came from. Answers can cite "the torque table on p.212" instead
of a run of flattened text. Everything runs on your PC; nothing is sent anywhere.

**Library → PDF parser** has four modes (setting `parser_mode` in `config.json`):

| Mode | Setting | What it does |
|---|---|---|
| Auto (recommended) | `auto` | Docling VLM 2B on a PC with an NVIDIA (CUDA) GPU, Docling Standard otherwise |
| Docling VLM 2B (GPU preferred) | `vlm_2b` | Granite-Docling-v2-2B reads each page image: the best tables and layout, but slow on CPU |
| Docling Standard (CPU-friendly) | `standard` | Layout model + TableFormer (accurate mode) + OCR for scanned pages |
| Legacy parser | `legacy` | The v0.3 reader: PyMuPDF page text and RapidOCR on diagram pages |

- **The model.** The default VLM is **Granite-Docling-v2-2B** (2.2B parameters). In Docling 2.158 its preset id
  is `granite_docling_v2_2b` (Hugging Face `ibm-granite/granite-docling-v2-2b`). SmolAgent asks for it by name;
  Docling's own default is the smaller `granite_docling_v2_500m`, which SmolAgent never substitutes.
- **First launch** downloads it (about 4.7 GB) in the background, and the setup wizard shows it as a download
  row: *Downloading Docling document-understanding model (2B)*. It is downloaded even on a CPU-only PC, ready
  for a GPU later. If the download fails, SmolAgent still starts, logs a warning and indexes with Docling
  Standard. **Library → PDF parser → Download/repair Docling model** tries again.
- **Where models live:** `%LOCALAPPDATA%\SmolAgent\models\docling` (Linux `~/.smolagent/models/docling`;
  override with `SMOLAGENT_DOCLING_MODELS`). Docling is always pointed at this folder (`artifacts_path`), so
  indexing never downloads anything. Model weights are never in the repository.
- **CLI fallback** (same folder; the first line fetches Docling's default set used by the Standard pipeline):

  ```
  .venv\Scripts\docling-tools models download -o "%LOCALAPPDATA%\SmolAgent\models\docling"
  .venv\Scripts\docling-tools models download granite_docling_v2_2b -o "%LOCALAPPDATA%\SmolAgent\models\docling"
  ```

  Docling 2.158 takes the model name as an argument; there is no `--vlm-model` flag.
- **OCR** (`docling_ocr`): `auto` (default) turns OCR on only for PDFs with image-only (scanned) pages, `on`
  always, `off` never. The labels inside wiring diagrams are still read by the legacy OCR and kept as
  `diagram` chunks in every mode.
- **CPU and GPU.** The 2B model wants an NVIDIA GPU with about 6 GB free; it shares the card with the chat
  models while a manual is indexed. On CPU it is very slow, so Auto uses Docling Standard there. Docling only
  runs while indexing, never while answering. `Start SmolAgent.bat` installs PyTorch with CUDA when it finds
  `nvidia-smi` (plain pip installs a CPU-only PyTorch on Windows). On Linux the default PyTorch wheel already
  has CUDA.
- **Fallbacks.** CUDA out of memory: the manual is read again with Docling Standard. 2B model missing: one
  download attempt per run, then Docling Standard. Corrupt or password-protected PDFs get a clear message in
  the index report. Any other Docling failure: the manual is read with the legacy parser, so it is never
  left out. Every fallback is in the App log (`docling` category), with the parse time and chunk counts per type.
- **Cache.** Docling's output is cached in `<library>\docling_cache\`, keyed by the PDF's SHA-256, the
  parser mode, the model id and the chunker version. Re-indexing an unchanged manual in the same mode doesn't
  parse it again, and switching mode never reuses another mode's chunks.
- **Existing manuals keep working.** Manuals indexed before this version keep their chunks and stay answerable.
  Changing the parser applies to manuals indexed from then on; **Library → PDF parser → Re-index all** reads
  every manual again with the parser in use. The panel says how many manuals were read with another parser.
- **The installer build** (`SmolAgent-Setup-*.exe`) doesn't include Docling (PyTorch would add several GB),
  so it uses the legacy parser. Run from source with `Start SmolAgent.bat` for Docling.

Troubleshooting: *"Docling's models aren't downloaded yet"* in the index report means use Download/repair (or
the CLI above). *"ran out of GPU memory"* means unload a chat model, or pick Docling Standard. The panel's
status line shows whether Docling is installed, whether the 2B model is present, its folder, whether a CUDA GPU
was found and which parser is in use.

## GPUs

Settings → GPUs lists each NVIDIA GPU found by `nvidia-smi`. Models run only on the ticked GPUs. A GPU that
drives a monitor starts unticked when you have another GPU; **CPU only** ignores every GPU (much slower). The
built-in engine places each model on one card when it fits, so the Large + small and Consensus presets put one
model on each card.

## Presets and roles

- **Thorough** answers how-to and diagnosis questions, **Quick** answers look-ups (torque, capacity, fuse,
  part number). **Auto** picks one from the question; Quick or Thorough forces it.
- A preset card sets both roles, the context size, the KV cache and the two-model check at once. Changing
  anything under Custom setup marks it **Custom**; click a card to go back.
- First run picks a card from the GPU memory you ticked: 44 GB or more gets Large + small, 22 GB or more gets
  One model one GPU, less (or CPU only) gets `qwen3:8b` for both roles.
- Settings from v0.2 carry over: presets A, B and C become Large + small, Swap models and Long context.
- **Model swapping** unloads one role's model to load the other when both do not fit; turn it off if your
  models live on a slow drive.

## Cloud providers

Each role can use a cloud model: Anthropic (Claude), OpenAI or Google Gemini. Paste a key under Settings →
Cloud and press **Test**. Keys live in Windows Credential Manager, never in the config file. A cloud role sends
your question and the manual pages found to that provider.

## Runs alongside normal Ollama

SmolAgent's engine listens on `127.0.0.1:11435` (fallback 11436-11460), never on 11434, and shows up in Task
Manager as `smolagent-engine.exe`. A normal Ollama install is untouched. You can also point SmolAgent at your
own Ollama (Settings → Engine).

## Data

Everything lives in `%LOCALAPPDATA%\SmolAgent` (index, page cache, engine, models, chats, uploads, web cache,
logs, config). Uninstalling leaves it in place; delete it by hand to remove everything. Override the location
with the `SMOLAGENT_HOME` environment variable.

## Performance meter and stress test

Settings → **Performance** shows each GPU live (VRAM, load, temperature, power, clocks), CPU and RAM, and
every model in memory with its state and last speed. **Stress test** runs fixed, seeded workloads (no answer
checking) on the models you tick: cold load, single-model speed (short and 4k/16k/32k prompts, a 1,024-token
answer, thinking on/off, structured JSON, a step-card answer through the agent), a concurrency ramp (with the
R1 check when 2 local + 2 cloud models are picked), context stress, a soak, and the app's own search, render,
OCR, indexing and agent-loop times. Any GPU at the temperature limit (85 °C by default) stops the run; cloud
models are opt-in per provider with a token cap. Each run saves `report.html` + `report.json` under
`%LOCALAPPDATA%\SmolAgent\perf\<date>`, listed under Past runs.

From the command line:

```
python app.py --stress                                   # role models; cold load, speed, ramp, context, internals
python app.py --stress --tests speed,ramp --models qwen3.8:27b-q4_K_M,qwen3:8b
python app.py --stress --tests soak --minutes 30
python app.py --stress --models qwen3:8b,openai/gpt-5-mini --cloud openai   # cloud models are opt-in
```

## Logs

Settings → **Logs** keeps two logs for every run of the app, each at its own level (Off · Errors · Normal ·
Detailed · Everything):

- **App**: startup, settings changes, engine start/stop/install, model downloads, loads and where they were
  placed, indexing, questions and answers, stress tests, what you click, and every error with its traceback.
  Detailed adds every request to the app's server (never the query string), placement decisions, each file
  indexed and the question text.
- **Models**: every request to a model: model, role, purpose, options, tokens in and out, time, speed, tool
  calls and their results, a reply preview, and the council's claims, ballots and verdicts. Detailed adds the
  messages sent (images as a short note), the whole reply and the thinking; Everything adds the raw response.

Each run gets a folder, `%LOCALAPPDATA%\SmolAgent\logs\<yyyy-mm-dd_hh-mm-ss>\` with `app.jsonl` and
`models.jsonl` (one JSON object per line). The save location can be changed (the logs move with it); old runs
are deleted past the last 30 or 500 MB (both settable), never the current one. The viewer filters by log, level
and text, follows the current run live, and exports what it shows as Markdown, PDF, Word, Excel, CSV, HTML,
text or JSON Lines. API keys, saved keys and the interface token are redacted before anything is written:
they never reach a log or an export.

## Quick start (Windows, from source)

Double-click **`Start SmolAgent.bat`**. The first run finds or installs Python 3.12 (winget), makes the app's own
environment in `.venv`, installs the packages, warms up once and puts a SmolAgent shortcut on the desktop; later
runs start straight away and only reinstall packages when `requirements.txt` changes. Problems: see
`launcher.log`, or run `Start SmolAgent.bat --console` to keep the console open.
**`Start SmolAgent with Windows.bat`** turns starting at Windows log-in on or off.

## Run from source

Python 3.12. `requirements.txt` includes `docling[vlm]>=2.151.0` (verified with 2.158.0), which brings PyTorch
and Transformers. With an NVIDIA GPU on Windows, install CUDA PyTorch first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.

```
pip install -r requirements.txt
python app.py                 # opens the window
python app.py --no-window     # prints a local URL to open in a browser
python app.py --selftest      # sample PDF: index, search, agent, cloud imports, server, page render, Docling status
```

Open `ui/index.html` straight from disk to see the interface with sample data (demo mode).

Tests: `pip install -r requirements-dev.txt` then `python -m pytest -q`.

## Build

GitHub Actions (`.github/workflows/build-windows.yml`) runs the tests, builds the app with PyInstaller,
selftests the exe (including a headless check of the interface server) and builds the installer, on a tag push
(`v*`) or a manual run. Packaging files are in `packaging/`. The plan and status of v0.3 are in
`docs/roadmap/ROADMAP-v0.3.md`.

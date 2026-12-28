# Changelog

## Unreleased: first-run setup with providers, your own models, sizes and quality

### Added
- **Your model folder**: choose a folder of GGUF files (LM Studio, Unsloth, Hugging Face) on the Models or
  Download step. SmolAgent lists the chat models in it, joins split files into one entry, finds the vision
  projector and leaves out helper files (draft models, projectors, image models).
- Picking one of those models downloads nothing. On the same drive as the engine's models the files are linked,
  not copied; on another drive they are copied after a free-space check. Your own files are never changed.
- **Models step**: every model with an icon, file size, and quality (from its quantization), local models first,
  then the cloud models of each connected provider. Pick one for Thorough and one for Quick.

### Changed
- The setup steps are now Providers, Models, Engine, GPUs, Download, Ready. The ready-made setups moved into the
  Models step.

## Unreleased: Docling PDF parser with Granite-Docling-v2-2B

### Added
- **Docling as the PDF parser** (`docling[vlm]>=2.151.0`, verified on 2.158.0). Manuals are read with their
  structure: `table` chunks (Markdown with caption and section), `figure` chunks (captions), text under its
  headings, and page number, box on the page, parser and heading path per chunk (`chunks.meta_json`).
- **Granite-Docling-v2-2B as the default VLM** (Docling preset `granite_docling_v2_2b`,
  `ibm-granite/granite-docling-v2-2b`). Downloaded in the background at first launch and as a row in the setup
  wizard, even on CPU-only PCs. A failed download is logged and recorded (`docling_model_status`) and never
  blocks startup.
- **Library → PDF parser**: Auto (recommended), Docling VLM 2B (GPU preferred), Docling Standard (CPU-friendly),
  Legacy parser; OCR (scanned pages only / every page / off); the 2B model's status and folder; the parser in
  use; **Download/repair Docling model**; **Re-index all**; and a notice when manuals were read with another
  parser.
- **Auto mode by hardware**: the 2B VLM on a CUDA GPU, Docling Standard (TableFormer accurate mode, OCR for
  scanned pages) on CPU.
- **Parse cache** in `<library>/docling_cache/`, keyed by file SHA-256 + parser mode + model id + chunker
  version.
- **Fallbacks**: CUDA out of memory → Docling Standard; missing 2B model → one download attempt per run, then
  Standard; corrupt and password-protected PDFs → a clear message; any other Docling error → legacy parser
  (the manual is never left out). All logged under the App log's `docling` category, with parse time and chunk
  counts per type per manual.
- Search hits carry the chunk metadata; the `search_manuals` tool shows `[table]` / `[figure]` and the section
  (`[§ Brakes > Front caliper]`).
- `--selftest` reports the Docling status (installed, 2B model present, CUDA, parser in use).
- `Start SmolAgent.bat` installs PyTorch with CUDA when an NVIDIA GPU is found.

### Changed
- The store gains a nullable `chunks.meta_json` column, added in place when a library opens (schema version
  unchanged). Older manuals keep working; re-index them to get Docling chunks.
- Manual sources record the parser that read them (`sources.meta_json`).

### Not changed
- The legacy parser stays (Settings value `legacy`). It is also what the installer build uses: PyTorch and
  Docling are left out of the PyInstaller bundle because of their size.
- Page renders, figure crops, legends, specs and the catalogue are still made from PyMuPDF, and the OCR'd
  diagram labels are kept as `diagram` chunks in every mode.

# Changelog

## Unreleased: torque lookup

### Fixed
- **`get_spec` could answer with another part's torque.** On the owner's Brake System and Maintenance Procedures
  manuals, "wheel bolts" returned 8 Nm (a wheel speed sensor bolt) instead of 120 Nm, and "spark plugs" returned
  5-50 Nm (a torque wrench's range). Rows are now ranked on words the manual prints together, rarer words count more,
  and a value found in running text carries the lines printed above it. Torque-wrench ranges and engine sizes
  ("2.0L TFSI") are never offered as specs.
- `get_spec` always adds the manual pages the normal search finds, and tells the model to use a value only when its
  line or page names the part asked about. No re-indexing is needed.
- Each value shows the heading it is under, which often names the version ("Front Brakes FNR-G"), because the same bolt
  can have 200 Nm on one brake version and 190 Nm on another. "FN 3" in a manual now matches "FN3" in a question.
  When the question names a version, thread or engine code, its values come first and the rest are set apart.
- A torque question gets only torque values, never a length or temperature.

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

### Fixed
- **Two-model check, Review: no more false all-clear.** An empty or unreadable reply from the checking model, or an
  answer with no manual page to check against, was shown as "checked every value … found nothing to correct". It now
  says "Not checked". "Partly checked" covers a page that had to be cut or has no text, a value without a cited page,
  and an objection the checker couldn't prove from the page; the reasons are listed under the answer.
- **The checker and the debate read whole pages.** They saw only the first 3,000 characters of each cited page. Pages
  now go in whole, up to a limit set by the context size.
- **A corrected look-up shows the corrected value in its headline.** Review changed the step but left the old value in
  large text above it.

### Not changed
- The legacy parser stays (Settings value `legacy`). It is also what the installer build uses: PyTorch and
  Docling are left out of the PyInstaller bundle because of their size.
- Page renders, figure crops, legends, specs and the catalogue are still made from PyMuPDF, and the OCR'd
  diagram labels are kept as `diagram` chunks in every mode.

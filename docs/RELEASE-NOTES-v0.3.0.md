# SmolAgent v0.3.0

A new interface, built around the manual's own pages and diagrams. The v0.2 Gradio UI is gone.

## New

- **Chat and manual side by side.** Answers come as step cards; each step links to its page, and the viewer
  opens zoomed on the step's figure with the instruction lines next to it. Zoom, pan, snap back, pop figures
  out into their own windows, open a page in a new window.
- **Orange markup on the real figures.** Rings on the manual's black arrows for "-arrows-" steps, on the
  part found through its legend number and leader line, or where a loaded vision model sees it. Notes are
  built from the step itself. Approximate: for finding parts, never for measuring.
- **AI diagrams.** A step whose page has no drawing borrows the closest real manual figure, enlarged, with
  the manual's legend and the part ringed. Never invented art.
- **Tools and fasteners** for the job and per step; **Expand** a step for the full instructions.
- **Preset cards**: Large + small model, Swap models, Long context, One model one GPU, Dual model consensus,
  each with a "Fits" badge for your ticked GPUs; or a Custom setup. v0.2 settings carry over.
- **Two-model check.** Review (a second model checks every value against the cited page) or Consensus (two
  models answer, every difference is debated and settled only by a quote from the manual page).
- **Attachments**: a photo of a part (with a vision model) or a spec sheet PDF, checked value by value.
- **Point and ask** about a step, a fastener row or a spot on a page.
- **Web extras** (off by default): community tips and owner experiences under each step, linked, marked as
  not from the manual. DuckDuckGo, or Brave Search with a key. Both off means SmolAgent never goes online.
- **Context meter** with the engine's real token counts (older turns summarised at 85 %) and a **live GPU
  readout** from nvidia-smi.
- **Library screen** and a **first-run setup wizard** (engine, GPUs, models, downloads, manuals folder).
- Fonts are bundled: the interface works fully offline.

## Changed

- Removed the Gradio interface and the `--ui` switch; the installer no longer ships Gradio.
- First-run defaults follow the preset cards (44 GB+ of ticked VRAM: Large + small; 22 GB+: One model one
  GPU).

## Notes

- The built-in engine still runs on port 11435 (never 11434) as `smolagent-engine.exe`.
- Photos need a model that can see images (for example Inkling-2-mini) as Thorough or as the check model.

---

## Pull request

**Title:** v0.3: new HTML interface (replaces Gradio)

**Body:**

Brings `build/v0.3` to `main`: the hand-built HTML interface served by SmolAgent in a pywebview window,
following the agreed prototype and `docs/roadmap/ROADMAP-v0.3.md` (Stages 0–14; each stage has "As built"
notes).

- Server + JSON API (token-protected, 127.0.0.1 only), SSE for answers
- Page service, structured answers, step cards, viewer, ring placement, AI diagrams
- Settings v3 with preset cards and v0.2 migration; models, engine, keys and GPUs from the UI
- Two-model review / consensus, attachments, point-and-ask, web extras, context meter, GPU readout
- Library screen and first-run wizard
- Gradio removed; fonts bundled; CI smoke-tests the built exe's interface

Tests: `python -m pytest -q` (all green). Acceptance on the target PC: `docs/ACCEPTANCE-v0.3.md`.

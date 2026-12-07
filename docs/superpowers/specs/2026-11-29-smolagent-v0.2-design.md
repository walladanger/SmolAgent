# SmolAgent v0.2 — Design

**Date:** 2026-11-29 · **Builds on:** v0.1 design (`2026-11-27-smolagent-design.md`) · **Status:** approved by the owner 2026-11-29

## 1. Intent

Make SmolAgent fast and accurate on the owner's rig:
- Hardware: two compute GPUs at PCIe x8; a display GPU at x1 that drives the monitors; models on local NVMe.
- No engine window, ever.
- Explicit GPU control.
- A **Thorough** model and a **Quick** model, switching instantly where VRAM allows.
- A way to stop on-demand model loading if the models ever move to a slower (SATA) drive.
- The three main cloud providers.
- A Settings page that explains every option where it sits.

## 2. Decisions already made

| Topic | Decision | By |
|---|---|---|
| Engine | Keep the v0.1 built-in headless Ollama as the only built-in engine. There is no llama.cpp toggle. | the owner ("whichever is easiest and makes sense") → Claude's call |
| Why Ollama | Already built and verified on Windows CI (renamed exe, own port, Job Object). Ollama ≥0.30 runs on llama.cpp internally. It puts a model on one GPU if it fits, otherwise spreads it across the allowed GPUs, which covers Thorough-on-both plus Quick-on-one with no new engine code. | Claude |
| Models drive | Local NVMe today. May move to SATA. | the owner |
| Swapping | Model swapping must be switchable off for SATA. | the owner |
| GPUs | The user can pick GPUs and choose CPU only. Every GPU is used by default; the owner unticks the display GPU once and it stays off. | the owner |
| Cloud | Anthropic (Claude), OpenAI, Google Gemini, with live model lists. | the owner |
| Presets | A, B and C are all available. | the owner |

## 3. Goals

1. **GPU selection** (Settings → Engine):
   - Lists each NVIDIA GPU from `nvidia-smi`: name, VRAM, PCIe gen/width, whether a display is attached, and UUID. Each GPU has a checkbox.
   - A **CPU only** option.
   - Applied as `CUDA_VISIBLE_DEVICES=<UUIDs>`, or `-1` for CPU only. Unticked GPUs are invisible to the engine.
   - **Rule** (changed per the owner: must work on single-GPU PCs and on changed setups):
     - **First run:** every detected GPU is ticked. One GPU just works.
     - **Your choices stick:** ticks are saved by UUID, so a GPU you untick (the display GPU) stays unticked through restarts, driver updates and slot moves.
     - **GPU added later:** ticked, with a one-time banner: "New GPU found: <name>. In use. Change in Settings → GPUs."
     - **Saved GPUs gone** (e.g. the app was copied to another PC): if none of the ticked GPUs are present, use all detected GPUs and show a banner saying so.
     - **Monitor badge:** a GPU driving a monitor shows a 🖥 badge in the list, as information only. It is never auto-unticked.
   - Changing the selection restarts the engine, which reloads the models.
2. **Model roles: Thorough and Quick.**
   - Each role has a model and a thinking switch. Defaults: Thorough has thinking on; Quick has thinking off.
   - Thinking is sent per request as LiteLLM `reasoning_effort` ("high" = on, "none" = off). LiteLLM's `ollama_chat` maps this to Ollama's `think` field (verified in the bundled LiteLLM source).
3. **Model swapping switch** (the owner's request):
   - **On** (default; for NVMe): Thorough and Quick may be models that don't fit in VRAM together. When you switch, SmolAgent unloads one and loads the other.
   - **Off** (for SATA or other slow drives): SmolAgent never loads a model mid-chat.
     - Only setups where everything stays loaded are allowed: preset A or C.
     - If the chosen roles can't both stay fully on the GPUs, Settings says so and offers A or C.
   - **Load time display:** Settings shows the measured load time of each role model, taken from Ollama's `load_duration` at preload.
   - **Load time hint:** if swapping is on and a load takes over 20 s, a hint suggests turning swapping off.
4. **Presets** (starting points; every field stays editable):
   - **A — both loaded:** Thorough `qwen3.8:27b-q8_0` (30 GB) across both compute GPUs, and Quick `qwen3:8b` (≈5 GB). Both stay resident, so switching is instant.
   - **B — swap:** Thorough `qwen3.8:27b-q8_0` and Quick `qwen3.8:27b-q4_K_M` (18 GB). Only one is loaded at a time; a switch reloads in seconds on NVMe. **Greyed out while swapping is off**, with the reason shown.
   - **C — one model:** `qwen3.8:27b-q8_0` for both roles; Quick just turns thinking off. Never reloads.
5. **Preload and keep loaded:**
   - Role models load at startup with `keep_alive=-1`.
   - The status banner shows "Loading Thorough… 7.8 s".
6. **Chat switch: Auto / Quick / Thorough** beside the input box.
   - Auto uses simple rules:
     - fault codes, symptoms, "why / diagnose / intermittent / noise / won't start" → Thorough
     - "where is / torque / capacity / spec / part number / fuse" lookups → Quick
     - anything else → Thorough
   - Each answer header shows which model answered and whether thinking was on.
7. **Hugging Face GGUFs:** the model pull box also accepts `hf.co/<user>/<repo>:<quant>`, which Ollama pulls natively (e.g. `hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0`).
   - This is the route to trying Inkling-2-Mini.
   - Such models are labelled "experimental" until the tools check passes.
8. **Cloud providers:** Anthropic, OpenAI, Google Gemini.
   - One key per provider, stored in Windows Credential Manager (keyring).
   - Once a key is saved, the model list loads live from that provider's list-models API.
   - A free-text model id override, and a **Test connection** button.
   - Cloud can fill either role (e.g. Thorough = Claude, Quick = local).
   - Default is local, as in v0.1.
9. **Settings help** on every setting, in three layers:
   - **(a)** A one-line description under the label.
   - **(b)** A **hover tooltip** on the label and ⓘ, 2–3 sentences long.
   - **(c)** **Click ⓘ** to open a **help panel** beside Settings. It gives the full explanation, when to change the setting, the recommended value for this PC, and the trade-offs.
   - All text lives in one `HELP` table in `app.py`, which the roadmap HTML UI will reuse.
   - Example:
   ```
   Model swapping                                   [ ON ]  ⓘ
   Load Thorough/Quick on demand. Best on NVMe; turn off on SATA.
   ```
10. **Defaults:** local context 32K (was 16K); KV cache f16, with q8_0 offered and its trade-off explained in help.

## 4. Non-goals (v0.2)

- No llama.cpp engine or engine toggle. This goes on the roadmap, to revisit only if Ollama measurably misplaces or slows models on this rig.
- No per-model GPU pinning. Within the allowed GPUs, Ollama decides placement.
- No tensor parallelism. Layer split across two compute GPUs adds capacity, not speed.
- No fine-tuning in the app. Unsloth comes after an eval set exists.
- No separate router model.
- No Hugging Face search UI. For now, paste a name only.

## 5. Left to the builder

- How the "both fit fully on GPU" check works: compare `size_vram` against `size` in Ollama's `/api/ps` after preload.
- Tooltip and panel mechanics in Gradio: CSS tooltips plus a side `gr.Column` toggled by ⓘ buttons.
- Exact Auto keyword lists. Store them in one constant so they can be tuned later.
- **Swapping on:** before loading the other role, unload the current one explicitly (an empty request with `keep_alive=0`). Don't rely on Ollama's eviction, so a model never half-loads onto CPU.
- **Swapping off, needed role model not loaded** (e.g. its preload failed): answer with the loaded role and say so in the answer header. Don't load.
- **Settings migration:** a v0.1 `engine_model` becomes the Thorough model.
- **Cloud roles:** never preloaded.

## 6. Verify during build / on the dev PC

- On Windows, `nvidia-smi --query-gpu=display_active` marks the display GPU, which drives the badge only. If it doesn't, show no badge.
- Preset A really stays fully on the two compute GPUs at 32K context, with both models resident.
- Thorough `27b-q8_0` vs `27b-mtp-q8_0` (multi-token prediction): benchmark both and keep the faster if quality holds.
- Inkling-2-Mini via `hf.co/…` loads and passes the tools check.

## 7. Approval

Approve this design and I'll write the build plan.

# SmolAgent v0.3: acceptance on the target PC (roadmap Stage 15)

For the owner, on the Windows 11 PC with two compute GPUs and a display GPU. Tick each box; anything that fails, note what
you saw (a screenshot is best) and hand it back. Everything in this list has been built and tested with
scripted models and a fake Ollama; what is left needs your GPUs, your models, GitHub and the internet.

## 0. Build

- [ ] Push the branch: in `<repo root>` run `git push origin build/v0.3`.
- [ ] Run Windows CI: GitHub → Actions → build-windows → Run workflow → branch `build/v0.3` (tick
      "engine smoke" once). Or: `gh workflow run build-windows.yml --ref build/v0.3 -R walladanger/SmolAgent`.
- [ ] The run is green, including the new step "Headless UI smoke test".
- [ ] The installer artifact is smaller than v0.2's (Gradio is gone).

## 1. Install over v0.2

- [ ] Install `SmolAgent-Setup-0.0.0-dev.exe` from the CI artifact over v0.2.
- [ ] Settings → Models: your v0.2 preset shows as the matching card (A → Large + small, B → Swap,
      C → Long context), or Custom if you had changed the roles.
- [ ] Settings → GPUs: both compute GPUs ticked, the display GPU unticked with "Drives a monitor".
- [ ] Library: your manuals are listed (pages, diagram pages, indexed date); Open shows page 1.
- [ ] Optional, on a spare Windows user: a fresh install opens the setup wizard, downloads, indexes, and the
      first question gets an answer without opening Settings.

## 2. Presets load where the card says (run `nvidia-smi` in a terminal after each)

- [ ] Large + small: 27B Q4 on card 1, 8B Q8 on card 2.
- [ ] Swap models: one model at a time; a diagnosis question loads the 27B Q8, a look-up swaps to the Q4.
- [ ] Long context: 27B Q8 split over both cards, 128k context.
- [ ] One model, one GPU: untick one compute GPU first; 27B Q4 on the other.
- [ ] Dual model consensus: Qwen 27B Q4 on one card, Inkling-2-mini on the other. If both land on the same
      card, say so: the fix is two engine instances (ruling R15 in the roadmap).

## 3. The brake pad question

Ask: *"How do I replace the front brake pads?"*

- [ ] About 8 step cards, each with a Source button that opens the real page (manual pp. 34–42).
- [ ] Opening a step zooms to its figure and the instruction lines next to it.
- [ ] Orange rings: on the two caps and the two guide pins (the manual's black arrows), on the caliper,
      spring and pads on the FN3 overview. Notes read sensibly (part, what to do, watch out, "comes back in
      step N"). Rings on pages without arrows or legend numbers cover the whole figure: fine unless a
      vision model is loaded.
- [ ] A step whose page has no drawing shows an "AI diagram": the FN3 overview enlarged, its legend with the
      matched part first and a ring on it.
- [ ] Tools and fasteners panel: VAG 1331 torque wrench and T10145 resetting tool; guide pins 30 Nm. The
      wrench button on a step shows that step's tools and fasteners.
- [ ] Expand on a step: Where / How / Tool / Watch out / Done when.
- [ ] Settings → Web extras: turn on both, ask again: blue tips and purple owner experiences appear under
      Expand with working links. Turn both off: no tips, and no network traffic.

## 4. Two-model check

- [ ] Settings → Models → Two-model check = Consensus (or the Dual model consensus card): the answer says
      "Two-model consensus · Qwen + Inkling" and "How the two models agreed" lists pages read, agreed steps
      and any difference with the page quote that settled it.
- [ ] Review mode: "Checked by … · N corrections".

## 5. Viewer

- [ ] Zoom (wheel, buttons), pan, snap back, double-click home, pop out a figure, New window, Expand.
- [ ] Smooth (aim: 60 fps) on the display GPU's monitors.

## 6. Attachments and point-and-ask (needs a vision model: Inkling-2-mini as Thorough or as the check model)

- [ ] Paperclip a phone photo of the caliper: "Photo" answer matched to the FN3 overview.
- [ ] Attach a spec sheet PDF with a wrong guide pin torque: that row is a red "Mismatch" with the page.
- [ ] Point-and-ask (target button): click near a guide pin on manual p.34 or p.40, ask "what is this?": the
      answer is about the guide pins and the viewer opens where you clicked.

## 7. Context meter and GPU readout

- [ ] The line under the message box fills as the chat grows; "Context x.xk / 32k · n%" changes after each
      answer. Past 85 % the work log says the earlier turns were summarised.
- [ ] The GPU readout under the mode button matches `nvidia-smi` (VRAM GB and %, busy column); hover shows
      name, VRAM, load and temperature; the display GPU is not shown while unticked.

## 8. Release

- [ ] When you are happy: open a pull request `build/v0.3` → `main` (text: `docs/RELEASE-NOTES-v0.3.0.md`,
      section "Pull request") and merge it.
- [ ] GitHub → Releases → Draft a new release → tag `v0.3.0`, target `main`, notes from
      `docs/RELEASE-NOTES-v0.3.0.md`. The tag push builds and attaches the installer.

# SmolAgent code review — 2026-12-01

Review only. This commit contains ideas and evidence; no application, configuration, workflow, or test code is changed.

## Snapshot and coverage

| Scope | Pinned commit | Meaning |
| --- | --- | --- |
| Default branch main | `369c4a1563a42753f4e70b40631300452f8202ba` | Report branch base; v0.2-era application |
| Current build/v0.3 | `896c01876930186220d673be817e9696cc983d4c` | Primary findings below; successful [Windows run](https://github.com/walladanger/SmolAgent/actions/runs/46613868264) |
| Open PR #2, Deepseek_4_version | `932a80def1472acc1c544c28020ac82b5e2fd432` | Additional implementation reviewed; not identical to build/v0.3 |

Main, the open PR, and the successfully built branch are different snapshots. build/v0.3 and PR #2 diverge by 14 and 11 commits respectively. Reconcile their changes explicitly before treating a PR test result as evidence for the installed binary. The open issue collection contained PR #2 and no separate open issue at review time. No AGENTS.md or review-path configuration appeared in the inspected inventories.

Read application/index/runtime/model/chat/server logic, HTML/JavaScript UI, packaging/installer workflow, requirements, tests, README and handoff documentation. Four focused probes executed exact AST-extracted built-source methods with temporary files and controlled dependency boundaries. These are component reproductions, not a complete application acceptance test. No Windows installer, real GPU, real PDF extraction, provider inference, complete test suite, dependency vulnerability scan, or live attack test was run. Findings are bounded by this coverage; this is not a guarantee that every issue has been found.

## Prioritized findings

Nine findings: all Medium severity. Confidence is high in the cited behavior; likelihood and impact depend on the described trigger. Four have controlled component reproductions; five are confirmed static defects or reliability gaps. Proposed changes require separate implementation and verification.

### S1 — A changed source can retain another PDF's indexed text

**Medium; reproduced component defect.** [Index identity and skip logic](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L604-L617).

The index uses a relative filename and skips hashing when its stored modification time matches. Selecting a different root with the same relative PDF name and timestamp updates the stored path but preserves old chunks. Replacing a file while preserving its timestamp has the same stale-index problem. A temporary-file probe using the actual index method retained `OLD TORQUE 100 Nm` while the replacement source contained `NEW TORQUE 25 Nm`. Extraction and embeddings were controlled fixtures; no wrong model answer was inferred or demonstrated.

**Suggestion:** include canonical source/root identity in change detection, hash when identity changes, and use size/nanosecond timestamps as a cheap filter. Provide an explicit content-verified rebuild. Never repoint cached text at a new source before validating it.

**Verify:** two roots with equal relative names and timestamps but different bytes must reindex and return only new chunks; cover in-place replacement with preserved timestamps and citation/render consistency.

### S2 — A runtime that fails readiness can remove the last working runtime

**Medium; reproduced component reliability gap.** [Runtime replacement](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L1571-L1611).

After a successful directory swap, the updater writes the new active pointer and prunes previous version directories before starting the replacement engine. A valid downloaded archive can still fail to start because of driver, executable, or runtime incompatibility. A probe injected a start failure after installation and confirmed the previous runtime directory was gone and the active pointer remained on the failed version. Existing rollback handles file-swap failure; it does not provide rollback after runtime readiness failure.

**Suggestion:** retain the prior version and pointer until the replacement passes readiness, restore them on startup failure, then prune older versions after success.

**Verify:** simulate an archive that extracts successfully but whose executable fails readiness; the prior engine must restart, pointer must be restored, and user must see the update failure.

### S3 — Reopened chats display history without restoring model conversation state

**Medium; reproduced component defect.** [Chat loading and saving](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L4392-L4414).

The persisted file contains display messages. Restoring it creates a new ChatRun/ChatSession and assigns messages without rebuilding the model agent's history. A follow-up after restart can therefore look contextual to the user while the model lacks prior conversation state. A controlled restore probe loaded two display messages with a fresh session and no model agent.

**Suggestion:** persist supported model conversation state or replay bounded saved turns into the new session, with explicit handling for tools, attachments and incompatible provider/model changes.

**Verify:** restart after a turn that establishes a unique fact; a follow-up referring to it must receive that fact in model context. Assert both UI and provider-bound messages, not just rendered history.

### S4 — Concurrent asks can start two turns for the same chat

**Medium; confirmed static concurrency defect.** [HTTP idle check](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L4838-L4857), [turn admission](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L4416-L4424), [threaded server](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L4961).

The handler releases the chat condition after checking busy, then calls ask, which acquires the condition and sets busy without rechecking. Two authenticated local clients can both pass the first check and run against one session/event list. This can interleave answers and persistence. No unauthenticated remote exploit is claimed.

**Suggestion:** make check-and-set a single operation inside Chats.ask and return a conflict result to the handler before starting a second worker.

**Verify:** synchronize two concurrent requests at admission; exactly one should start, the other should return 409, with one final answer and a readable saved chat.

### S5 — Model capability cache survives a backend change

**Medium; reproduced component defect.** [Cache lookup](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L3442-L3454), [settings application](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L3180-L3193).

Capabilities are cached only by model name. Changing Ollama URL or engine backend does not clear this cache; model-pull invalidation only covers the app's own pull path. Identical model tags can represent different models/capabilities at different endpoints. A probe queried backend A, switched to B under the same tag, and received A's cached `tools` capability without an HTTP call to B.

**Suggestion:** key by normalized endpoint and model identity/digest, and invalidate on relevant engine/backend/model changes.

**Verify:** two fake endpoints with the same model tag but different tool/thinking capabilities must be probed independently; test endpoint switches and runtime updates.

### S6 — Interrupted settings writes silently reset configuration

**Medium; confirmed static persistence gap.** [Loading and direct writes](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L259-L284).

save_settings truncates the live JSON file. A crash, interrupted write or disk failure can leave malformed JSON; load_settings then returns all defaults. This loses selected folders, model roles and runtime choices without an explanation.

**Suggestion:** write to a temporary sibling, flush and atomically replace; preserve a last-known-good copy and surface a recoverable load warning. Validate known field types and reject unsupported future config versions before rewriting them.

**Verify:** inject failures before and during replacement; the previous valid configuration must remain loadable, and corrupt-file recovery must be visible.

### S7 — Pull cancellation cannot interrupt a stalled stream

**Medium; confirmed static reliability gap.** [Pull streaming loop](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L1891-L1917).

The model pull uses an unlimited read timeout and checks cancellation only after response creation and yielded lines. A connected server that stops sending complete lines can prevent the cancellation event from being observed indefinitely.

**Suggestion:** use bounded idle reads and an interruptible transport/response close path, with an explicit cancellation deadline and safe handling of resumable partial downloads.

**Verify:** a test server accepts a pull and then stays silent; Cancel must finish within the documented deadline, release the worker, and allow a subsequent pull.

### S8 — Release publishing precedes bundled engine smoke testing

**Medium; confirmed static release-gating defect.** [Publish step](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/.github/workflows/build-windows.yml#L164-L168), [dependent smoke job](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/.github/workflows/build-windows.yml#L184-L190).

A tagged build publishes its installer in the build job. engine-smoke depends on that job, so publication has already happened if the subsequent bundled-engine smoke test fails. A successful latest branch run does not close this failure path.

**Suggestion:** stage a draft release or equivalent durable artifact, run engine smoke against the exact staged bundle, and publish/promote only after all required jobs succeed. Preserve the workflow's intent to avoid excessive Actions artifact storage.

**Verify:** deliberately fail engine smoke in a test release run; no public published release should result. A successful run must publish the exact checksum-tested bundle.

### S9 — Closing the app unloads configured models it may not have loaded

**Medium; confirmed static shared-runtime ownership issue.** [Shutdown model selection](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L3344-L3360).

For an external Ollama, shutdown combines models tracked as pinned by this session with all configured local role models. Merely opening and closing the app can therefore request unloading a matching role model already used by another client, even if SmolAgent never loaded it.

**Suggestion:** default to unloading only resources this session owns; make broader cleanup of a shared external runtime an explicit user choice. Document shared-runtime semantics.

**Verify:** pre-load a configured role model through another client, open/close SmolAgent without inference, and confirm no unload request is made. Still unload models actually pinned by the app according to the chosen ownership policy.

## Additional improvement backlog

These are proposals or unverified risks, not additional confirmed security vulnerabilities.

| Priority | Idea | Evidence / reason | Acceptance criterion |
| --- | --- | --- | --- |
| High | Reconcile the built branch and PR before release; embed commit/provenance in diagnostics | Three distinct source heads above; the open PR's claimed stages cannot establish what build/v0.3 ships | Installer diagnostics, release manifest and CI identify the same reviewed SHA; intentional differences documented |
| High | Add target-PC acceptance with a real model, tools and GPU | Existing tests/probes isolate boundaries; PR #2 explicitly defers real engine/GPU acceptance | One recorded task exercises retrieval, follow-up, attachments, cancellation, two-model operation, GPU telemetry and reconnect/restart |
| Medium | Add the nine regression cases above before structural refactoring | Current test coverage did not prevent these state/identity/error-path gaps | Deterministic tests fail before each fix and pass afterward without a live provider |
| Medium | Bound generic JSON requests and their read duration | [Generic POST body handling](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L4815-L4838) lacks the upload path's explicit body limit; local authenticated clients can still hang or exhaust resources | Reject negative/oversized Content-Length and malformed bodies promptly; stalled body reads expire |
| Medium | Make rendered-page cache identity include source identity/content | [PNG cache](https://github.com/walladanger/SmolAgent/blob/896c01876930186220d673be817e9696cc983d4c/app.py#L2081-L2095) uses relative filename/page; newer JPEG path uses richer metadata but is not a content digest | Replace/switch PDFs and assert displayed pages correspond to current indexed content |
| Medium | Lock a tested dependency set and record build inputs | requirements use lower bounds; packaging installs PyInstaller without an exact lock | Clean rebuild resolves the recorded dependency hashes; intentional upgrades run compatibility tests |
| Medium | Persist structured error/latency/model identity diagnostics with redaction | A useful foundation exists in UI events and GPU status; real troubleshooting needs provider and runtime state | Export identifies runtime version, source SHA, GPU assignment, timings and failures without keys/private document content by default |
| Low | Extract bounded modules from app.py after regression coverage | Index, updater, model orchestration, persistence and HTTP are coupled in one large file | Small modules with explicit ownership/lifecycle interfaces; no behavior rewrite required |

## Existing protections worth preserving

The local server binds loopback and uses a per-run token. Engine assets are checksum-verified and archive paths are checked before extraction. Cloud keys use the credential store. The built attachment path has a size limit and file validation. Owned Windows engine processes use lifecycle cleanup. These controls should stay covered while fixing the findings. No internet exposure, application code edit, dependency upgrade, PR merge or deployment is proposed by this review commit.

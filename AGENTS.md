# Rules for every agent working on SmolAgent (mandatory)

Set by the owner on 2026-12-04. Read before doing anything.

1. **`docs/PRODUCTION.md` is the production guide, checker and tracker.** Read it first, then
   `docs/roadmap/ROADMAP-v0.4.md`. Work only on the first open task in its §3 Tracker whose dependencies are done.
2. **Claim the task** before coding: mark it `[~] in progress (who, date)` in the tracker, commit `track: start <id>`,
   push to `build/v0.4-stage2-agentloop`.
3. **Follow the task card** (§4): steps, tests, verify. All tests and `python app.py --selftest` must pass.
4. **Push every completed stage of work** to GitHub: `git push origin work:build/v0.4-stage2-agentloop
   work:V4.<N>-<Short-Name>-<sha5>`. Nothing finished stays only on a local disk.
5. **Tick it off** in the tracker (`[x] done (V4.N, sha, date)`), add a row to the roadmap progress log, update the
   status board, push again, and check Windows CI is green (the artifact-quota upload failure is the only allowed red).
6. **Hand over cleanly**: leave unfinished work as `[~]` with a note saying exactly where you stopped, and pushed to a
   `wip/<task id>` branch, so the next agent can continue from git alone.
7. Only the owner merges `build/*` into `main`, tags releases, or approves deleting his data.

# Overnight Remediation Report — walladanger/SmolAgent

## Executive Summary

- **Total remote branches inspected:** 44 (100% accounted for in `OVERNIGHT-PRODUCTION-TRACKER.md`).
- **Already merged / ancestor / superseded branches:** 42 (including 35 ancestor/snapshot branches, superseded PR #2 `Deepseek_4_version`, superseded PR #5 `V4.27-Production-guide-ce048`, and superseded `wip/T2.2-alt`; plus `wip/T6.2-data` retained intentionally for T6.3).
- **Branches repaired:** `maintenance/overnight-remediation-2026-12-06` (based on `build/v0.4-stage2-agentloop` @ `00a431e`).
- **Branches ready to merge (pending GitHub Actions budget & owner approval):** `maintenance/overnight-remediation-2026-12-06` -> `build/v0.4-stage2-agentloop`, then `build/v0.4-stage2-agentloop` -> `main` (1 minor doc conflict in `docs/PRODUCTION.md` only).
- **Remaining external blockers:** GitHub Actions budget limit (`47711847708`), GitHub 403 on CodeQL/Dependabot/secret-scanning/branch-protection APIs, and owner-only merge/hardware checks.
- **Note on CI status:** Because GitHub Actions is currently blocked by account budget, remote CI is **EXTERNALLY BLOCKED** (not reported as green). All validation was verified locally on Windows Python 3.12 (`pytest`, `app.py --selftest`, `node --check ui/app.js`, `py_compile app.py`, YAML parse).

## Security & Code Remediation Summary

- **Security Reviewer audit (`00a431e`):** 0 Critical, 0 High, 1 Medium, 5 Low, 1 Informational. All 6 fixes from PR #2 (`932a80d`) verified present in `00a431e`; `wip/T6.2-data` sandbox code verified absent from `00a431e`; OSV.dev check on pinned dependencies clean; no hardcoded secrets found.
- **Fixed in `868eaad`:**
  - `WebSearch._is_public_url` + `allow_redirects=False` / 3xx drop in `app.py` (L2 SSRF/redirect hardening).
  - `/api/ollama-test` link-local/unspecified/credential/redirect hardening in `app.py` (L1).
  - `esc(...)` defense-in-depth escaping for `PAGES[pg].doc` and `a.badge` in `ui/app.js`.
  - Safe environment-variable passing in `Start SmolAgent with Windows.bat` (L5).
  - Regression tests added in `tests/test_web.py` and `tests/test_settings.py`.
- **Fixed in `f2c1eef`:**
  - All 7 GitHub Actions in `.github/workflows/build-windows.yml` pinned to exact 40-char commit SHAs (M1).
  - Added `timeout-minutes: 60` on `build` and `permissions: contents: read, actions: read` on `engine-smoke` (I1).
- **Intentionally preserved / deferred:**
  - `mermaid` `securityLevel: 'loose'` (`ui/app.js:346`) kept with `htmlLabels: false` because `click s{i} call smolStep(...)` step navigation depends on it and all labels are escaped by `_mm()`.
  - Full Python dependency lockfile (`requirements.txt` L3) deferred for owner review so existing Python 3.12 packaging spec / Inno Setup flow stays untouched.

## Recommended Merge & Cleanup Order (Owner Actions)

1. **Unblock GitHub Actions budget** (billing / Actions spending limit) so `build-windows` can execute on GitHub runners.
2. **Merge `maintenance/overnight-remediation-2026-12-06` into `build/v0.4-stage2-agentloop`** (fast-forward clean once CI passes).
3. **Close superseded open PRs:**
   - **PR #2 (`Deepseek_4_version` -> `build/v0.3`):** Conflicting v0.3 branch; all 6 security/review fixes from `932a80d` are verified present in v0.4.
   - **PR #5 (`V4.27-Production-guide-ce048` -> `main`):** Superseded by PR #4 (`docs/production-guide-2`) on `main` and `00a431e` on `build/v0.4-stage2-agentloop`.
4. **When ready to release v0.4 to `main`:** Merge `build/v0.4-stage2-agentloop` into `main`, taking the newer `docs/PRODUCTION.md` from `build/v0.4-stage2-agentloop` (the only file conflicting with `origin/main` `fdb9849`).
5. **Keep `wip/T6.2-data`** until T6.3 (sandboxed Python `analyze`) is started; leave dirty local triage checkout `D:\GitHub-Triage\SmolAgent` (`pr-2`) untouched unless owner clears it.

## Verification Evidence

- Baseline `00a431e`: `python -m pytest -q` -> **671 passed, 2 skipped** (475.65s); `python app.py --selftest` -> **`selftest OK`**; `node --check ui/app.js` -> exit 0; `py_compile app.py` -> exit 0.
- Targeted security tests on `868eaad`: `pytest -q tests/test_web.py tests/test_settings.py` -> **19 passed** (8.71s); `node --check ui/app.js` -> exit 0.
- Full verification on final audited commit + Deepseek GitHub Code Auditor second opinion: recorded in commit & handover after final test run.

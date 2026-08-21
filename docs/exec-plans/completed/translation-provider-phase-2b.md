# Phase 2B — Translation provider

## Status

Completed on `feat/translation-provider` from `2911bd5`.

## Objective

Add a privacy-safe translation-provider boundary, an experimental local NLLB
adapter, versioned API contracts, and an honest web experience without model
downloads, translation fine-tuning, or private corpora.

## Scope

- Provider contracts, explicit language mapping, capability registry and service.
- Local-only NLLB-200 distilled 600M adapter at a pinned revision.
- Translation and capability API routes with bounded input and safe errors.
- Functional `/translate` UI and one-shot transcription hand-off.
- Data-governance skeleton, provider audit and evaluation protocol.
- Synthetic tests only; no ASR training, holdout access or model download.

## Acceptance criteria

- Every external/configuration shape is validated at its boundary.
- Unsupported directions and unavailable weights fail without fallback.
- User text, translation, prompts, paths and exception details are not logged or persisted.
- All six requested directions are labelled experimental, never production-ready.
- Backend and frontend success/failure/timeout/routing paths have synthetic tests.
- `make verify` and the publication/security checks pass in this worktree.
- Commits are staged explicitly and nothing is pushed.

## Progress

- [x] Confirm clean base and feature branch.
- [x] Audit primary provider documentation and language codes.
- [x] Implement provider, mapping, registry and service.
- [x] Add API contracts and routes.
- [x] Connect web translation and transcription hand-off.
- [x] Add governance and evaluation documentation.
- [x] Run all validation and security gates.
- [x] Prepare logical local commits with explicit staging.

## Decisions

- NLLB-200 distilled 600M is the first experimental adapter because its official
  metadata explicitly distinguishes `dyu_Latn`, `bam_Latn`, `fra_Latn` and
  `eng_Latn` and it can run locally.
- The adapter uses `local_files_only=True`; this phase does not authorize a model
  download. Missing local weights are reported as provider unavailable.
- All directions remain experimental pending a dedicated human-reviewed corpus.
- The CC-BY-NC-4.0 research license prevents a production/commercial claim.

## Validation

- `.venv/bin/pytest -q tests/unit/translation tests/unit/services/test_translation_service.py tests/integration/test_translation_api.py`: 20 passed.
- `make verify-fast`: passed; publication audit 267 candidates, harness 45 documents
  and 66 modules, Ruff passed, MyPy passed on 73 source files.
- `make test`: 261 passed with 19 known Gradio deprecation warnings.
- `npm run format:check --prefix web`: passed.
- `npm run lint --prefix web`: passed.
- `npm run typecheck --prefix web`: passed.
- `npm test --prefix web`: 87 passed in 13 files.
- `npm run build --prefix web`: passed; 11 application pages plus the proxy route.
- `npm audit --prefix web --audit-level=high`: 0 vulnerabilities.
- `make verify`: passed.
- `git diff --check`: passed.

No model weight, corpus, private evaluation data, API key, personal path or user
translation was introduced. No model was downloaded or executed.

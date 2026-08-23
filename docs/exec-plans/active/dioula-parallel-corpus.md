# Phase 2D — Validated Dioula parallel corpus

## Status

Implementation complete; final frontend gate unavailable in the current runtime.
Work started 2026-08-23 on `feat/dioula-parallel-corpus`, based on completed
Phase 2C commit `324a72a` while synchronized `main` remains at `5b45cf9`.

## Objective

Deliver a privacy-safe, non-destructive foundation for importing, normalizing,
auditing, reviewing, splitting and freezing licensed French/English–Dioula
parallel text without importing any real corpus or starting fine-tuning.

## Scope

- Public source and license audit with explicit quarantine decisions.
- Canonical pair, provenance, variety and human-review contracts.
- Lightweight normalization, exact/near duplicate detection and quality flags.
- Deterministic document-aware split proposal and immutable local freeze.
- Loopback-only private review UI and aggregate public reporting.
- Synthetic tests and repository documentation.
- No ASR data, real parallel sentences, model training, model download, final
  translation evaluation or capability promotion.

## Acceptance criteria

- Private roots are environment-supplied, outside the repository and fail closed.
- `dyu` never implies Ivorian Dioula without a validated variety label.
- Normalization preserves accents and tones; exact duplicates alone may be
  automatically rejected and near duplicates require review.
- Licenses and provenance are explicit; ambiguous material is quarantined.
- Approved final-test items have competent-speaker review and remain sealed.
- Public reports contain aggregates only and all tests use synthetic text.
- `make verify`, publication audit and `git diff --check` pass.
- Changes are staged explicitly into logical local commits; nothing is pushed.

## Progress

- [x] Verify clean synchronized `main` and create the feature branch.
- [x] Audit candidate sources using authoritative public metadata.
- [x] Implement contracts, pipeline, review UI and freeze protection.
- [x] Add synthetic tests and documentation.
- [ ] Complete the frontend portion of `make verify` on a runtime with Node/npm.
- [x] Create explicit local commits without push.

## Decisions

- Phase 2D branches from Phase 2C because its evaluation contracts are not yet
  merged into `main`; `main` was verified clean and synchronized first.
- No source is downloaded automatically. Public metadata can admit a source for
  later review, but corpus content needs a separate authorized import action.
- FR–DYU is the first campaign. EN–DYU remains supported by the schema but must
  come from direct human or licensed parallel evidence, never automatic pivoting.
- FLORES is evaluation evidence, not training material. Its test content cannot
  enter the new train or validation partitions.
- The gated UVCI Koumankan resource is quarantined until its variety, access
  conditions and possible overlap with the private ASR collection are resolved.

## Validation

- `git fetch origin --prune` — passed; `main == origin/main == 5b45cf9`.
- Source research — completed without corpus download; exact evidence is recorded
  in `docs/translation_data_governance.md`.
- `make -n translation-data-audit`, `make -n translation-data-freeze` and
  `make -n translation-data-review` — passed; runtime wiring is explicit.
- Targeted Phase 2D suite — 16 synthetic tests passed.
- `make verify-fast` — passed: compile, publication audit, harness, Ruff and
  MyPy all succeeded.
- `make verify` outside the sandbox — Python gate passed with 288 tests and 25
  Gradio deprecation warnings; frontend gate could not start because `npm` is
  absent from this execution environment (`Error 127`). No frontend file was
  changed. The complete gate must be rerun on a Node-enabled host before push.
- Local commits — implementation `835d755`, tests `729da8a`, documentation
  commit created as the final Phase 2D change; no push performed.

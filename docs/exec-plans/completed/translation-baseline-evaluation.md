# Phase 2C — Translation baseline evaluation

## Status

Completed on `feat/translation-baseline-evaluation` from merge commit
`5b45cf9`.

## Objective

Build and execute a reproducible, privacy-safe NLLB baseline evaluation for the
six French, English and Dioula directions without using ASR data, training a
model, or promoting any public capability beyond `experimental`.

## Scope

- Validate a canonical JSONL evaluation format and human-review schema.
- Compute corpus BLEU and chrF with a pinned, standard metric implementation.
- Run a pinned local NLLB model against a deterministic FLORES-200 development
  subset stored outside Git.
- Persist private per-item predictions only under ignored local storage.
- Publish aggregate direction summaries, provenance and explicit limitations.
- Keep COMET, BERTScore, optimization and fine-tuning outside this phase.

## Acceptance criteria

- Model, dataset and metric versions are frozen and recorded.
- All six direction datasets are aligned, licensed and hash-addressed.
- No ASR corpus, holdout, prediction or checkpoint is read.
- No source, reference, prediction, reviewer identity or personal path appears
  in public reports or logs.
- Missing/invalid data and unsupported directions fail before model loading.
- Reports contain only aggregates and honest `experimental` decisions.
- Synthetic tests cover metrics, validation, evaluation, reports and privacy.
- The real smoke and benchmark run use CUDA only from the host environment.
- `make verify`, npm audit and publication audit pass before local commits.

## Decisions

- NLLB model: `facebook/nllb-200-distilled-600M`, revision
  `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, CC-BY-NC-4.0.
- Evaluation data: FLORES-200 `dev`, CC-BY-SA-4.0. Its professional translations
  include `fra_Latn`, `eng_Latn` and `dyu_Latn`.
- FLORES was already used to evaluate NLLB, so this run is a reproducibility
  baseline rather than independent external validation.
- A deterministic subset of the aligned `dev` split validates the pipeline;
  `devtest` remains unused for a future frozen evaluation.
- Every direction remains `experimental` regardless of automatic scores.
- Dioula quality requires blinded review by qualified Dioula speakers.

## Progress

- [x] Confirm Phase 2B merge, clean synchronized main and feature branch.
- [x] Audit license, disk, dependency and public-data availability.
- [x] Add data-layout, canonical contracts, metrics, runner and reports.
- [x] Add synthetic unit and integration tests.
- [x] Download only approved pinned model/data to ignored external storage.
- [x] Run host CUDA smoke and baseline evaluation.
- [x] Update documentation and aggregate results.
- [x] Run all repository, frontend and security gates.
- [x] Create explicit local commits without push.

## Validation

- Pinned-model host smoke: CUDA available on NVIDIA GeForce RTX 5070 Ti Laptop
  GPU; model loaded in 6.6064 seconds, one translation completed in 0.6754
  seconds, and peak allocated VRAM was 2,388.51 MiB.
- Frozen benchmark: 600 translations, 100 per direction, zero failures; model
  load 4.6458 seconds, translation 191.1615 seconds, peak allocated VRAM
  2,590.43 MiB.
- Aggregate scores and their interpretation are recorded in
  `docs/translation_baseline_results.md` and `reports/translation/`.
- All direction decisions remain `NOT_EVALUATED`; qualified human review was
  not conducted.
- `make verify-fast`: passed; 48 Markdown documents and 69 Python modules were
  checked, Ruff passed, and MyPy passed over 77 source files.
- `pytest`: 272 passed with 19 known Gradio deprecation warnings.
- `make web-verify`: Prettier, ESLint, TypeScript and production build passed;
  Vitest reported 87 tests passed across 13 files.
- `npm audit --audit-level=high`: 0 vulnerabilities.
- `scripts/audit_repository.py`: passed over 285 publication candidates; the
  largest candidate was the 302,024-byte frontend lockfile.
- `git diff --check`: passed. Public report field/path checks passed, while the
  six evaluation JSONL files and private prediction file remained ignored.
- Implementation and tests were committed separately as `0242467` and
  `ac3b10c`; aggregate results and final documentation use a third local commit.

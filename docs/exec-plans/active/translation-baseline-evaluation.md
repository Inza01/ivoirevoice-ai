# Phase 2C — Translation baseline evaluation

## Status

In progress on `feat/translation-baseline-evaluation` from merge commit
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
- [ ] Add data-layout, canonical contracts, metrics, runner and reports.
- [ ] Add synthetic unit and integration tests.
- [ ] Download only approved pinned model/data to ignored external storage.
- [ ] Run host CUDA smoke and baseline evaluation.
- [ ] Update documentation and aggregate results.
- [ ] Run all repository, frontend and security gates.
- [ ] Create explicit local commits without push.

## Validation

Exact commands, versions, counts, warnings and results will be recorded here
after execution.

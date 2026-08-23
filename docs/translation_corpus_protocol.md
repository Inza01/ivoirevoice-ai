# Validated Dioula parallel-corpus protocol

## Scope and boundaries

This protocol covers private FR/EN–DYU text import, audit, human review, split
proposal and immutable freeze. It does not authorize ASR transcript reuse,
automatic reference generation, model training or final-test evaluation. The ASR
corpus and ASR final holdout are separate and inaccessible to these commands.

Set one external root at runtime:

```bash
IVOIREVOICE_TRANSLATION_CORPUS_DIR=/private/external/translation-corpus
```

The loader rejects a missing root, a nonexistent root and any root inside this
Git repository. The repository contains schemas, configuration, synthetic tests
and aggregate reports only.

## Private layout and contracts

The expected local files are configured in
[`corpus.yaml`](../configs/translation_data/corpus.yaml):

```text
incoming/parallel_pairs.jsonl       received strict records
incoming/data_provenance.jsonl      dataset provenance
working/audited_pairs.jsonl         normalized and flagged records
review/review_events.jsonl          pseudonymous human decisions
reviewed/parallel_pairs.jsonl       review decisions and split proposal
frozen/v0.1/                        immutable private manifests and receipt
```

Each pair stores raw and normalized source/target text, direct language direction,
dataset, exact license, HTTPS URL, provenance ID, country, variety, original and
validated labels, domain, document, license decision, language verification,
review state, reviewer role, scores, quality state, flags, split and SHA-256.
Only direct `fr↔dyu` and `en↔dyu` records are valid; automatic pivoted EN–DYU is
not accepted.

Each provenance entry stores dataset, license, URL, retrieval date, original
labels, normalization, filtering, admission decision and a content fingerprint.
Pair metadata must match that record exactly.

## Reproducible processing

Normalization applies Unicode NFC, trims edges and collapses repeated whitespace.
It preserves accents, tone marks, punctuation, case and both raw strings. Audit
flags empty/invalid input at the boundary, very short/long strings, garbled
encoding, HTML, URL-only or non-language content, high punctuation, identical
source/target, language suspicion and unverified variety.

SHA-256 detects exact pair and content-unit overlap. Source and target duplicates
are counted separately. Near duplicates use character four-gram candidate
indexing followed by a deterministic similarity check. Every row remains in the
audit output; only later exact duplicate copies are automatically rejected. Near
duplicates and ambiguous quality cases require human review.

## Human review

Launch the loopback-only interface after audit:

```bash
make translation-data-review \
  TRANSLATION_CORPUS_DIR=/private/external/translation-corpus
```

It displays source, target, direction, variety, dataset and license and collects
1–5 scores for fidelity, fluency, grammar, naturalness, terminology, completeness
and cultural appropriateness. Decisions are `approved`, `needs_revision` or
`rejected`. The raw reviewer code is used only in memory; persistence contains a
SHA-256 pseudonym, role, UTC timestamp and private comment. Public reports contain
neither comments, IDs nor text.

Apply events explicitly with `make translation-data-apply-reviews`. Unanimous
approval approves a pair; conflicting reviewers require revision/adjudication.
The final test requires at least one competent speaker, linguist or adjudicator.
Two independent reviews are the target and their coverage is reported.

## Splits and final-test seal

Only approved, non-rejected, non-quarantined pairs are eligible. Seed 42 assigns
whole connected groups, so identical content, repeated source or target, one
document and near duplicates cannot cross splits. At 500+ eligible pairs the
target is 80/10/10. Between 30 and 499 pairs, validation and test each target at
least five items. Below 30 pairs the output remains `unassigned` and freeze is
refused rather than manufacturing unreliable holdouts.

`translation-data-freeze` does not create splits. It validates an already
reviewed split, writes all private files through a staging directory, atomically
renames it and creates a `SEALED` final-test receipt with evaluation count zero.
The operation is idempotent only for the identical decision while still sealed;
it refuses partial, changed or consumed freezes. A later evaluation mechanism
must additionally freeze model, preprocessing, decoding and provider before it
can transition this receipt. That evaluation is outside Phase 2D.

## Operator workflow

```bash
make translation-data-import TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-normalize TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-audit TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-deduplicate TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-review TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-apply-reviews TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-split TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-report TRANSLATION_CORPUS_DIR=/private/external/corpus
make translation-data-freeze TRANSLATION_CORPUS_DIR=/private/external/corpus
```

Import/normalize are deterministic derived writes; audit and deduplication flag
rather than destructively delete; split is explicit; freeze never overwrites a
different decision. Command output contains counts and stage state only, never
sentence text or a private path.

## Future fine-tuning gate

Fine-tuning remains forbidden until the admitted corpus has sufficient reviewed
coverage, licenses and consent permit the intended use, development and final
test are frozen, double-review coverage is accepted, and a model/preprocessing/
decoding decision protocol exists. The final test can never tune those choices.

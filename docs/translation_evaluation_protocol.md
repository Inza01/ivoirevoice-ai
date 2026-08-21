# Translation evaluation protocol

## Purpose

This protocol evaluates text translation independently from ASR. It must not use
the ASR corpus, ASR validation set, historical pilot, final holdout, ASR
predictions or ASR checkpoint metadata. The current Phase 2B implementation
computes no translation quality metric.

## Directions

Create separate evidence for each direction:

1. French to English;
2. English to French;
3. French to Dioula;
4. Dioula to French;
5. English to Dioula;
6. Dioula to English.

Results from different directions, domains or selections must never be merged
into one score.

## Data admission

Every source and reference sentence must be explicitly provided, public with a
compatible documented license, or produced and approved by compensated language
experts with recorded consent. No web scraping, ASR transcript reuse, synthetic
Dioula, automatic back-translation or Bambara substitution is allowed in the
initial benchmark.

Private content belongs under the ignored `translation_data/` boundary:

- `raw/`: received material and its provenance record;
- `validated/`: language, orthography, consent and license review;
- `parallel/`: immutable approved source/reference pairs;
- `evaluation/`: private selections, predictions and reviewer records.

Public Git artifacts may report aggregates, dataset cardinalities, licenses and
methodology only. They must not contain sentence text, participant identifiers or
local paths.

## Required record fields

The private manifest should include a random item ID, direction, source/reference
language, domain, source provenance, license/consent status, expert review status,
orthography policy, duplicate hash and split. Real names stay in a separate access-
controlled consent register, never in evaluation exports.

## Validation before splitting

- normalize Unicode to one documented form without deleting the original;
- reject empty, corrupt, duplicated or language-mismatched pairs;
- review punctuation, numbers, named entities, code switching and tone policy;
- verify meaning alignment independently from surface similarity;
- detect near duplicates before splitting;
- confirm Dioula items with qualified Dioula reviewers, not Bambara proxies.

## Development and final test

Freeze a deterministic, hash-addressed split before model comparison. Development
data may support debugging and explicit decisions. The final test is used once for
the frozen provider/configuration and never for prompt changes, decoding changes,
provider selection or threshold tuning. A failed final result is reported as-is.

Keep speakers/authors/documents and near duplicates in only one split when those
grouping identifiers exist. Publish split counts and fingerprints, not content.

## Baseline freeze

Record provider ID, public model ID, exact revision, license, source/target codes,
tokenizer revision, decoding arguments, dependency versions, code commit, device,
seed where applicable and manifest fingerprints. NLLB must use explicit source
and forced target tokens. Any changed provider or decoding configuration is a new
experiment.

## Automatic metrics

Plan the following per direction and aggregate only within the same frozen set:

- corpus BLEU with a recorded SacreBLEU signature;
- chrF/chrF++ because character overlap can complement token-based BLEU;
- COMET only after verifying that the selected checkpoint and languages are
  appropriate and its license permits use;
- BERTScore only after verifying that its encoder meaningfully supports the
  language and orthography.

BLEU alone is insufficient, especially for low-resource Dioula. Report bootstrap
confidence intervals where sample size permits, sentence failure counts, empty
outputs and latency distributions. Do not invent a score when a metric cannot be
run validly.

## Human evaluation

At least two qualified reviewers per Dioula direction independently score each
candidate without seeing provider identity. Use a 1–5 anchored scale for:

- semantic fidelity and preservation of intent;
- grammatical correctness;
- naturalness for the target community;
- terminology and named-entity handling;
- omissions and unjustified additions;
- hallucination or harmful change of meaning.

Also record a binary critical-error flag and a short controlled error category,
not free-form private discussion in public artifacts. Resolve major disagreements
through a third reviewer or adjudication meeting. Report agreement and reviewer
coverage alongside averages.

For French–English, qualified bilingual review remains required for a representative
subset even when automatic metrics are strong.

## Acceptance decision

No universal numeric threshold is fixed before data exists. The review committee
must freeze thresholds and critical-error tolerances using development data before
opening final test results. A direction becomes `available` only when:

- legal/provenance checks pass;
- automatic and human evidence is complete;
- no unacceptable critical-error pattern remains;
- latency/resource limits are documented;
- the exact runtime configuration is frozen and reproducible.

Otherwise it remains `experimental`, becomes `unavailable`, or returns to
`coming_soon`. One strong direction does not promote another direction.

## Fine-tuning gate

Translation fine-tuning is prohibited in Phase 2B. It may be proposed only after
the untouched baseline has been evaluated, an expert-reviewed licensed parallel
corpus exists, development/test splits are frozen and publication rights are
clear. The final test must remain unavailable to training and hyperparameter
selection.

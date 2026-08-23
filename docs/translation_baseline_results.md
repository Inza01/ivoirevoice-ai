# Phase 2C translation baseline results

## Decision

The pinned NLLB baseline ran successfully on six deterministic FLORES-200
`dev` selections. The technical pipeline is reproducible, but linguistic
quality is `NOT_EVALUATED` for every direction because no qualified human
review or frozen acceptance threshold exists. All translation capabilities
remain `experimental`.

## Frozen evidence

- model: `facebook/nllb-200-distilled-600M`;
- revision: `f8d333a098d19b4fd9a8b18f94170487ad3f821d`;
- model license: CC-BY-NC-4.0;
- data: FLORES-200 `dev`, CC-BY-SA-4.0;
- selection: 100 aligned items per direction, SHA-256 ranked with seed 42;
- metrics: SacreBLEU 2.6.0 BLEU (`13a`) and chrF (character order 6,
  word order 0, beta 2);
- run ID: `84c0bb6bba14141e77ecbbdb662f548d87c88189ea05df5e17872abf2bb78cd9`;
- source commit: `ac3b10c98b21e2606e6378a9491387ddf6c4bccf`.

## Aggregate metrics

| Direction | Items | BLEU | chrF | Mean latency | Failures | Human decision |
|---|---:|---:|---:|---:|---:|---|
| French → English | 100 | 46.3120 | 68.6008 | 0.4155 s | 0 | NOT_EVALUATED |
| English → French | 100 | 48.0291 | 70.1322 | 0.3523 s | 0 | NOT_EVALUATED |
| French → Dioula | 100 | 2.1788 | 18.3868 | 0.2803 s | 0 | NOT_EVALUATED |
| Dioula → French | 100 | 5.0011 | 25.1045 | 0.3196 s | 0 | NOT_EVALUATED |
| English → Dioula | 100 | 2.3959 | 19.3756 | 0.2475 s | 0 | NOT_EVALUATED |
| Dioula → English | 100 | 4.8384 | 26.8196 | 0.2947 s | 0 | NOT_EVALUATED |

Automatic metrics show a large gap between French–English and directions that
include Dioula. They are descriptive evidence on this selection, not universal
quality thresholds and not a substitute for expert review.

## Runtime

- GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU;
- CUDA: used;
- model load: 4.6458 seconds;
- 600 sequential translations: 191.1615 seconds;
- peak allocated GPU memory: 2,590.43 MiB.

## Limits and next decision

FLORES was used in the NLLB evaluation ecosystem, so this is a reproducibility
baseline rather than independent external validation. The selection is small,
general-domain and not specific to Ivorian usage. No qualified human review was
conducted, and COMET/BERTScore were not run without a validated evaluator for
all three languages. The NLLB license is non-commercial and its model card does
not support production deployment.

The next evidence-building step is a separately licensed, expert-reviewed
Ivorian Dioula parallel corpus with frozen development and test partitions.
Fine-tuning or capability promotion is premature.

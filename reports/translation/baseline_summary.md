# NLLB translation baseline — aggregate results

- Status: `AUTOMATED_BASELINE_COMPLETE_HUMAN_REVIEW_REQUIRED`
- Model: `facebook/nllb-200-distilled-600M`
- Revision: `f8d333a098d19b4fd9a8b18f94170487ad3f821d`
- Model license: `CC-BY-NC-4.0`
- Dataset: FLORES-200 `dev`
- Dataset license: `CC-BY-SA-4.0`
- Dataset archive SHA-256: `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`
- Run ID: `84c0bb6bba14141e77ecbbdb662f548d87c88189ea05df5e17872abf2bb78cd9`

| Direction | Count | BLEU | chrF | Mean latency (s) | Human review |
| --- | ---: | ---: | ---: | ---: | --- |
| FR → EN | 100 | 46.3120 | 68.6008 | 0.4155 | NOT_CONDUCTED |
| EN → FR | 100 | 48.0291 | 70.1322 | 0.3523 | NOT_CONDUCTED |
| FR → DYU | 100 | 2.1788 | 18.3868 | 0.2803 | NOT_CONDUCTED |
| DYU → FR | 100 | 5.0011 | 25.1045 | 0.3196 | NOT_CONDUCTED |
| EN → DYU | 100 | 2.3959 | 19.3756 | 0.2475 | NOT_CONDUCTED |
| DYU → EN | 100 | 4.8384 | 26.8196 | 0.2947 | NOT_CONDUCTED |

## Performance

- Model load: 4.6458 seconds
- Total translation: 191.1615 seconds
- Peak allocated GPU memory: 2590.43 MiB

## Decision

Automatic metrics are measured, but every direction remains `EXPERIMENTAL` and
`NOT_EVALUATED` for quality until thresholds and qualified human review are frozen.

## Limitations

- FLORES-200 was used in the original NLLB evaluation and is not independent evidence.
- The development subset is small and automatic scores have no frozen quality threshold.
- No qualified human review has been completed for any direction.
- All public capabilities remain experimental.
- The model license is non-commercial and the model card excludes production use.

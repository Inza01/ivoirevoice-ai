# Translation data boundary

This directory contains only the empty governance structure for future,
separately licensed translation evaluation data. No ASR corpus, user text,
parallel sentence, human reference or private evaluation item belongs in Git.

- `raw/`: received source material before review;
- `validated/`: linguistically and legally reviewed material;
- `parallel/`: approved aligned sentence pairs;
- `evaluation/`: private development/test selections and individual outputs.

Each subdirectory ignores all content. Public reports may contain aggregates
only.

Phase 2C uses the following strict JSONL fields under `evaluation/<direction>/`:
`id`, `source_language`, `target_language`, `source_text`, `reference_text`,
`license` and `source`. The six direction files and the `_private/` prediction
and review outputs are ignored. Only deterministic hashes, counts and aggregate
metrics are publishable.

Phase 2D uses the external root named by
`IVOIREVOICE_TRANSLATION_CORPUS_DIR`; its contracts, review workflow and sealed
split policy are documented in
[`docs/translation_corpus_protocol.md`](../docs/translation_corpus_protocol.md).
No real parallel pair has been imported into Git.

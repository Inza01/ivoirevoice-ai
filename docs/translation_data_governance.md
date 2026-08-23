# Dioula parallel-data governance

## Decision

Phase 2D establishes a corpus factory, not a corpus release. No sentence was
downloaded or imported during this phase. A public catalogue entry is evidence
to investigate; it is never an automatic authorization to train, redistribute
or publish. Ambiguous material is `quarantined` until written terms, variety and
provenance have all been reviewed.

`dyu` is the ISO language code, not proof that a record represents Ivorian
Dioula. Every admitted pair retains the original label and one validated variety:
`ivoirian_dioula`, `burkina_jula` or `unknown_manding`. Unknown varieties are
never silently merged with the Ivorian campaign.

## Source audit

The machine-readable matrix is
[`configs/translation_data/sources.yaml`](../configs/translation_data/sources.yaml).
The decisions below reflect the public evidence checked on 2026-08-23.

| Source | Label / variety evidence | License | Commercial / redistribution | Parallel availability | Quality and recommended use |
|---|---|---|---|---|---|
| [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) | `dyu_Latn`; region not established | CC-BY-SA-4.0 | yes / yes, with attribution and share-alike | FR–DYU and EN–DYU | Professional benchmark. Evaluation only; its test sentences cannot enter training. |
| [NLLB Multi Domain](https://github.com/facebookresearch/flores/tree/main/nllb_md) | `dyu_Latn`; region undocumented | CC-BY-NC-4.0 | no / yes under license | EN–DYU verified in catalogue | Professional news, health and chat. Isolated non-commercial research candidate. |
| [Koumankan4Dyula](https://huggingface.co/datasets/uvci/Koumankan_mt_dyu_fr) | Card says Dioula–French; metadata also says Bambara; Ivorian claim unverified | CC-BY-SA-4.0 plus gated access | conditional / conditional | FR–DYU claimed | `QUARANTINED`: resolve access terms, variety and possible private-ASR overlap first. |
| [Tatoeba](https://tatoeba.org/en/downloads) | contributor labels; region unknown | CC-BY-2.0-FR or per-item CC0 | yes / yes with per-item attribution | exact DYU inventory unverified | Community quality. Research lead requiring inventory, attribution and expert review. |
| [OPUS](https://opus.nlpl.eu/corpora) | corpus-dependent labels | corpus-specific | conditional / conditional | unknown | Catalogue, not one dataset or license. Audit every upstream corpus separately. |
| [bible-uedin](https://opus.nlpl.eu/datasets/bible-uedin) | Ivorian DYU availability unverified | OPUS metadata says CC0; upstream disclaimer applies | nominally yes / yes | unknown | Religious domain. Quarantine until upstream rights and variety are confirmed. |
| JW300 (legacy OPUS listing) | legacy multilingual labels | unclear | no / no pending proof | unknown | Religious alignments. Do not import without written rights clarification. |
| [Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) | project-dependent | usually CC-BY-SA-4.0, with exceptions | yes / yes under applicable terms | not inherently parallel | Possible attributed French prompts; translations must be created and reviewed by humans. |
| [Masakhane catalogue](https://github.com/masakhane-io/masakhane-community/blob/master/list-of-datasets.md) | dataset-dependent | dataset-specific | conditional / conditional | no direct pair verified | Partnership and discovery lead; audit each upstream source independently. |
| [ELRA](https://catalog.elra.info/en-us/) and [LDC](https://catalog.ldc.upenn.edu/) | catalogue-dependent | often paid or restricted | conditional / conditional | no direct pair verified | Contact catalogues; availability never implies redistribution rights. |
| [Ivorian academic resources](https://insaac.edu.ci/revue_sankofa/SANKOFA_N_18_JUIN_2020.pdf) | locally relevant Dioula/Jula | no reusable corpus license verified | no / no | potential FR–DYU | Pursue an institutional agreement; no extraction is authorized. |
| [Ivorian lexicon examples](https://dyu-lex.coastsystems.net/about) | source-specific variety evidence | no machine-readable reuse license verified | no / no | lexical examples only | Terminology lead after permission; never bulk-scrape. |
| IvoireVoice expert campaign | direct FR–DYU with per-pair variety review | contributor agreement not yet executed | no / no until signed | FR–DYU planned | Preferred acquisition route, but still blocked on consent, rights and reviewer operations. |

The [FLORES repository](https://github.com/facebookresearch/flores) also keeps
`dyu_Latn` distinct from `bam_Latn`. NLLB Seed documents Bambara but does not
provide a direct `dyu_Latn` seed corpus, so it is not treated as Dioula data.

## Admission policy

Each private pair names a registry source and repeats its exact license and HTTPS
provenance URL. The importer admits only an explicit `admitted_commercial` or
`admitted_noncommercial_research` status and verifies the corresponding
`commercial_safe` or `noncommercial_only` decision. Evaluation-only, lead and
quarantined sources fail closed.

Commercial compatibility is tracked per pair and independently from the model.
The CC-BY-NC NLLB baseline does not determine ownership of a separately created
corpus. A future commercial path requires contributor agreements or sources whose
commercial, derivative and redistribution permissions have been reviewed, plus a
separately suitable model license. This document is engineering governance, not
legal advice.

## Recommended acquisition route

Prioritize direct French–Ivorian-Dioula creation across daily conversation,
education, health, agriculture, commerce, transport, administration, technology
and culture. A competent speaker translates the French prompt; a second reviewer
checks meaning and naturalness; disagreements go to adjudication. An LLM may aid
terminology exploration but can never supply an unreviewed reference.

Quality targets are progressive: 500–1,000 approved pairs for a pilot, 5,000 for
an MVP corpus, 20,000+ for a serious training study, and 50,000+ long term. These
are planning thresholds, not reasons to accept weak or improperly licensed data.

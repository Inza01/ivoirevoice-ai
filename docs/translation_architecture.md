# Translation provider architecture

## Status and scope

Phase 2B adds a provider-neutral translation foundation and one local research
adapter. It does not validate translation quality, download weights, fine-tune a
model, collect a corpus, or make a production claim. All six public directions
remain `experimental` until the separate protocol in
[translation_evaluation_protocol.md](translation_evaluation_protocol.md) is completed.

The frozen ASR model, ASR metrics, private corpus and final holdout are outside
this boundary.

## Provider audit

Audit date: 2026-08-21. Support means an explicit provider code or pair in a
primary source; it does not mean acceptable Ivorian Dioula quality.

| Candidate | FR↔EN | Dioula (`dyu`) | Offline | Decision |
| --- | --- | --- | --- | --- |
| NLLB-200 distilled 600M | explicit | explicit `dyu_Latn` | yes | first experimental adapter |
| M2M100 | explicit | absent from its 100-code tokenizer list | yes | reject for Dioula |
| Marian / OPUS-MT | pair-specific models exist | no reviewed direct model | yes | possible FR↔EN comparator |
| SeamlessM4T v2 | text source/target for `fra` and `eng` | absent from published list | yes, much larger | reject for Dioula |
| local general LLM | model-dependent | no verified baseline | yes | not integrated |
| external LLM API | model-dependent | no verified baseline | no | not integrated; privacy/cost risk |
| dictionary / hybrid | only with reviewed resources | requires expert lexicon and grammar | yes | future aid, not a fallback translator |

Primary evidence:

- [NLLB-200 600M model card](https://huggingface.co/facebook/nllb-200-distilled-600M)
  says research use, single sentences, input at most 512 training tokens, no
  production/certified/document translation, and CC-BY-NC-4.0.
- [Pinned NLLB repository metadata](https://huggingface.co/api/models/facebook/nllb-200-distilled-600M)
  records revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` and lists both
  `bam_Latn` and `dyu_Latn` separately.
- [Transformers M2M100 tokenizer source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/m2m_100/tokenization_m2m_100.py)
  lists `fr` and `en` but not `dyu`.
- [OPUS-MT English–French model card](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fr)
  documents a pair-specific Marian model; it is not evidence for Dioula.
- [SeamlessM4T v2 model card](https://huggingface.co/facebook/seamless-m4t-v2-large)
  publishes `fra` and `eng` text support but no `dyu` entry.

Dioula and Bambara are never substituted. A model that supports `bam` but not
`dyu` is unsupported for an IvoireVoice Dioula direction.

## Selected baseline

`facebook/nllb-200-distilled-600M` is the smallest credible single-model local
prototype with an explicit `dyu_Latn` token. Its revision is pinned. The adapter
sets `local_files_only=True`, so API startup performs no network request and a
translation fails with `translation_provider_unavailable` when approved local
weights are absent.

This choice has two hard limitations:

1. the CC-BY-NC-4.0 license and research-only model card prevent a production or
   commercial deployment claim;
2. token presence is not quality evidence. Direct Dioula support is declared,
   while actual quality remains unmeasured.

No model weight is included in Git. An operator may point to an already reviewed
local copy through `IVOIREVOICE_TRANSLATION_MODEL_PATH`, or to an external cache
through `IVOIREVOICE_TRANSLATION_MODEL_CACHE_DIR`. Both values stay private.

## Package boundary

```text
web /translate
    │ same-origin, allowlisted JSON
    ▼
FastAPI translation_routes
    │ bounded request + timeout + safe errors
    ▼
TranslationService
    │ exact capability resolution + process lock
    ▼
TranslationProvider
    ├── LocalTranslationProvider -> NLLB adapter
    └── ExternalTranslationProvider -> future, not implemented
```

`ivoirevoice.translation` contains framework-neutral contracts, mappings,
capabilities and provider adapters. `ivoirevoice.services` owns orchestration and
serialization. `ivoirevoice.api` owns HTTP concerns. The web client consumes only
runtime-validated public contracts. No translation package imports training,
evaluation, data or ASR model packages.

## Provider contract

Every provider exposes stable public metadata, exact directions and this lifecycle:

```python
load()
translate(text, source_language, target_language) -> TranslationResult
unload()
```

`TranslationResult` contains only translated text, canonical languages, public
provider/model IDs, completion status and latency. It never contains local paths,
credentials, prompts or internal exceptions. Local and external providers share
the same port; external credentials must eventually come from server-side
environment variables only.

## Language mapping

The mapping has one source of truth in `translation/languages.py`:

| IvoireVoice | NLLB | M2M100 | Marian generic audit |
| --- | --- | --- | --- |
| `fr` | `fra_Latn` | `fr` | `fr` |
| `en` | `eng_Latn` | `en` | `en` |
| `dyu` | `dyu_Latn` | unsupported | unsupported |

Provider mappings are never inferred and there is no pivot or Bambara fallback.

## Capability registry

Each `(source, target)` pair resolves to exactly one provider and public status.
Duplicate pairs, same-language pairs, unknown languages and unmapped provider
codes fail configuration loading. `coming_soon` and `unavailable` entries cannot
be executed. The current six NLLB directions are all `experimental`:

- `fr -> en`, `en -> fr`;
- `fr -> dyu`, `dyu -> fr`;
- `en -> dyu`, `dyu -> en`.

This is a capability statement, not a quality result.

## Runtime and resource policy

The API reads provider metadata at startup but loads no weights. One process-local
lock serializes translation jobs. Each request constructs, loads, translates and
unloads one provider. NLLB decoding uses explicit source and forced target tokens,
beam size four, at most 512 input tokens and 512 new tokens. No sampling, prompt,
post-correction or silent fallback is used.

The public input limit is 2,000 Unicode characters and the timeout is 30 seconds.
The FastAPI middleware and Next proxy both require a bounded `Content-Length`.
Cancellation stops waiting for a response; Python threads cannot forcibly stop an
already running model call, which is recorded as technical debt. The process must
remain single-worker for predictable local GPU/CPU memory.

## HTTP contracts

`GET /api/v1/translation-capabilities` returns exact directions, provider IDs,
statuses and the character limit without loading a provider.

`POST /api/v1/translations` accepts only:

```json
{"text":"...","source_language":"fr","target_language":"en"}
```

Successful output contains a generated request ID, `completed`, canonical
languages, translated text, public provider/model IDs, reliability,
`experimental`, and processing seconds. There is no GET resource because the MVP
does not persist translations.

Stable public failures include `translation_direction_unavailable`,
`translation_provider_unavailable`, `text_too_long`, `translation_timeout` and
`translation_failed`. Raw provider messages never cross the boundary.

## Privacy and security

- Source text and translated text exist only in request/response memory.
- Neither is written to a database, artifact, report or log.
- Logs contain request ID, public provider ID, canonical languages, status,
  duration and a safe error code only.
- The transcription hand-off uses one session-storage value, removes it on first
  read and never places transcription text in the URL.
- The Next proxy is same-origin, path/method allowlisted, request/response bounded,
  timeout-limited and strips upstream messages.
- Translation weights, caches and all translation datasets are ignored by Git.
- This local trusted-operator MVP has no authentication or rate limiting and must
  not be exposed to the Internet.

## Operating the prototype

No download command is part of this phase. After separately reviewing the model
license and obtaining an approved local model copy:

```bash
export IVOIREVOICE_TRANSLATION_MODEL_PATH=/path/outside/repository/nllb-model
make api
make web
```

The default device remains CPU for portability. Changing runtime device or model
availability is an operator decision and requires a real local smoke test. A
successful synthetic test proves contracts only, not translation quality.

## Future providers

An external adapter must add secret handling, egress consent, contractual data
retention review, quotas, retry policy, rate limiting and provider-specific
evaluation before activation. A dictionary/hybrid provider must use an explicitly
licensed, expert-reviewed lexicon and must never masquerade as sentence-level
translation. Translation fine-tuning is a separate approved phase after baseline
evaluation and corpus governance.

# Security and privacy contract

## Protected assets

- speaker audio and metadata;
- full manifests and individual transcriptions;
- per-sample references and predictions;
- manual listening annotations;
- checkpoints, optimizer state and model caches;
- credentials, tokens, cookies and personal local paths.

These assets remain outside Git and are supplied through validated environment
variables. The repository contains only synthetic fixtures and reviewed
aggregates.

## Trust boundaries

1. Environment variables provide external roots.
2. Configuration loaders reject missing, malformed or unsafe values.
3. Data pipelines derive relative paths and pseudonymous identifiers.
4. UI and export services remove private paths.
5. Publication checks reject forbidden paths, suffixes and credential
   patterns.
6. The Phase 2 `web/` Foundation calls only a same-origin proxy contract; its
   FastAPI origin is server-only and never exposed through `NEXT_PUBLIC_*`.
7. The Phase 2A transcription flow sends audio only through the allowlisted
   same-origin proxy to the versioned FastAPI adapter. The browser never sees
   the private backend origin or a checkpoint path.
8. Uploaded audio is written under a random internal name in a private
   temporary directory, validated, processed once and deleted immediately.
9. Phase 2B translation accepts bounded JSON through an allowlisted route,
   resolves one exact provider direction and retains neither input nor output.
10. Phase 2C translation evaluation reads only its dedicated licensed text
    boundary; it cannot resolve ASR corpus, checkpoint or final-holdout roots.
11. Phase 2D resolves its corpus through one external root, admits only
    registry-approved sources, stores reviewer codes as hashes and writes only
    aggregate public reports. Its test receipt is created `SEALED` and cannot
    be opened by any Phase 2D command.

## Required controls

- Run `make audit-repository` before staging publication changes.
- Run `make verify` before handoff.
- Never use the validation or test split as training data.
- Never enable Gradio public sharing in repository defaults.
- Never download or publish the private pilot or final checkpoint automatically.
- Keep detailed predictions under `IVOIREVOICE_ARTIFACTS_DIR`.
- Never persist per-sample references, predictions, speaker identifiers or
  audio paths from the one-time final holdout, even under the private artifact
  root; only aggregate counters are allowed.
- Treat `EVALUATION_IN_PROGRESS`, `EVALUATED` and
  `EVALUATION_FAILED_AFTER_ACCESS` as irreversible holdout-consumption states.
- Rotate a credential immediately if a real secret enters Git history; do not
  rewrite history without explicit authorization.
- Accept only WAV, MP3, FLAC or OGG whose extension, declared MIME, binary
  signature and decoded container agree; reject empty, non-finite, oversized
  or longer-than-30-second audio.
- Keep the web-ASR runtime at one Uvicorn worker and one active inference per
  process so concurrent requests cannot retain several models in VRAM.
- Log only generated request IDs, public model IDs, language, status, safe
  error code and duration; never log audio, filename, path or transcription.
- Keep `IVOIREVOICE_API__AUDIO_RETENTION=delete_immediately`; any other
  retention policy requires a new privacy and consent review.
- Keep translation source text, output text and model prompts out of logs,
  databases, reports and telemetry; log only request ID, canonical direction,
  public provider ID, status, duration and safe error code.
- Keep translation weights and caches outside Git. The NLLB adapter must use
  its pinned revision with `local_files_only=True`; no API request may trigger a
  model download.
- Keep translation source/reference pairs, per-item predictions and reviewer
  records under ignored `translation_data/` storage. Public evaluation reports
  may contain only reviewed aggregates, fingerprints, provenance and counts.
- Keep the validated parallel corpus entirely outside the repository through
  `IVOIREVOICE_TRANSLATION_CORPUS_DIR`; do not copy it into the ignored tree as
  a convenience. Quarantined or evaluation-only sources cannot pass import.
- Treat the one-shot browser transcription hand-off as ephemeral: store it in
  session storage only, remove it on first read and never put text in a URL.

## Review triggers

Require human review for changes to:

- data licensing, consent or retention;
- split assignments or final-holdout access;
- public networking, authentication or deployment;
- checkpoint distribution;
- secret-handling and publication rules.

The threat model assumes a trusted local operator. The MVP is not hardened for
untrusted public uploads or internet-facing deployment.

The Phase 2A upload path adds content sniffing and immediate deletion but does
not change that threat model. Public deployment remains blocked until
authentication, authorization, rate limiting, abuse controls, explicit CORS
where needed and production privacy-safe observability have been implemented
and reviewed. The current same-origin proxy buffers a bounded multipart body
and is acceptable only for the local MVP.

The same local-only threat model applies to translation. The NLLB model card is
research-only and CC-BY-NC-4.0, translation quality is not yet validated, and
the process lock is not cross-worker. External providers require a separate
review of secrets, consent, egress, retention and contracts before use.

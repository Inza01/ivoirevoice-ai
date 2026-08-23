"""Operate the private Dioula parallel-corpus pipeline without printing text."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from ivoirevoice.data.translation_corpus.contracts import LicenseDecision, ParallelPair
from ivoirevoice.data.translation_corpus.freeze import freeze_parallel_corpus
from ivoirevoice.data.translation_corpus.pipeline import (
    aggregate_summary,
    apply_review_events,
    audit_pairs,
    find_near_duplicate_groups,
    import_raw_pairs,
    propose_splits,
    read_canonical_pairs,
    read_provenance,
    write_canonical_pairs,
    write_public_report,
)
from ivoirevoice.data.translation_corpus.review import load_review_events
from ivoirevoice.data.translation_corpus.settings import (
    SourceAuditEntry,
    TranslationCorpusSettings,
    load_source_registry,
    load_translation_corpus_settings,
)
from ivoirevoice.exceptions import ConfigError

DEFAULT_CONFIG = Path("configs/translation_data/corpus.yaml")
ADMITTED_SOURCE_STATUSES = frozenset(
    {"admitted_commercial", "admitted_noncommercial_research"}
)


def _validate_source_admission(
    settings: TranslationCorpusSettings,
    sources: Sequence[SourceAuditEntry],
) -> None:
    pairs = import_raw_pairs(settings.incoming_pairs_path)
    by_name = {source.name: source for source in sources}
    for pair in pairs:
        source = by_name.get(pair.source_dataset)
        if source is None:
            raise ConfigError("Une source du fichier privé est absente de la matrice publique.")
        if source.status not in ADMITTED_SOURCE_STATUSES:
            raise ConfigError(
                f"La source '{source.id}' n'est pas admise à l'import de corpus."
            )
        if pair.source_license != source.license or pair.source_url != source.source_url:
            raise ConfigError(
                f"La licence ou l'URL de la source '{source.id}' ne correspond pas à l'audit."
            )
        expected_decision = (
            LicenseDecision.COMMERCIAL_SAFE
            if source.status == "admitted_commercial"
            else LicenseDecision.NONCOMMERCIAL_ONLY
        )
        if pair.license_decision is not expected_decision:
            raise ConfigError(
                f"La décision de licence de la source '{source.id}' ne correspond pas à l'audit."
            )


def _load_inputs(
    settings: TranslationCorpusSettings,
    sources: Sequence[SourceAuditEntry],
) -> tuple[ParallelPair, ...]:
    _validate_source_admission(settings, sources)
    return import_raw_pairs(settings.incoming_pairs_path)


def _emit(stage: str, summary: dict[str, object]) -> None:
    safe = {
        "stage": stage,
        "pair_count": summary.get("pair_count", 0),
        "status": summary.get("status", "COMPLETED"),
    }
    print(json.dumps(safe, sort_keys=True))


def _run_import(
    settings: TranslationCorpusSettings,
    sources: Sequence[SourceAuditEntry],
) -> None:
    pairs = _load_inputs(settings, sources)
    write_canonical_pairs(settings.audited_pairs_path, pairs)
    _emit("import", aggregate_summary(pairs))


def _run_audit(
    settings: TranslationCorpusSettings,
    sources: Sequence[SourceAuditEntry],
    *,
    stage: str = "audit",
) -> None:
    pairs = _load_inputs(settings, sources)
    provenance = read_provenance(settings.incoming_provenance_path)
    result = audit_pairs(pairs, provenance, settings)
    write_canonical_pairs(settings.audited_pairs_path, result.pairs)
    write_public_report(settings.public_report_directory, result.summary)
    _emit(stage, result.summary)


def _run_apply_reviews(settings: TranslationCorpusSettings) -> None:
    pairs = read_canonical_pairs(settings.audited_pairs_path)
    events = load_review_events(settings.review_events_path)
    reviewed = apply_review_events(pairs, events)
    write_canonical_pairs(settings.reviewed_pairs_path, reviewed)
    summary = aggregate_summary(reviewed)
    write_public_report(settings.public_report_directory, summary)
    _emit("apply-reviews", summary)


def _run_split(settings: TranslationCorpusSettings) -> None:
    pairs = read_canonical_pairs(settings.reviewed_pairs_path)
    groups = find_near_duplicate_groups(pairs, settings.near_duplicate_threshold)
    result = propose_splits(pairs, settings, groups)
    if result.strategy in {
        "review_only_too_small_to_freeze",
        "groups_prevent_reliable_split",
    }:
        raise ConfigError(
            "Corpus trop petit pour un split fiable; poursuivre la revue sans geler le test."
        )
    write_canonical_pairs(settings.reviewed_pairs_path, result.pairs)
    summary = aggregate_summary(result.pairs, groups)
    summary["split_strategy"] = result.strategy
    write_public_report(settings.public_report_directory, summary)
    _emit("split", summary)


def _run_freeze(settings: TranslationCorpusSettings) -> None:
    pairs = read_canonical_pairs(settings.reviewed_pairs_path)
    provenance = read_provenance(settings.incoming_provenance_path)
    groups = find_near_duplicate_groups(pairs, settings.near_duplicate_threshold)
    result = freeze_parallel_corpus(pairs, provenance, settings, near_duplicate_groups=groups)
    write_public_report(settings.public_report_directory, result.public_summary)
    _emit("freeze-idempotent" if result.idempotent else "freeze", result.public_summary)


def _run_report(settings: TranslationCorpusSettings) -> None:
    source = (
        settings.reviewed_pairs_path
        if settings.reviewed_pairs_path.is_file()
        else settings.audited_pairs_path
    )
    pairs = read_canonical_pairs(source)
    groups = find_near_duplicate_groups(pairs, settings.near_duplicate_threshold)
    summary = aggregate_summary(pairs, groups)
    write_public_report(settings.public_report_directory, summary)
    _emit("report", summary)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "import",
            "normalize",
            "audit",
            "deduplicate",
            "apply-reviews",
            "split",
            "freeze",
            "report",
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_translation_corpus_settings(args.config)
    sources = load_source_registry(settings.source_registry_path)
    if args.stage in {"import", "normalize"}:
        _run_import(settings, sources)
    elif args.stage in {"audit", "deduplicate"}:
        _run_audit(settings, sources, stage=args.stage)
    elif args.stage == "apply-reviews":
        _run_apply_reviews(settings)
    elif args.stage == "split":
        _run_split(settings)
    elif args.stage == "freeze":
        _run_freeze(settings)
    else:
        _run_report(settings)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except ConfigError as exc:
        digest = hashlib.sha256(str(exc).encode()).hexdigest()[:12]
        raise SystemExit(f"Translation corpus stage refused (error {digest}).") from exc

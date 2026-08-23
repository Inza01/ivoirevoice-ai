"""Immutable private freeze and sealed translation final-test receipt."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ivoirevoice.data.translation_corpus.contracts import (
    LicenseDecision,
    ParallelPair,
    ProvenanceRecord,
    QualityStatus,
    ReviewerRole,
    ReviewStatus,
    SplitName,
)
from ivoirevoice.data.translation_corpus.pipeline import (
    aggregate_summary,
    validate_split_integrity,
)
from ivoirevoice.data.translation_corpus.settings import TranslationCorpusSettings
from ivoirevoice.exceptions import ConfigError

COMPETENT_TEST_ROLES = frozenset(
    {
        ReviewerRole.COMPETENT_SPEAKER,
        ReviewerRole.LINGUIST,
        ReviewerRole.ADJUDICATOR,
    }
)


@dataclass(frozen=True, slots=True)
class FreezeResult:
    """Private freeze metadata and a publication-safe aggregate summary."""

    dataset_fingerprint: str
    final_test_fingerprint: str
    counts: dict[str, int]
    public_summary: dict[str, Any]
    idempotent: bool


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
    temporary.replace(path)


def _private_manifest_payload(pairs: Sequence[ParallelPair]) -> str:
    return "".join(
        _canonical_json(pair.to_dict()) + "\n" for pair in sorted(pairs, key=lambda row: row.id)
    )


def _validate_freeze_inputs(
    pairs: Sequence[ParallelPair],
    provenance: Sequence[ProvenanceRecord],
    settings: TranslationCorpusSettings,
    near_duplicate_groups: Sequence[Sequence[str]],
) -> None:
    if not pairs:
        raise ConfigError("Aucune paire approuvée ne peut être gelée.")
    validate_split_integrity(pairs, near_duplicate_groups)
    present_splits = {pair.split for pair in pairs}
    if present_splits != {SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST}:
        raise ConfigError("Le gel exige des splits train, validation et test non vides.")
    provenance_ids = {record.id for record in provenance}
    if missing := sorted({pair.provenance_id for pair in pairs} - provenance_ids):
        raise ConfigError(f"Provenance manquante pour {len(missing)} paire(s).")
    for pair in pairs:
        if pair.review_status is not ReviewStatus.APPROVED:
            raise ConfigError("Toutes les paires gelées doivent être approved.")
        if pair.license_decision is LicenseDecision.QUARANTINED:
            raise ConfigError("Une paire de licence quarantined ne peut pas être gelée.")
        if pair.quality_status is QualityStatus.REJECTED:
            raise ConfigError("Une paire rejetée ne peut pas être gelée.")
        if pair.split is SplitName.TEST and (
            pair.review_count < settings.required_test_review_count
            or pair.reviewer_role not in COMPETENT_TEST_ROLES
        ):
            raise ConfigError(
                "Chaque paire test exige au moins une revue par un locuteur compétent."
            )


def freeze_parallel_corpus(
    pairs: Sequence[ParallelPair],
    provenance: Sequence[ProvenanceRecord],
    settings: TranslationCorpusSettings,
    *,
    near_duplicate_groups: Sequence[Sequence[str]] = (),
) -> FreezeResult:
    """Freeze private text atomically and initialize an immutable SEALED receipt."""

    _validate_freeze_inputs(pairs, provenance, settings, near_duplicate_groups)
    ordered = tuple(sorted(pairs, key=lambda row: row.id))
    payload = _private_manifest_payload(ordered)
    dataset_fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    test_pairs = tuple(pair for pair in ordered if pair.split is SplitName.TEST)
    final_test_fingerprint = hashlib.sha256(
        _private_manifest_payload(test_pairs).encode()
    ).hexdigest()
    counts = dict(sorted(Counter(pair.split.value for pair in ordered).items()))
    policy = {
        "dataset_version": settings.dataset_version,
        "schema_version": settings.schema_version,
        "seed": settings.seed,
        "required_test_review_count": settings.required_test_review_count,
        "preferred_test_review_count": settings.preferred_test_review_count,
    }
    decision_fingerprint = _sha256(
        {
            "dataset_fingerprint": dataset_fingerprint,
            "final_test_fingerprint": final_test_fingerprint,
            "counts": counts,
            "policy": policy,
        }
    )
    metadata_path = settings.frozen_directory / "freeze_manifest.json"
    receipt_path = settings.frozen_directory / "final_test_receipt.json"
    if settings.frozen_directory.exists():
        if not metadata_path.is_file() or not receipt_path.is_file():
            raise ConfigError("Le répertoire gelé est incomplet; remplacement refusé.")
        try:
            existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            existing_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ConfigError("Impossible de valider le gel existant.") from exc
        if (
            existing_metadata.get("decision_fingerprint") != decision_fingerprint
            or existing_receipt.get("state") != "SEALED"
            or existing_receipt.get("final_test_fingerprint") != final_test_fingerprint
        ):
            raise ConfigError(
                "Un gel différent ou un test déjà consommé existe; écrasement refusé."
            )
        summary = aggregate_summary(ordered, near_duplicate_groups)
        summary.update(
            {
                "dataset_version": settings.dataset_version,
                "dataset_fingerprint": dataset_fingerprint,
                "final_test_sealed": True,
                "double_review_target_met": all(
                    pair.review_count >= settings.preferred_test_review_count
                    for pair in test_pairs
                ),
            }
        )
        return FreezeResult(
            dataset_fingerprint=dataset_fingerprint,
            final_test_fingerprint=final_test_fingerprint,
            counts=counts,
            public_summary=summary,
            idempotent=True,
        )
    settings.frozen_directory.parent.mkdir(parents=True, exist_ok=True)
    provenance_payload = "".join(
        _canonical_json(record.to_dict()) + "\n"
        for record in sorted(provenance, key=lambda row: row.id)
    )
    frozen_at = datetime.now(UTC).isoformat()
    metadata: Mapping[str, Any] = {
        "schema_version": 1,
        "status": "FROZEN",
        "dataset_version": settings.dataset_version,
        "dataset_fingerprint": dataset_fingerprint,
        "final_test_fingerprint": final_test_fingerprint,
        "decision_fingerprint": decision_fingerprint,
        "counts": counts,
        "policy": policy,
        "frozen_at_utc": frozen_at,
        "contains_private_text": True,
        "publication_allowed": False,
    }
    receipt: Mapping[str, Any] = {
        "schema_version": 1,
        "state": settings.final_test_initial_state,
        "dataset_fingerprint": dataset_fingerprint,
        "final_test_fingerprint": final_test_fingerprint,
        "test_count": len(test_pairs),
        "evaluation_count": 0,
        "sealed_at_utc": frozen_at,
        "allowed_after_model_freeze_only": True,
    }
    with tempfile.TemporaryDirectory(
        dir=settings.frozen_directory.parent,
        prefix=f".{settings.frozen_directory.name}.staging.",
    ) as temporary_directory:
        staging = Path(temporary_directory)
        for split in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST):
            split_rows = tuple(pair for pair in ordered if pair.split is split)
            _atomic_text(
                staging / f"{split.value}.jsonl",
                _private_manifest_payload(split_rows),
            )
        _atomic_text(staging / "parallel_pairs.jsonl", payload)
        _atomic_text(staging / "data_provenance.jsonl", provenance_payload)
        _atomic_text(
            staging / metadata_path.name,
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        )
        _atomic_text(
            staging / receipt_path.name,
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        )
        staging.replace(settings.frozen_directory)
    summary = aggregate_summary(ordered, near_duplicate_groups)
    summary.update(
        {
            "dataset_version": settings.dataset_version,
            "dataset_fingerprint": dataset_fingerprint,
            "final_test_sealed": True,
            "double_review_target_met": all(
                pair.review_count >= settings.preferred_test_review_count for pair in test_pairs
            ),
        }
    )
    return FreezeResult(
        dataset_fingerprint=dataset_fingerprint,
        final_test_fingerprint=final_test_fingerprint,
        counts=counts,
        public_summary=summary,
        idempotent=False,
    )

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ivoirevoice.data.translation_corpus.contracts import (
    LanguageVariety,
    LanguageVerification,
    LicenseDecision,
    ParallelPair,
    ProvenanceRecord,
    QualityStatus,
    ReviewerRole,
    ReviewEvent,
    ReviewStatus,
    SplitName,
)
from ivoirevoice.data.translation_corpus.freeze import freeze_parallel_corpus
from ivoirevoice.data.translation_corpus.pipeline import (
    apply_review_events,
    audit_pairs,
    find_near_duplicate_groups,
    import_raw_pairs,
    normalize_parallel_text,
    propose_splits,
    validate_split_integrity,
    write_public_report,
)
from ivoirevoice.data.translation_corpus.review import (
    load_review_events,
    save_review_event,
)
from ivoirevoice.data.translation_corpus.settings import (
    TranslationCorpusSettings,
    load_source_registry,
    load_translation_corpus_settings,
)
from ivoirevoice.exceptions import ConfigError

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SOURCE_URL = "https://example.org/licensed-source"


def _settings(tmp_path: Path, *, minimum_split_pairs: int = 30) -> TranslationCorpusSettings:
    return TranslationCorpusSettings(
        schema_version=1,
        private_root=tmp_path,
        source_registry_path=REPOSITORY_ROOT / "configs/translation_data/sources.yaml",
        incoming_pairs_path=tmp_path / "incoming/parallel_pairs.jsonl",
        incoming_provenance_path=tmp_path / "incoming/data_provenance.jsonl",
        audited_pairs_path=tmp_path / "working/audited_pairs.jsonl",
        review_events_path=tmp_path / "review/review_events.jsonl",
        reviewed_pairs_path=tmp_path / "reviewed/parallel_pairs.jsonl",
        frozen_directory=tmp_path / "frozen/v0.1",
        public_report_directory=tmp_path / "public",
        seed=42,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        minimum_split_pairs=minimum_split_pairs,
        pilot_target_pairs=500,
        near_duplicate_threshold=0.92,
        minimum_characters=2,
        maximum_characters=2_000,
        high_punctuation_ratio=0.4,
        dataset_version="synthetic-v0.1",
        required_test_review_count=1,
        preferred_test_review_count=2,
        final_test_initial_state="SEALED",
    )


def _pair(
    index: int,
    *,
    source: str | None = None,
    target: str | None = None,
    document: str | None = None,
    status: ReviewStatus = ReviewStatus.PENDING,
    role: ReviewerRole = ReviewerRole.NONE,
    reviews: int = 0,
    quality: QualityStatus = QualityStatus.ACCEPTED,
    verification: LanguageVerification = LanguageVerification.VERIFIED,
) -> ParallelPair:
    source_text = source or f"Phrase française synthétique numéro {index}."
    target_text = target or f"Dyu test sentence synthetic {index}."
    return ParallelPair(
        id=f"synthetic-{index:03d}",
        source_language="fr",
        target_language="dyu",
        source_text_raw=source_text,
        target_text_raw=target_text,
        source_text_normalized=normalize_parallel_text(source_text),
        target_text_normalized=normalize_parallel_text(target_text),
        source_dataset="Synthetic licensed corpus",
        source_license="CC-BY-4.0",
        source_url=SOURCE_URL,
        provenance_id="synthetic-provenance",
        country="Côte d'Ivoire",
        variety=LanguageVariety.IVOIRIAN_DIOULA,
        source_label="dyu",
        validated_label="dyu",
        domain="synthetic",
        document_id=document or f"document-{index:03d}",
        license_decision=LicenseDecision.COMMERCIAL_SAFE,
        language_verification=verification,
        review_status=status,
        reviewer_role=role,
        review_count=reviews,
        quality_score=5.0 if reviews else None,
        quality_status=quality,
    ).with_computed_hash()


def _provenance() -> ProvenanceRecord:
    return ProvenanceRecord(
        id="synthetic-provenance",
        dataset="Synthetic licensed corpus",
        license="CC-BY-4.0",
        source_url=SOURCE_URL,
        retrieval_date="2026-08-23",
        original_language_labels=("fr", "dyu"),
        normalization_applied=("Unicode NFC", "whitespace"),
        filtering_applied=("none",),
        license_decision=LicenseDecision.COMMERCIAL_SAFE,
        content_sha256="a" * 64,
    )


def _approved_pairs(count: int) -> tuple[ParallelPair, ...]:
    return tuple(
        _pair(
            index,
            status=ReviewStatus.APPROVED,
            role=ReviewerRole.COMPETENT_SPEAKER,
            reviews=1,
        )
        for index in range(count)
    )


def test_normalization_preserves_accents_tones_and_hash_is_reproducible() -> None:
    value = "  À\u0300   kà\nna  "

    normalized = normalize_parallel_text(value)
    first = _pair(1, source=normalized)
    second = _pair(1, source=normalized)

    assert normalized == "À̀ kà na"
    assert "à" in normalized
    assert first.sha256 == second.sha256


def test_source_registry_captures_license_and_variety_decisions() -> None:
    sources = load_source_registry(REPOSITORY_ROOT / "configs/translation_data/sources.yaml")
    by_id = {source.id: source for source in sources}

    assert len(sources) >= 10
    assert by_id["flores_200"].status == "admitted_evaluation_only"
    assert by_id["nllb_multi_domain"].commercial_use_allowed is False
    assert by_id["koumankan_uvci"].status == "quarantined"
    assert by_id["koumankan_uvci"].actual_language_variety.endswith("unverified")


def test_raw_import_is_strict_and_rejects_empty_text(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    raw = {
        "id": "synthetic-input",
        "source_language": "fr",
        "target_language": "dyu",
        "source_text": "Synthetic source.",
        "target_text": "Synthetic target.",
        "source_dataset": "Synthetic licensed corpus",
        "source_license": "CC-BY-4.0",
        "source_url": SOURCE_URL,
        "provenance_id": "synthetic-provenance",
        "country": "Côte d'Ivoire",
        "variety": "ivoirian_dioula",
        "source_label": "dyu",
        "validated_label": "dyu",
        "domain": "synthetic",
        "document_id": "synthetic-document",
        "license_decision": "commercial_safe",
        "language_verification": "verified",
    }
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    assert import_raw_pairs(path)[0].sha256

    raw["target_text"] = "  "
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="target_text"):
        import_raw_pairs(path)


def test_settings_require_external_private_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = REPOSITORY_ROOT / "configs/translation_data/corpus.yaml"
    monkeypatch.delenv("IVOIREVOICE_TRANSLATION_CORPUS_DIR", raising=False)
    with pytest.raises(ConfigError, match="obligatoire"):
        load_translation_corpus_settings(config)

    monkeypatch.setenv("IVOIREVOICE_TRANSLATION_CORPUS_DIR", str(REPOSITORY_ROOT))
    with pytest.raises(ConfigError, match="hors du dépôt"):
        load_translation_corpus_settings(config)

    private = tmp_path / "private"
    private.mkdir()
    monkeypatch.setenv("IVOIREVOICE_TRANSLATION_CORPUS_DIR", str(private))
    assert load_translation_corpus_settings(config).private_root == private


def test_audit_retains_rows_rejects_only_later_exact_duplicate_and_flags_near(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    first = _pair(1, source="Bonjour le monde.", target="Aw ni tile.")
    exact = replace(first, id="synthetic-002")
    near = _pair(3, source="Bonjour le monde !", target="Aw ni tile !")
    mismatch = _pair(
        4,
        verification=LanguageVerification.SUSPECTED_MISMATCH,
    )

    result = audit_pairs((first, exact, near, mismatch), (_provenance(),), settings)
    by_id = {pair.id: pair for pair in result.pairs}

    assert len(result.pairs) == 4
    assert by_id[first.id].quality_status is QualityStatus.REVIEW_REQUIRED
    assert by_id[exact.id].quality_status is QualityStatus.REJECTED
    assert by_id[exact.id].review_status is ReviewStatus.REJECTED
    assert any("near_duplicate" in pair.quality_flags for pair in result.pairs)
    assert "language_mismatch_suspected" in by_id[mismatch.id].quality_flags


def test_audit_rejects_inconsistent_provenance(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    inconsistent = replace(_provenance(), license="different")

    with pytest.raises(ConfigError, match="provenance"):
        audit_pairs((_pair(1),), (inconsistent,), settings)


def test_review_events_are_pseudonymous_and_conflicts_require_adjudication(
    tmp_path: Path,
) -> None:
    path = tmp_path / "reviews.jsonl"
    common = {
        "pair_id": "synthetic-001",
        "reviewer_role": ReviewerRole.COMPETENT_SPEAKER,
        "fidelity": 5,
        "fluency": 4,
        "grammar": 4,
        "naturalness": 4,
        "terminology": 5,
        "completeness": 5,
        "cultural_appropriateness": 4,
    }
    approved = ReviewEvent.create(
        reviewer_code="reviewer-alpha",
        final_status=ReviewStatus.APPROVED,
        **common,
    )
    rejected = ReviewEvent.create(
        reviewer_code="reviewer-beta",
        final_status=ReviewStatus.REJECTED,
        **common,
    )
    save_review_event(path, approved)
    save_review_event(path, rejected)

    reviewed = apply_review_events((_pair(1),), load_review_events(path))

    assert "reviewer-alpha" not in path.read_text(encoding="utf-8")
    assert reviewed[0].review_count == 2
    assert reviewed[0].review_status is ReviewStatus.NEEDS_REVISION


def test_grouped_split_is_deterministic_and_has_no_overlap(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pairs = list(_approved_pairs(60))
    pairs[1] = replace(pairs[1], document_id=pairs[0].document_id)

    first = propose_splits(tuple(pairs), settings)
    second = propose_splits(tuple(reversed(pairs)), settings)
    first_by_id = {pair.id: pair.split for pair in first.pairs}
    second_by_id = {pair.id: pair.split for pair in second.pairs}

    assert first.strategy == "small_corpus_minimum_holdouts"
    assert first_by_id == second_by_id
    assert first_by_id[pairs[0].id] is first_by_id[pairs[1].id]
    assert all(first.counts[name] > 0 for name in ("train", "validation", "test"))
    validate_split_integrity(first.pairs)


def test_small_corpus_remains_review_only(tmp_path: Path) -> None:
    result = propose_splits(_approved_pairs(10), _settings(tmp_path))

    assert result.strategy == "review_only_too_small_to_freeze"
    assert result.counts["unassigned"] == 10
    assert all(pair.split is SplitName.UNASSIGNED for pair in result.pairs)


def test_one_large_document_cannot_manufacture_three_splits(tmp_path: Path) -> None:
    pairs = tuple(
        replace(pair, document_id="one-document") for pair in _approved_pairs(40)
    )

    result = propose_splits(pairs, _settings(tmp_path))

    assert result.strategy == "groups_prevent_reliable_split"
    assert result.counts["unassigned"] == 40


def test_split_integrity_rejects_target_overlap() -> None:
    first = replace(_approved_pairs(2)[0], split=SplitName.TRAIN)
    second = replace(
        _approved_pairs(2)[1],
        target_text_raw=first.target_text_raw,
        target_text_normalized=first.target_text_normalized,
        split=SplitName.TEST,
        sha256="",
    ).with_computed_hash()

    with pytest.raises(ConfigError, match="Chevauchement"):
        validate_split_integrity((first, second))


def test_freeze_is_atomic_sealed_idempotent_and_refuses_consumed_test(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    split = propose_splits(_approved_pairs(40), settings)

    first = freeze_parallel_corpus(split.pairs, (_provenance(),), settings)
    second = freeze_parallel_corpus(split.pairs, (_provenance(),), settings)
    receipt_path = settings.frozen_directory / "final_test_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert first.idempotent is False
    assert second.idempotent is True
    assert receipt["state"] == "SEALED"
    assert receipt["evaluation_count"] == 0
    assert first.public_summary["contains_sentence_text"] is False
    receipt["state"] = "EVALUATED"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ConfigError, match="test déjà consommé"):
        freeze_parallel_corpus(split.pairs, (_provenance(),), settings)


def test_freeze_requires_competent_test_review(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    split = propose_splits(_approved_pairs(40), settings)
    unsafe = tuple(
        replace(pair, reviewer_role=ReviewerRole.TRANSLATOR)
        if pair.split is SplitName.TEST
        else pair
        for pair in split.pairs
    )

    with pytest.raises(ConfigError, match="locuteur compétent"):
        freeze_parallel_corpus(unsafe, (_provenance(),), settings)


def test_near_duplicates_are_reported_not_removed() -> None:
    pairs = (
        _pair(1, source="Une phrase presque identique", target="Target synthetic one"),
        _pair(2, source="Une phrase presque identique.", target="Target synthetic one!"),
    )

    groups = find_near_duplicate_groups(pairs, threshold=0.9)

    assert groups == (("synthetic-001", "synthetic-002"),)


def test_public_report_rejects_nested_private_keys(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="clé privée"):
        write_public_report(tmp_path, {"safe": {"source_text": "private"}})

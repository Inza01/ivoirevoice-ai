from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivoirevoice.exceptions import ConfigError
from ivoirevoice.translation.evaluation import (
    EvaluationItem,
    HumanReview,
    compute_translation_metrics,
    load_evaluation_items,
)


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "id": "public_item_001",
        "source_language": "fr",
        "target_language": "en",
        "source_text": "Texte synthétique.",
        "reference_text": "Synthetic text.",
        "license": "CC-BY-SA-4.0",
        "source": "https://example.test/public-dataset",
    }
    record.update(overrides)
    return record


def test_metrics_are_corpus_level_reproducible_and_finite() -> None:
    result = compute_translation_metrics(
        ["This is a synthetic sentence.", "Another synthetic sentence."],
        ["This is a synthetic sentence.", "Another synthetic sentence."],
    )

    assert result.bleu == pytest.approx(100.0)
    assert result.chrf == pytest.approx(100.0)
    assert "tok:13a" in result.bleu_signature
    assert "nc:6" in result.chrf_signature
    assert "nw:0" in result.chrf_signature


def test_metrics_reject_missing_or_unaligned_references() -> None:
    with pytest.raises(ConfigError, match="alignées"):
        compute_translation_metrics(["prediction"], [])
    with pytest.raises(ConfigError, match="vides"):
        compute_translation_metrics([""], ["reference"])


def test_canonical_item_rejects_unknown_fields_direction_and_missing_reference() -> None:
    with pytest.raises(ConfigError, match="inattendus"):
        EvaluationItem.from_mapping(
            _record(private_reviewer="person"),
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )
    with pytest.raises(ConfigError, match="direction"):
        EvaluationItem.from_mapping(
            _record(target_language="dyu"),
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )
    with pytest.raises(ConfigError, match="reference_text"):
        EvaluationItem.from_mapping(
            _record(reference_text=""),
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )


def test_dataset_loader_rejects_missing_duplicate_and_noncanonical_data(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ConfigError, match="absent"):
        load_evaluation_items(
            missing,
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )

    duplicated = tmp_path / "duplicated.jsonl"
    line = json.dumps(_record(), ensure_ascii=False)
    duplicated.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="dupliqué"):
        load_evaluation_items(
            duplicated,
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )

    noncanonical = tmp_path / "noncanonical.jsonl"
    noncanonical.write_text(
        json.dumps(_record(source_text="Cafe\u0301"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Unicode NFC"):
        load_evaluation_items(
            noncanonical,
            expected_direction=("fr", "en"),
            expected_license="CC-BY-SA-4.0",
        )


def test_human_review_requires_pseudonym_timestamp_and_complete_scores() -> None:
    review = HumanReview(
        item_id="public_item_001",
        reviewer_code="reviewer_a1b2c3d4",
        timestamp="2026-08-22T12:00:00Z",
        fidelity=5,
        fluency=4,
        grammar=4,
        terminology=5,
        completeness=5,
        hallucination=5,
        overall_usefulness=4,
        comment="Synthetic review fixture.",
    )
    assert review.overall_usefulness == 4

    with pytest.raises(ConfigError, match="pseudonyme"):
        HumanReview(
            item_id="public_item_001",
            reviewer_code="Real Name",
            timestamp="2026-08-22T12:00:00Z",
            fidelity=5,
            fluency=5,
            grammar=5,
            terminology=5,
            completeness=5,
            hallucination=5,
            overall_usefulness=5,
            comment="",
        )

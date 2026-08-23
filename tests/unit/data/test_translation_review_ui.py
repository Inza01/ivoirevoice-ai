from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from ivoirevoice.data.translation_corpus.contracts import (
    LanguageVariety,
    LicenseDecision,
    ParallelPair,
)
from ivoirevoice.data.translation_corpus.pipeline import write_canonical_pairs
from ivoirevoice.data.translation_corpus.review import load_review_events
from ivoirevoice.data.translation_corpus.settings import TranslationCorpusSettings


def _load_review_script() -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "scripts/review_translation_corpus.py"
    spec = importlib.util.spec_from_file_location("translation_review_test_module", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _settings(tmp_path: Path) -> TranslationCorpusSettings:
    return TranslationCorpusSettings(
        schema_version=1,
        private_root=tmp_path,
        source_registry_path=tmp_path / "sources.yaml",
        incoming_pairs_path=tmp_path / "incoming.jsonl",
        incoming_provenance_path=tmp_path / "provenance.jsonl",
        audited_pairs_path=tmp_path / "audited.jsonl",
        review_events_path=tmp_path / "review/reviews.jsonl",
        reviewed_pairs_path=tmp_path / "reviewed.jsonl",
        frozen_directory=tmp_path / "frozen",
        public_report_directory=tmp_path / "public",
        seed=42,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        minimum_split_pairs=30,
        pilot_target_pairs=500,
        near_duplicate_threshold=0.92,
        minimum_characters=2,
        maximum_characters=2_000,
        high_punctuation_ratio=0.4,
        dataset_version="synthetic",
        required_test_review_count=1,
        preferred_test_review_count=2,
        final_test_initial_state="SEALED",
    )


def _pair() -> ParallelPair:
    return ParallelPair(
        id="synthetic-pair",
        source_language="fr",
        target_language="dyu",
        source_text_raw="Phrase source synthétique.",
        target_text_raw="Synthetic target only.",
        source_text_normalized="Phrase source synthétique.",
        target_text_normalized="Synthetic target only.",
        source_dataset="Synthetic corpus",
        source_license="CC-BY-4.0",
        source_url="https://example.org/source",
        provenance_id="synthetic-provenance",
        country="Côte d'Ivoire",
        variety=LanguageVariety.IVOIRIAN_DIOULA,
        source_label="dyu",
        validated_label="dyu",
        domain="synthetic",
        document_id="synthetic-document",
        license_decision=LicenseDecision.COMMERCIAL_SAFE,
    ).with_computed_hash()


def test_review_ui_builds_and_persists_only_hashed_reviewer_code(tmp_path: Path) -> None:
    module = _load_review_script()
    settings = _settings(tmp_path)
    write_canonical_pairs(settings.audited_pairs_path, (_pair(),))
    workspace = module.ReviewWorkspace(settings)

    interface = module.create_review_interface(workspace)
    feedback = workspace.save(
        0,
        "private-reviewer-code",
        "competent_speaker",
        5,
        4,
        4,
        5,
        4,
        5,
        5,
        "approved",
        "Synthetic comment.",
    )
    events = load_review_events(settings.review_events_path)

    assert interface is not None
    assert feedback.startswith("Revue enregistrée")
    assert len(events) == 1
    assert "private-reviewer-code" not in settings.review_events_path.read_text(
        encoding="utf-8"
    )

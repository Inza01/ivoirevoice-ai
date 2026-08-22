from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ivoirevoice.exceptions import ConfigError
from ivoirevoice.services.translation_evaluation_service import (
    DatasetSettings,
    LoadedDirection,
    MetricSettings,
    OutputSettings,
    TranslationEvaluationSettings,
    evaluate_translation_baseline,
    load_evaluation_suite,
    load_translation_evaluation_settings,
    write_public_reports,
)
from ivoirevoice.translation.base import (
    TranslationDirection,
    TranslationProvider,
    TranslationResult,
)
from ivoirevoice.translation.evaluation import DIRECTION_IDS, EvaluationItem


class FakeEvaluationProvider(TranslationProvider):
    def __init__(self) -> None:
        self.events: list[str] = []

    @property
    def provider_id(self) -> str:
        return "nllb_200_distilled_600m"

    @property
    def public_model_name(self) -> str:
        return "facebook/nllb-200-distilled-600M"

    @property
    def supported_directions(self) -> frozenset[TranslationDirection]:
        return frozenset(DIRECTION_IDS)

    def load(self) -> None:
        self.events.append("load")

    def translate(self, text: str, source_language: str, target_language: str) -> TranslationResult:
        self.events.append("translate")
        return TranslationResult(
            text=text,
            source_language=source_language,  # type: ignore[arg-type]
            target_language=target_language,  # type: ignore[arg-type]
            provider=self.provider_id,
            model=self.public_model_name,
            status="completed",
            latency_ms=10.0,
        )

    def unload(self) -> None:
        self.events.append("unload")


def _settings(tmp_path: Path) -> TranslationEvaluationSettings:
    return TranslationEvaluationSettings(
        provider_id="nllb_200_distilled_600m",
        model_id="facebook/nllb-200-distilled-600M",
        model_revision="f8d333a098d19b4fd9a8b18f94170487ad3f821d",
        model_license="CC-BY-NC-4.0",
        device="cuda",
        confirmation="EVALUATE_PINNED_NLLB_ON_LICENSED_FLORES_DEV",
        dataset=DatasetSettings(
            name="FLORES-200",
            split="dev",
            license="CC-BY-SA-4.0",
            source_url="https://example.test/flores.tar.gz",
            archive_sha256="d" * 64,
            root=tmp_path / "evaluation",
            sample_count_per_direction=1,
            selection_seed=42,
            file_name="evaluation.jsonl",
        ),
        directions=tuple(DIRECTION_IDS),
        metrics=MetricSettings("13a", 6, 0, 2),
        output=OutputSettings(
            public_directory=tmp_path / "reports",
            private_directory=tmp_path / "evaluation" / "_private",
            summary_json="baseline_summary.json",
            summary_markdown="baseline_summary.md",
        ),
    )


def _suite() -> tuple[LoadedDirection, ...]:
    return tuple(
        LoadedDirection(
            direction=direction,
            items=(
                EvaluationItem(
                    item_id=f"item_{direction_id}",
                    source_language=direction[0],
                    target_language=direction[1],
                    source_text=f"synthetic {direction_id}",
                    reference_text=f"synthetic {direction_id}",
                    license="CC-BY-SA-4.0",
                    source="https://example.test/flores",
                ),
            ),
            sha256="a" * 64,
        )
        for direction, direction_id in DIRECTION_IDS.items()
    )


def _mock_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index: "Synthetic GPU")


def test_evaluator_generates_aggregate_public_and_ignored_private_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda(monkeypatch)
    settings = _settings(tmp_path)
    provider = FakeEvaluationProvider()
    summary = evaluate_translation_baseline(
        settings=settings,
        provider=provider,
        suite=_suite(),
        source_commit="b" * 40,
    )
    json_path, markdown_path = write_public_reports(settings, summary)

    assert provider.events == ["load", *("translate" for _ in range(6)), "unload"]
    assert len(summary.directions) == 6
    assert all(item.bleu == pytest.approx(100) for item in summary.directions.values())
    assert all(item.chrf == pytest.approx(100) for item in summary.directions.values())
    assert summary.peak_gpu_memory_mib == pytest.approx(2)
    public_text = json_path.read_text(encoding="utf-8") + markdown_path.read_text(
        encoding="utf-8"
    )
    assert "synthetic fr_en" not in public_text
    assert "source_text" not in public_text
    assert "reference_text" not in public_text
    assert '"prediction":' not in public_text
    private_files = list(settings.output.private_directory.glob("*_private.jsonl"))
    assert len(private_files) == 1
    assert "synthetic fr_en" in private_files[0].read_text(encoding="utf-8")


def test_suite_fails_before_model_load_when_dataset_is_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="absent"):
        load_evaluation_suite(_settings(tmp_path))


def test_settings_require_dataset_environment_and_reject_asr_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IVOIREVOICE_TRANSLATION_EVALUATION_DIR", raising=False)
    with pytest.raises(ConfigError, match="obligatoire"):
        load_translation_evaluation_settings()

    protected = tmp_path / "final_holdout" / "translation"
    monkeypatch.setenv("IVOIREVOICE_TRANSLATION_EVALUATION_DIR", str(protected))
    with pytest.raises(ConfigError, match="ASR privé"):
        load_translation_evaluation_settings()


def test_public_report_rejects_personal_path_in_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda(monkeypatch)
    settings = _settings(tmp_path)
    summary = evaluate_translation_baseline(
        settings=settings,
        provider=FakeEvaluationProvider(),
        suite=_suite(),
        source_commit="c" * 40,
    )
    unsafe = replace(summary, dataset_name=str(Path.home() / "private-dataset"))
    with pytest.raises(ConfigError, match="chemin personnel"):
        write_public_reports(settings, unsafe)

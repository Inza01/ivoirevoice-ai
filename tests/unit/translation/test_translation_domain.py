from __future__ import annotations

from pathlib import Path

import pytest

from ivoirevoice.exceptions import ConfigError, TranslationDirectionUnavailableError
from ivoirevoice.services.translation_service import (
    build_capability_registry,
    load_translation_catalog,
)
from ivoirevoice.translation.capabilities import CapabilityRegistry, TranslationCapability
from ivoirevoice.translation.languages import PROVIDER_LANGUAGE_MAPPINGS, provider_language_code


def test_language_mapping_distinguishes_dyula_from_bambara() -> None:
    assert provider_language_code("nllb_200", "fr") == "fra_Latn"
    assert provider_language_code("nllb_200", "en") == "eng_Latn"
    assert provider_language_code("nllb_200", "dyu") == "dyu_Latn"
    assert "bam_Latn" not in PROVIDER_LANGUAGE_MAPPINGS["nllb_200"].values()
    with pytest.raises(TranslationDirectionUnavailableError):
        provider_language_code("m2m100", "dyu")


def test_capability_registry_resolves_only_exact_active_directions() -> None:
    registry = CapabilityRegistry(
        (
            TranslationCapability("fr", "en", "provider", "available"),
            TranslationCapability("en", "dyu", "provider", "coming_soon"),
        )
    )
    assert registry.supports("fr", "en")
    assert not registry.supports("en", "fr")
    assert not registry.supports("en", "dyu")
    assert registry.resolve("fr", "en").provider_id == "provider"


def test_capability_registry_rejects_ambiguous_directions() -> None:
    with pytest.raises(ConfigError):
        CapabilityRegistry(
            (
                TranslationCapability("fr", "en", "first", "experimental"),
                TranslationCapability("fr", "en", "second", "experimental"),
            )
        )


def test_translation_catalog_is_pinned_local_only_and_six_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IVOIREVOICE_TRANSLATION_MODEL_PATH", raising=False)
    monkeypatch.delenv("IVOIREVOICE_TRANSLATION_MODEL_CACHE_DIR", raising=False)
    catalog = load_translation_catalog()
    assert catalog.max_text_characters == 2000
    assert catalog.timeout_seconds == 30
    assert len(catalog.providers) == 1
    provider = catalog.providers[0]
    assert provider.public_model_id == "facebook/nllb-200-distilled-600M"
    assert provider.revision == "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
    assert provider.local_files_only is True
    assert provider.model_reference == provider.public_model_id
    assert len(provider.directions) == 6
    assert all(
        item.status == "experimental"
        for item in build_capability_registry(catalog).capabilities
    )


def test_translation_catalog_uses_private_runtime_path_without_changing_public_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    private_model = tmp_path / "weights"
    monkeypatch.setenv("IVOIREVOICE_TRANSLATION_MODEL_PATH", str(private_model))
    catalog = load_translation_catalog()
    provider = catalog.providers[0]
    assert provider.model_reference == private_model.resolve()
    assert provider.public_model_id == "facebook/nllb-200-distilled-600M"


def test_translation_catalog_refuses_weights_inside_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_model = Path(__file__).resolve().parents[3] / "private-model"
    monkeypatch.setenv("IVOIREVOICE_TRANSLATION_MODEL_PATH", str(repository_model))
    with pytest.raises(ConfigError, match="hors du dépôt"):
        load_translation_catalog()

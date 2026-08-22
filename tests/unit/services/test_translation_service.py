from __future__ import annotations

from collections.abc import Callable

import pytest

from ivoirevoice.exceptions import (
    TranslationDirectionUnavailableError,
    TranslationFailedError,
    TranslationProviderUnavailableError,
    TranslationTextTooLongError,
)
from ivoirevoice.services.translation_service import (
    TranslationCatalog,
    TranslationService,
)
from ivoirevoice.translation.base import TranslationProvider, TranslationResult
from ivoirevoice.translation.capabilities import CapabilityRegistry, TranslationCapability


class FakeProvider(TranslationProvider):
    def __init__(
        self,
        events: list[str],
        *,
        load_failure: bool = False,
        model_name: str = "public/fake",
    ) -> None:
        self.events = events
        self.load_failure = load_failure
        self.model_name = model_name

    @property
    def provider_id(self) -> str:
        return "fake"

    @property
    def public_model_name(self) -> str:
        return self.model_name

    @property
    def supported_directions(self) -> frozenset[tuple[str, str]]:  # type: ignore[override]
        return frozenset({("fr", "en")})

    def load(self) -> None:
        self.events.append("load")
        if self.load_failure:
            raise TranslationProviderUnavailableError("private failure")

    def translate(self, text: str, source_language: str, target_language: str) -> TranslationResult:
        self.events.append("translate")
        return TranslationResult(
            text="synthetic result",
            source_language="fr",
            target_language="en",
            provider="fake",
            model=self.model_name,
            status="completed",
            latency_ms=12.5,
        )

    def unload(self) -> None:
        self.events.append("unload")


def _service(
    factory: Callable[[], TranslationProvider],
    *,
    max_characters: int = 20,
) -> TranslationService:
    catalog = TranslationCatalog(max_characters, 1.0, ())
    capabilities = CapabilityRegistry(
        (TranslationCapability("fr", "en", "fake", "experimental"),)
    )
    return TranslationService(catalog, capabilities, {"fake": factory})


def test_translation_service_loads_translates_and_always_unloads() -> None:
    events: list[str] = []
    service = _service(lambda: FakeProvider(events))
    result = service.translate(text=" source ", source_language="fr", target_language="en")
    assert result.text == "synthetic result"
    assert events == ["load", "translate", "unload"]


def test_translation_service_refuses_direction_and_oversized_text() -> None:
    service = _service(lambda: FakeProvider([]), max_characters=4)
    with pytest.raises(TranslationDirectionUnavailableError):
        service.translate(text="test", source_language="en", target_language="fr")
    with pytest.raises(TranslationTextTooLongError):
        service.translate(text="12345", source_language="fr", target_language="en")


def test_translation_service_unloads_after_provider_load_failure() -> None:
    events: list[str] = []
    service = _service(lambda: FakeProvider(events, load_failure=True))
    with pytest.raises(TranslationProviderUnavailableError):
        service.translate(text="source", source_language="fr", target_language="en")
    assert events == ["load", "unload"]


def test_translation_service_rejects_a_private_model_identifier() -> None:
    service = _service(lambda: FakeProvider([], model_name="/private/model"))
    with pytest.raises(TranslationFailedError):
        service.translate(text="source", source_language="fr", target_language="en")

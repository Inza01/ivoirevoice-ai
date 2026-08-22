"""Validated provider capabilities with no silent fallback."""

from __future__ import annotations

from dataclasses import dataclass

from ivoirevoice.exceptions import ConfigError, TranslationDirectionUnavailableError
from ivoirevoice.translation.base import CapabilityStatus, LanguageCode
from ivoirevoice.translation.languages import IVOIREVOICE_LANGUAGE_CODES


@dataclass(frozen=True, slots=True)
class TranslationCapability:
    """One exact provider-backed translation direction."""

    source_language: LanguageCode
    target_language: LanguageCode
    provider_id: str
    status: CapabilityStatus

    @property
    def experimental(self) -> bool:
        return self.status == "experimental"


class CapabilityRegistry:
    """Resolve exact directions deterministically without pivot fallback."""

    def __init__(self, capabilities: tuple[TranslationCapability, ...]) -> None:
        known_languages = set(IVOIREVOICE_LANGUAGE_CODES)
        indexed: dict[tuple[str, str], TranslationCapability] = {}
        for capability in capabilities:
            direction = (capability.source_language, capability.target_language)
            if capability.source_language not in known_languages:
                raise ConfigError("Une capacité utilise une langue source inconnue.")
            if capability.target_language not in known_languages:
                raise ConfigError("Une capacité utilise une langue cible inconnue.")
            if capability.source_language == capability.target_language:
                raise ConfigError("Une capacité de traduction ne peut pas viser la même langue.")
            if not capability.provider_id or "/" in capability.provider_id:
                raise ConfigError("L'identifiant public du fournisseur est invalide.")
            if direction in indexed:
                raise ConfigError("Plusieurs fournisseurs déclarent la même direction active.")
            indexed[direction] = capability
        self._capabilities = tuple(capabilities)
        self._indexed = indexed

    @property
    def capabilities(self) -> tuple[TranslationCapability, ...]:
        return self._capabilities

    def resolve(self, source_language: str, target_language: str) -> TranslationCapability:
        """Return the exact capability or raise a controlled domain error."""

        capability = self._indexed.get((source_language, target_language))
        if capability is None or capability.status in {"coming_soon", "unavailable"}:
            raise TranslationDirectionUnavailableError(
                "La direction de traduction demandée n'est pas disponible."
            )
        return capability

    def supports(self, source_language: str, target_language: str) -> bool:
        try:
            self.resolve(source_language, target_language)
        except TranslationDirectionUnavailableError:
            return False
        return True

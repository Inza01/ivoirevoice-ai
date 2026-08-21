"""Stable translation contracts independent of any model framework."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

LanguageCode = Literal["fr", "en", "dyu"]
CapabilityStatus = Literal["available", "experimental", "coming_soon", "unavailable"]
TranslationStatus = Literal["completed"]
TranslationDirection = tuple[LanguageCode, LanguageCode]


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """Privacy-safe result returned by every translation provider."""

    text: str
    source_language: LanguageCode
    target_language: LanguageCode
    provider: str
    model: str
    status: TranslationStatus
    latency_ms: float


class TranslationProvider(ABC):
    """Port implemented by local and external translation adapters."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Return a stable public provider identifier."""

    @property
    @abstractmethod
    def public_model_name(self) -> str:
        """Return a public model ID, never a local filesystem path."""

    @property
    @abstractmethod
    def supported_directions(self) -> frozenset[TranslationDirection]:
        """Return explicit canonical source/target pairs."""

    def supports(self, source_language: str, target_language: str) -> bool:
        """Return whether an exact direction is declared by this provider."""

        return (source_language, target_language) in self.supported_directions

    @abstractmethod
    def load(self) -> None:
        """Load provider resources without changing model weights."""

    @abstractmethod
    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
    ) -> TranslationResult:
        """Translate one bounded text in an explicitly supported direction."""

    @abstractmethod
    def unload(self) -> None:
        """Release provider resources after a request."""


class LocalTranslationProvider(TranslationProvider, ABC):
    """Marker port for providers executing only on the local machine."""


class ExternalTranslationProvider(TranslationProvider, ABC):
    """Marker port for future providers that require an external service."""

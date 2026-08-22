"""Provider-neutral machine-translation domain contracts."""

from ivoirevoice.translation.base import (
    ExternalTranslationProvider,
    LocalTranslationProvider,
    TranslationProvider,
    TranslationResult,
)
from ivoirevoice.translation.capabilities import (
    CapabilityRegistry,
    TranslationCapability,
)

__all__ = [
    "CapabilityRegistry",
    "ExternalTranslationProvider",
    "LocalTranslationProvider",
    "TranslationCapability",
    "TranslationProvider",
    "TranslationResult",
]

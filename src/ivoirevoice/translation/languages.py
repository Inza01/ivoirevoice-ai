"""Single source of provider-specific language mappings."""

from __future__ import annotations

from typing import Final

from ivoirevoice.exceptions import TranslationDirectionUnavailableError
from ivoirevoice.translation.base import LanguageCode

IVOIREVOICE_LANGUAGE_CODES: Final[tuple[LanguageCode, ...]] = ("fr", "en", "dyu")

# NLLB/FLORES uses explicit language and script tags. Bambara (`bam_Latn`)
# intentionally remains distinct from Dyula (`dyu_Latn`).
PROVIDER_LANGUAGE_MAPPINGS: Final[dict[str, dict[LanguageCode, str]]] = {
    "nllb_200": {
        "fr": "fra_Latn",
        "en": "eng_Latn",
        "dyu": "dyu_Latn",
    },
    "m2m100": {
        "fr": "fr",
        "en": "en",
    },
    "marian": {
        "fr": "fr",
        "en": "en",
    },
}


def provider_language_code(provider_family: str, language: str) -> str:
    """Resolve a canonical code or reject an unsupported mapping explicitly."""

    mapping = PROVIDER_LANGUAGE_MAPPINGS.get(provider_family)
    if mapping is None or language not in mapping:
        raise TranslationDirectionUnavailableError(
            "La langue n'est pas mappée pour ce fournisseur de traduction."
        )
    return mapping[language]

"""Canonical translation evaluation records and automatic metrics."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast
from urllib.parse import urlparse

from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF

from ivoirevoice.exceptions import ConfigError
from ivoirevoice.translation.base import LanguageCode, TranslationDirection

CANONICAL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "id",
        "source_language",
        "target_language",
        "source_text",
        "reference_text",
        "license",
        "source",
    }
)
DIRECTION_IDS: Final[dict[TranslationDirection, str]] = {
    ("fr", "en"): "fr_en",
    ("en", "fr"): "en_fr",
    ("fr", "dyu"): "fr_dyu",
    ("dyu", "fr"): "dyu_fr",
    ("en", "dyu"): "en_dyu",
    ("dyu", "en"): "dyu_en",
}
ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
LICENSE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{1,63}$")
MAX_DATASET_BYTES: Final[int] = 20 * 1024 * 1024
MAX_ITEMS: Final[int] = 10_000
MAX_TEXT_CHARACTERS: Final[int] = 10_000


def _required_string(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Le champ canonique {field} doit être une chaîne non vide.")
    return value.strip()


def _canonical_text(data: Mapping[str, Any], field: str) -> str:
    value = _required_string(data, field)
    if len(value) > MAX_TEXT_CHARACTERS:
        raise ConfigError(f"Le champ {field} dépasse la limite autorisée.")
    if "\n" in value or "\r" in value or not unicodedata.is_normalized("NFC", value):
        raise ConfigError(f"Le champ {field} doit être une ligne Unicode NFC.")
    return value


@dataclass(frozen=True, slots=True)
class EvaluationItem:
    """One licensed source/reference pair kept outside public Git history."""

    item_id: str
    source_language: LanguageCode
    target_language: LanguageCode
    source_text: str
    reference_text: str
    license: str
    source: str

    @classmethod
    def from_mapping(
        cls,
        raw: object,
        *,
        expected_direction: TranslationDirection,
        expected_license: str,
    ) -> EvaluationItem:
        if not isinstance(raw, Mapping) or not all(isinstance(key, str) for key in raw):
            raise ConfigError("Chaque ligne d'évaluation doit être un objet JSON.")
        data = cast(Mapping[str, Any], raw)
        if frozenset(data) != CANONICAL_FIELDS:
            raise ConfigError("Les champs du format canonique sont incomplets ou inattendus.")
        item_id = _required_string(data, "id")
        if not ID_PATTERN.fullmatch(item_id):
            raise ConfigError("L'identifiant d'évaluation n'est pas public et canonique.")
        source_language = _required_string(data, "source_language")
        target_language = _required_string(data, "target_language")
        if (source_language, target_language) != expected_direction:
            raise ConfigError("Une ligne ne correspond pas à la direction attendue.")
        license_value = _required_string(data, "license")
        if license_value != expected_license or not LICENSE_PATTERN.fullmatch(license_value):
            raise ConfigError("La licence d'une référence ne correspond pas au jeu approuvé.")
        source = _required_string(data, "source")
        parsed_source = urlparse(source)
        if parsed_source.scheme != "https" or not parsed_source.netloc:
            raise ConfigError("La provenance doit être une URL HTTPS publique.")
        return cls(
            item_id=item_id,
            source_language=cast(LanguageCode, source_language),
            target_language=cast(LanguageCode, target_language),
            source_text=_canonical_text(data, "source_text"),
            reference_text=_canonical_text(data, "reference_text"),
            license=license_value,
            source=source,
        )


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Reproducible corpus-level BLEU and chrF values."""

    bleu: float
    chrf: float
    bleu_signature: str
    chrf_signature: str


@dataclass(frozen=True, slots=True)
class HumanReview:
    """Private, pseudonymous human-review record validated before local storage."""

    item_id: str
    reviewer_code: str
    timestamp: str
    fidelity: int
    fluency: int
    grammar: int
    terminology: int
    completeness: int
    hallucination: int
    overall_usefulness: int
    comment: str

    def __post_init__(self) -> None:
        if not ID_PATTERN.fullmatch(self.item_id):
            raise ConfigError("L'identifiant de revue est invalide.")
        if not re.fullmatch(r"reviewer_[a-f0-9]{8,32}", self.reviewer_code):
            raise ConfigError("Le reviewer doit utiliser un code pseudonyme.")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", self.timestamp):
            raise ConfigError("Le timestamp de revue doit être UTC au format ISO-8601.")
        scores = (
            self.fidelity,
            self.fluency,
            self.grammar,
            self.terminology,
            self.completeness,
            self.hallucination,
            self.overall_usefulness,
        )
        if any(isinstance(score, bool) or not 1 <= score <= 5 for score in scores):
            raise ConfigError("Chaque note humaine doit être un entier de 1 à 5.")
        if len(self.comment) > 1_000 or "\n" in self.comment or "\r" in self.comment:
            raise ConfigError("Le commentaire de revue n'est pas valide.")


def sha256_file(path: Path) -> str:
    """Hash a local evaluation artifact without reading it all into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_evaluation_items(
    path: Path,
    *,
    expected_direction: TranslationDirection,
    expected_license: str,
) -> tuple[EvaluationItem, ...]:
    """Load and fail-close a bounded canonical JSONL file."""

    if not path.is_file() or path.is_symlink():
        raise ConfigError("Le fichier d'évaluation requis est absent ou non régulier.")
    size = path.stat().st_size
    if size <= 0 or size > MAX_DATASET_BYTES:
        raise ConfigError("La taille du fichier d'évaluation est invalide.")
    items: list[EvaluationItem] = []
    seen_ids: set[str] = set()
    seen_pairs: set[str] = set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if line_number > MAX_ITEMS:
                    raise ConfigError("Le fichier d'évaluation contient trop de lignes.")
                if not raw_line.strip():
                    raise ConfigError("Le fichier d'évaluation contient une ligne vide.")
                item = EvaluationItem.from_mapping(
                    json.loads(raw_line),
                    expected_direction=expected_direction,
                    expected_license=expected_license,
                )
                if item.item_id in seen_ids:
                    raise ConfigError("Le fichier d'évaluation contient un identifiant dupliqué.")
                pair_hash = hashlib.sha256(
                    f"{item.source_text}\0{item.reference_text}".encode()
                ).hexdigest()
                if pair_hash in seen_pairs:
                    raise ConfigError("Le fichier d'évaluation contient une paire dupliquée.")
                seen_ids.add(item.item_id)
                seen_pairs.add(pair_hash)
                items.append(item)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError("Impossible de lire le fichier canonique d'évaluation.") from exc
    if not items:
        raise ConfigError("Le fichier d'évaluation ne contient aucune référence.")
    return tuple(items)


def compute_translation_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    bleu_tokenizer: str = "13a",
    chrf_character_order: int = 6,
    chrf_word_order: int = 0,
    chrf_beta: int = 2,
) -> MetricResult:
    """Compute comparable corpus BLEU and chrF through SacreBLEU."""

    if not predictions or len(predictions) != len(references):
        raise ConfigError("Les prédictions et références doivent être alignées et non vides.")
    values = (*predictions, *references)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ConfigError("Les prédictions et références ne peuvent pas être vides.")
    bleu_metric = BLEU(tokenize=bleu_tokenizer)
    chrf_metric = CHRF(
        char_order=chrf_character_order,
        word_order=chrf_word_order,
        beta=chrf_beta,
    )
    bleu = float(bleu_metric.corpus_score(list(predictions), [list(references)]).score)
    chrf = float(chrf_metric.corpus_score(list(predictions), [list(references)]).score)
    if not math.isfinite(bleu) or not math.isfinite(chrf):
        raise ConfigError("Une métrique de traduction n'est pas finie.")
    return MetricResult(
        bleu=bleu,
        chrf=chrf,
        bleu_signature=str(bleu_metric.get_signature()),
        chrf_signature=str(chrf_metric.get_signature()),
    )

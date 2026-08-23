"""Validated settings and public source registry for translation corpus work."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

import yaml

from ivoirevoice.exceptions import ConfigError

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True, slots=True)
class TranslationCorpusSettings:
    """Resolved private paths and deterministic governance policy."""

    schema_version: int
    private_root: Path
    source_registry_path: Path
    incoming_pairs_path: Path
    incoming_provenance_path: Path
    audited_pairs_path: Path
    review_events_path: Path
    reviewed_pairs_path: Path
    frozen_directory: Path
    public_report_directory: Path
    seed: int
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    minimum_split_pairs: int
    pilot_target_pairs: int
    near_duplicate_threshold: float
    minimum_characters: int
    maximum_characters: int
    high_punctuation_ratio: float
    dataset_version: str
    required_test_review_count: int
    preferred_test_review_count: int
    final_test_initial_state: str


@dataclass(frozen=True, slots=True)
class SourceAuditEntry:
    """Public evidence for a potential dataset, never an import authorization."""

    id: str
    name: str
    language_label: str
    actual_language_variety: str
    license: str
    source_url: str
    commercial_use_allowed: bool | str
    redistribution_allowed: bool | str
    fine_tuning_allowed: bool | str
    publication_allowed: bool | str
    parallel_fr_dyu: bool | str
    parallel_en_dyu: bool | str
    quality: str
    domain: str
    country_region: str
    status: str
    recommended_use: str


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"La section '{label}' doit être un objet YAML.")
    return cast(dict[str, Any], dict(value))


def _required_string(data: dict[str, Any], field: str, section: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Le champ '{section}.{field}' doit être une chaîne non vide.")
    return value.strip()


def _positive_int(data: dict[str, Any], field: str, section: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"Le champ '{section}.{field}' doit être un entier positif.")
    return value


def _ratio(data: dict[str, Any], field: str, section: str) -> float:
    value = data.get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"Le champ '{section}.{field}' doit être numérique.")
    result = float(value)
    if not 0 < result < 1:
        raise ConfigError(f"Le champ '{section}.{field}' doit être compris entre 0 et 1.")
    return result


def _safe_relative(data: dict[str, Any], field: str, section: str) -> Path:
    path = Path(_required_string(data, field, section))
    if path.is_absolute() or ".." in path.parts:
        raise ConfigError(f"Le champ '{section}.{field}' doit être un chemin relatif sûr.")
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Impossible de charger la configuration {path.name} : {exc}") from exc
    return _mapping(raw, path.name)


def _resolve_private_root(variable_name: str, repository_root: Path) -> Path:
    raw = os.getenv(variable_name)
    if not raw:
        raise ConfigError(
            f"La variable d'environnement obligatoire '{variable_name}' n'est pas définie."
        )
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise ConfigError(f"Le répertoire privé indiqué par '{variable_name}' n'existe pas.")
    repository_root = repository_root.resolve()
    if root == repository_root or root.is_relative_to(repository_root):
        raise ConfigError("Le corpus parallèle privé doit rester entièrement hors du dépôt Git.")
    return root


def load_translation_corpus_settings(
    config_path: str | Path,
    *,
    repository_root: Path = REPOSITORY_ROOT,
) -> TranslationCorpusSettings:
    """Load settings while resolving private data only through one environment root."""

    path = Path(config_path)
    root = _mapping(_load_yaml(path).get("translation_corpus"), "translation_corpus")
    split = _mapping(root.get("split"), "translation_corpus.split")
    quality = _mapping(root.get("quality"), "translation_corpus.quality")
    freeze = _mapping(root.get("freeze"), "translation_corpus.freeze")
    variable = _required_string(
        root,
        "private_root_environment_variable",
        "translation_corpus",
    )
    private_root = _resolve_private_root(variable, repository_root)
    source_registry_path = repository_root / _safe_relative(
        root,
        "source_registry",
        "translation_corpus",
    )
    public_report_directory = repository_root / _safe_relative(
        root,
        "public_report_directory",
        "translation_corpus",
    )
    ratios = (
        _ratio(split, "train_ratio", "translation_corpus.split"),
        _ratio(split, "validation_ratio", "translation_corpus.split"),
        _ratio(split, "test_ratio", "translation_corpus.split"),
    )
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ConfigError("Les ratios train/validation/test doivent totaliser 1.")
    threshold = _ratio(
        quality,
        "near_duplicate_threshold",
        "translation_corpus.quality",
    )
    maximum = _positive_int(
        quality,
        "maximum_characters",
        "translation_corpus.quality",
    )
    minimum = _positive_int(
        quality,
        "minimum_characters",
        "translation_corpus.quality",
    )
    if minimum >= maximum:
        raise ConfigError("minimum_characters doit être inférieur à maximum_characters.")
    initial_state = _required_string(
        freeze,
        "final_test_initial_state",
        "translation_corpus.freeze",
    )
    if initial_state != "SEALED":
        raise ConfigError("Le test final traduction doit commencer dans l'état SEALED.")
    return TranslationCorpusSettings(
        schema_version=_positive_int(root, "schema_version", "translation_corpus"),
        private_root=private_root,
        source_registry_path=source_registry_path,
        incoming_pairs_path=private_root
        / _safe_relative(root, "incoming_pairs", "translation_corpus"),
        incoming_provenance_path=private_root
        / _safe_relative(root, "incoming_provenance", "translation_corpus"),
        audited_pairs_path=private_root
        / _safe_relative(root, "audited_pairs", "translation_corpus"),
        review_events_path=private_root
        / _safe_relative(root, "review_events", "translation_corpus"),
        reviewed_pairs_path=private_root
        / _safe_relative(root, "reviewed_pairs", "translation_corpus"),
        frozen_directory=private_root
        / _safe_relative(root, "frozen_directory", "translation_corpus"),
        public_report_directory=public_report_directory,
        seed=_positive_int(root, "seed", "translation_corpus"),
        train_ratio=ratios[0],
        validation_ratio=ratios[1],
        test_ratio=ratios[2],
        minimum_split_pairs=_positive_int(
            split,
            "minimum_split_pairs",
            "translation_corpus.split",
        ),
        pilot_target_pairs=_positive_int(
            split,
            "pilot_target_pairs",
            "translation_corpus.split",
        ),
        near_duplicate_threshold=threshold,
        minimum_characters=minimum,
        maximum_characters=maximum,
        high_punctuation_ratio=_ratio(
            quality,
            "high_punctuation_ratio",
            "translation_corpus.quality",
        ),
        dataset_version=_required_string(
            freeze,
            "dataset_version",
            "translation_corpus.freeze",
        ),
        required_test_review_count=_positive_int(
            freeze,
            "required_test_review_count",
            "translation_corpus.freeze",
        ),
        preferred_test_review_count=_positive_int(
            freeze,
            "preferred_test_review_count",
            "translation_corpus.freeze",
        ),
        final_test_initial_state=initial_state,
    )


def load_source_registry(path: str | Path) -> tuple[SourceAuditEntry, ...]:
    """Validate the public audit matrix without treating it as data admission."""

    root = _load_yaml(Path(path))
    if root.get("schema_version") != 1:
        raise ConfigError("La matrice de sources doit utiliser schema_version=1.")
    sources = root.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ConfigError("La matrice de sources doit contenir au moins une entrée.")
    entries: list[SourceAuditEntry] = []
    expected = {field.name for field in SourceAuditEntry.__dataclass_fields__.values()}
    seen: set[str] = set()
    for index, raw in enumerate(sources):
        data = _mapping(raw, f"sources[{index}]")
        if set(data) != expected:
            raise ConfigError(
                f"Le schéma de sources[{index}] est incomplet ou contient un champ inconnu."
            )
        source_id = _required_string(data, "id", f"sources[{index}]")
        if source_id in seen:
            raise ConfigError(f"Source dupliquée dans la matrice : {source_id}")
        seen.add(source_id)
        url = _required_string(data, "source_url", f"sources[{index}]")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ConfigError(f"sources[{index}].source_url doit être une URL HTTPS.")
        flags: dict[str, bool | str] = {}
        for field in (
            "commercial_use_allowed",
            "redistribution_allowed",
            "fine_tuning_allowed",
            "publication_allowed",
            "parallel_fr_dyu",
            "parallel_en_dyu",
        ):
            value = data[field]
            if not isinstance(value, (bool, str)):
                raise ConfigError(f"sources[{index}].{field} doit être booléen ou conditionnel.")
            flags[field] = value
        entries.append(
            SourceAuditEntry(
                id=source_id,
                name=_required_string(data, "name", f"sources[{index}]"),
                language_label=_required_string(
                    data, "language_label", f"sources[{index}]"
                ),
                actual_language_variety=_required_string(
                    data,
                    "actual_language_variety",
                    f"sources[{index}]",
                ),
                license=_required_string(data, "license", f"sources[{index}]"),
                source_url=url,
                commercial_use_allowed=flags["commercial_use_allowed"],
                redistribution_allowed=flags["redistribution_allowed"],
                fine_tuning_allowed=flags["fine_tuning_allowed"],
                publication_allowed=flags["publication_allowed"],
                parallel_fr_dyu=flags["parallel_fr_dyu"],
                parallel_en_dyu=flags["parallel_en_dyu"],
                quality=_required_string(data, "quality", f"sources[{index}]"),
                domain=_required_string(data, "domain", f"sources[{index}]"),
                country_region=_required_string(
                    data,
                    "country_region",
                    f"sources[{index}]",
                ),
                status=_required_string(data, "status", f"sources[{index}]"),
                recommended_use=_required_string(
                    data,
                    "recommended_use",
                    f"sources[{index}]",
                ),
            )
        )
    return tuple(entries)

"""Sequential, non-persistent access to translation providers."""

from __future__ import annotations

import math
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from ivoirevoice.exceptions import (
    ConfigError,
    TranslationDirectionUnavailableError,
    TranslationFailedError,
    TranslationProviderUnavailableError,
    TranslationTextTooLongError,
)
from ivoirevoice.translation.base import (
    CapabilityStatus,
    TranslationDirection,
    TranslationProvider,
    TranslationResult,
)
from ivoirevoice.translation.capabilities import CapabilityRegistry, TranslationCapability
from ivoirevoice.translation.languages import IVOIREVOICE_LANGUAGE_CODES, provider_language_code
from ivoirevoice.translation.nllb import NLLBSettings, NLLBTranslationProvider

ProviderFactory = Callable[[], TranslationProvider]
PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
PUBLIC_MODEL_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
ENVIRONMENT_VARIABLE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
ALLOWED_PROVIDER_KINDS = {"nllb_200"}
ALLOWED_DEVICES = {"cpu", "cuda", "cuda:0"}
ALLOWED_STATUSES: set[str] = {"available", "experimental", "coming_soon", "unavailable"}


@dataclass(frozen=True, slots=True)
class TranslationProviderDefinition:
    """Validated public metadata and private runtime references for one provider."""

    provider_id: str
    kind: str
    public_model_id: str
    revision: str
    status: CapabilityStatus
    directions: tuple[TranslationDirection, ...]
    device: str
    local_files_only: bool
    model_reference: str | Path
    cache_dir: Path | None


@dataclass(frozen=True, slots=True)
class TranslationCatalog:
    """Translation limits and provider metadata loaded without model weights."""

    max_text_characters: int
    timeout_seconds: float
    providers: tuple[TranslationProviderDefinition, ...]


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"La section {label} doit être un objet YAML.")
    return cast(dict[str, Any], dict(value))


def _required_string(data: Mapping[str, Any], field: str, label: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label}.{field} doit être une chaîne non vide.")
    return value.strip()


def _positive_int(data: Mapping[str, Any], field: str, label: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{label}.{field} doit être un entier strictement positif.")
    return value


def _positive_number(data: Mapping[str, Any], field: str, label: str) -> float:
    value = data.get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{label}.{field} doit être strictement positif.")
    return float(value)


def _direction(value: object, label: str) -> TranslationDirection:
    if not isinstance(value, str) or "->" not in value:
        raise ConfigError(f"{label} doit utiliser la forme source->cible.")
    source, target = (part.strip().lower() for part in value.split("->", maxsplit=1))
    if source not in IVOIREVOICE_LANGUAGE_CODES or target not in IVOIREVOICE_LANGUAGE_CODES:
        raise ConfigError(f"{label} utilise une langue inconnue.")
    if source == target:
        raise ConfigError(f"{label} ne peut pas utiliser deux langues identiques.")
    return source, target


def load_translation_catalog(path: str | Path | None = None) -> TranslationCatalog:
    """Load and validate translation metadata without loading or downloading weights."""

    source = (
        Path(path)
        if path is not None
        else _repository_root() / "configs" / "translation" / "providers.yaml"
    )
    try:
        raw: object = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError("Impossible de lire la configuration de traduction.") from exc
    root = _mapping(raw, "racine")
    translation = _mapping(root.get("translation"), "translation")
    providers_raw = _mapping(translation.get("providers"), "translation.providers")
    max_characters = _positive_int(translation, "max_text_characters", "translation")
    timeout = _positive_number(translation, "timeout_seconds", "translation")
    if max_characters > 10_000 or timeout > 120:
        raise ConfigError("Les limites publiques de traduction sont trop élevées.")

    providers: list[TranslationProviderDefinition] = []
    seen_directions: set[TranslationDirection] = set()
    for provider_id, value in providers_raw.items():
        label = f"translation.providers.{provider_id}"
        if not PROVIDER_ID_PATTERN.fullmatch(provider_id):
            raise ConfigError(f"{label} utilise un identifiant invalide.")
        data = _mapping(value, label)
        kind = _required_string(data, "kind", label)
        if kind not in ALLOWED_PROVIDER_KINDS:
            raise ConfigError(f"{label}.kind n'est pas pris en charge.")
        public_model_id = _required_string(data, "model_id", label)
        if not PUBLIC_MODEL_ID_PATTERN.fullmatch(public_model_id):
            raise ConfigError(f"{label}.model_id doit être un identifiant public.")
        revision = _required_string(data, "revision", label)
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ConfigError(f"{label}.revision doit être un hash Git de 40 caractères.")
        status_value = _required_string(data, "status", label)
        if status_value not in ALLOWED_STATUSES:
            raise ConfigError(f"{label}.status est invalide.")
        status = cast(CapabilityStatus, status_value)
        device = _required_string(data, "device", label)
        if device not in ALLOWED_DEVICES:
            raise ConfigError(f"{label}.device est invalide.")
        local_only = data.get("local_files_only")
        if local_only is not True:
            raise ConfigError(f"{label} doit rester local_files_only.")
        raw_directions = data.get("directions")
        if not isinstance(raw_directions, list) or not raw_directions:
            raise ConfigError(f"{label}.directions doit être une liste non vide.")
        directions = tuple(
            _direction(item, f"{label}.directions[{index}]")
            for index, item in enumerate(raw_directions)
        )
        if len(set(directions)) != len(directions) or seen_directions.intersection(directions):
            raise ConfigError("Les directions actives doivent être uniques.")
        for source_code, target_code in directions:
            provider_language_code(kind, source_code)
            provider_language_code(kind, target_code)
        seen_directions.update(directions)

        model_path_variable = _required_string(data, "model_path_environment_variable", label)
        if not ENVIRONMENT_VARIABLE_PATTERN.fullmatch(model_path_variable):
            raise ConfigError(f"{label}.model_path_environment_variable est invalide.")
        configured_path = os.getenv(model_path_variable)
        configured_model_path = (
            Path(configured_path).expanduser().resolve() if configured_path else None
        )
        if configured_model_path and configured_model_path.is_relative_to(_repository_root()):
            raise ConfigError("Les poids de traduction doivent rester hors du dépôt.")
        model_reference: str | Path = configured_model_path or public_model_id
        cache_variable = _required_string(data, "cache_environment_variable", label)
        if not ENVIRONMENT_VARIABLE_PATTERN.fullmatch(cache_variable):
            raise ConfigError(f"{label}.cache_environment_variable est invalide.")
        configured_cache = os.getenv(cache_variable)
        cache_dir = Path(configured_cache).expanduser().resolve() if configured_cache else None
        if cache_dir and cache_dir.is_relative_to(_repository_root()):
            raise ConfigError("Le cache de traduction doit rester hors du dépôt.")
        providers.append(
            TranslationProviderDefinition(
                provider_id=provider_id,
                kind=kind,
                public_model_id=public_model_id,
                revision=revision,
                status=status,
                directions=directions,
                device=device,
                local_files_only=local_only,
                model_reference=model_reference,
                cache_dir=cache_dir,
            )
        )
    return TranslationCatalog(max_characters, timeout, tuple(providers))


def build_capability_registry(catalog: TranslationCatalog) -> CapabilityRegistry:
    capabilities = tuple(
        TranslationCapability(source, target, provider.provider_id, provider.status)
        for provider in catalog.providers
        for source, target in provider.directions
    )
    return CapabilityRegistry(capabilities)


def build_provider_factories(catalog: TranslationCatalog) -> dict[str, ProviderFactory]:
    factories: dict[str, ProviderFactory] = {}
    for definition in catalog.providers:
        if definition.kind != "nllb_200":
            raise ConfigError("Le type de fournisseur configuré n'est pas implémenté.")

        def factory(item: TranslationProviderDefinition = definition) -> TranslationProvider:
            return NLLBTranslationProvider(
                NLLBSettings(
                    provider_id=item.provider_id,
                    public_model_id=item.public_model_id,
                    revision=item.revision,
                    model_reference=item.model_reference,
                    cache_dir=item.cache_dir,
                    device=item.device,
                    local_files_only=item.local_files_only,
                ),
                frozenset(item.directions),
            )

        factories[definition.provider_id] = factory
    return factories


class TranslationService:
    """Validate, serialize and release one provider per translation request."""

    def __init__(
        self,
        catalog: TranslationCatalog,
        capabilities: CapabilityRegistry,
        provider_factories: Mapping[str, ProviderFactory],
    ) -> None:
        self.catalog = catalog
        self.capabilities = capabilities
        self._provider_factories = dict(provider_factories)
        self._lock = threading.Lock()

    def translate(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> TranslationResult:
        normalized = text.strip()
        if not normalized:
            raise TranslationFailedError("Le texte source est vide.")
        if len(normalized) > self.catalog.max_text_characters:
            raise TranslationTextTooLongError("Le texte dépasse la limite configurée.")
        capability = self.capabilities.resolve(source_language, target_language)
        factory = self._provider_factories.get(capability.provider_id)
        if factory is None:
            raise TranslationProviderUnavailableError("Le fournisseur n'est pas configuré.")

        with self._lock:
            provider = factory()
            if not provider.supports(source_language, target_language):
                raise TranslationDirectionUnavailableError(
                    "La capacité et le fournisseur sont incohérents."
                )
            try:
                provider.load()
                result = provider.translate(normalized, source_language, target_language)
            finally:
                provider.unload()
        if (
            not result.text.strip()
            or result.source_language != source_language
            or result.target_language != target_language
            or result.provider != capability.provider_id
            or result.model != provider.public_model_name
            or not PUBLIC_MODEL_ID_PATTERN.fullmatch(result.model)
            or result.status != "completed"
            or not math.isfinite(result.latency_ms)
            or result.latency_ms < 0
        ):
            raise TranslationFailedError("Le résultat de traduction est invalide.")
        return result

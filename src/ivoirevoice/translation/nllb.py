"""Local-only NLLB adapter for explicitly experimental translation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from ivoirevoice.exceptions import (
    BackendNotLoadedError,
    TranslationDirectionUnavailableError,
    TranslationFailedError,
    TranslationProviderUnavailableError,
)
from ivoirevoice.translation.base import (
    LocalTranslationProvider,
    TranslationDirection,
    TranslationResult,
)
from ivoirevoice.translation.languages import provider_language_code

NLLBRuntimeLoader = Callable[["NLLBSettings"], tuple[Any, Any]]


@dataclass(frozen=True, slots=True)
class NLLBSettings:
    """Pinned, local-only NLLB runtime settings."""

    provider_id: str
    public_model_id: str
    revision: str
    model_reference: str | Path
    cache_dir: Path | None
    device: str
    max_input_tokens: int = 512
    max_new_tokens: int = 512
    num_beams: int = 4
    local_files_only: bool = True


def _load_transformers_runtime(settings: NLLBSettings) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        common = {
            "revision": settings.revision,
            "cache_dir": settings.cache_dir,
            "local_files_only": settings.local_files_only,
        }
        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            settings.model_reference,
            **common,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.model_reference, **common)
        model.to(settings.device)
        model.eval()
        return tokenizer, model
    except Exception as exc:
        raise TranslationProviderUnavailableError(
            "Le fournisseur de traduction local n'est pas disponible."
        ) from exc


class NLLBTranslationProvider(LocalTranslationProvider):
    """Translate with NLLB while keeping weights and paths outside public output."""

    def __init__(
        self,
        settings: NLLBSettings,
        supported_directions: frozenset[TranslationDirection],
        *,
        runtime_loader: NLLBRuntimeLoader | None = None,
    ) -> None:
        self._settings = settings
        self._supported_directions = supported_directions
        self._runtime_loader = runtime_loader or _load_transformers_runtime
        self._tokenizer: Any | None = None
        self._model: Any | None = None

    @property
    def provider_id(self) -> str:
        return self._settings.provider_id

    @property
    def public_model_name(self) -> str:
        return self._settings.public_model_id

    @property
    def supported_directions(self) -> frozenset[TranslationDirection]:
        return self._supported_directions

    def load(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        self._tokenizer, self._model = self._runtime_loader(self._settings)

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
    ) -> TranslationResult:
        if self._tokenizer is None or self._model is None:
            raise BackendNotLoadedError("Le fournisseur doit être chargé avant traduction.")
        if not self.supports(source_language, target_language):
            raise TranslationDirectionUnavailableError(
                "La direction n'est pas déclarée par ce fournisseur."
            )

        source_code = provider_language_code("nllb_200", source_language)
        target_code = provider_language_code("nllb_200", target_language)
        started_at = perf_counter()
        try:
            self._tokenizer.src_lang = source_code
            encoded = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self._settings.max_input_tokens,
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(self._settings.device)
            target_token = self._tokenizer.convert_tokens_to_ids(target_code)
            unknown_token = getattr(self._tokenizer, "unk_token_id", None)
            if (
                not isinstance(target_token, int)
                or target_token < 0
                or target_token == unknown_token
            ):
                raise TranslationFailedError("Le token de langue cible est invalide.")
            generated = self._model.generate(
                **encoded,
                forced_bos_token_id=target_token,
                max_new_tokens=self._settings.max_new_tokens,
                num_beams=self._settings.num_beams,
            )
            translated = self._tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )[0].strip()
        except TranslationFailedError:
            raise
        except Exception as exc:
            raise TranslationFailedError("La traduction a échoué.") from exc

        latency_ms = (perf_counter() - started_at) * 1_000
        if not translated or not math.isfinite(latency_ms) or latency_ms < 0:
            raise TranslationFailedError("Le résultat du fournisseur est invalide.")
        return TranslationResult(
            text=translated,
            source_language=source_language,  # type: ignore[arg-type]
            target_language=target_language,  # type: ignore[arg-type]
            provider=self.provider_id,
            model=self.public_model_name,
            status="completed",
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        self._tokenizer = None
        self._model = None
        if self._settings.device.startswith("cuda"):
            try:
                import torch

                torch.cuda.empty_cache()
            except (ImportError, RuntimeError):
                pass

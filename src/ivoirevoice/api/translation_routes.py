"""Versioned, privacy-safe translation HTTP adapter."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, Request

from ivoirevoice.api.schemas import (
    CreateTranslationRequest,
    PublicTranslationCapability,
    PublicTranslationResponse,
    TranslationCapabilitiesResponse,
)
from ivoirevoice.exceptions import (
    APIError,
    BackendNotLoadedError,
    TranslationDirectionUnavailableError,
    TranslationFailedError,
    TranslationProviderUnavailableError,
    TranslationTextTooLongError,
)
from ivoirevoice.services.translation_service import (
    TranslationCatalog,
    TranslationService,
    build_capability_registry,
    build_provider_factories,
    load_translation_catalog,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TranslationAPIServices:
    """Injectable translation metadata and service, built without loading weights."""

    catalog: TranslationCatalog
    translation: TranslationService


def build_translation_api_services() -> TranslationAPIServices:
    catalog = load_translation_catalog()
    capabilities = build_capability_registry(catalog)
    return TranslationAPIServices(
        catalog=catalog,
        translation=TranslationService(catalog, capabilities, build_provider_factories(catalog)),
    )


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else f"req_{uuid4().hex}"


def _safe_log(
    *,
    request_id: str,
    provider_id: str,
    source_language: str,
    target_language: str,
    status: str,
    elapsed_seconds: float,
    error_code: str | None = None,
) -> None:
    LOGGER.info(
        "translation_request request_id=%s provider_id=%s source_language=%s "
        "target_language=%s status=%s processing_duration_seconds=%.6f error_code=%s",
        request_id,
        provider_id,
        source_language,
        target_language,
        status,
        elapsed_seconds,
        error_code or "none",
    )


def _error(
    *,
    request_id: str,
    provider_id: str,
    source_language: str,
    target_language: str,
    started_at: float,
    status_code: int,
    code: str,
    message: str,
) -> APIError:
    _safe_log(
        request_id=request_id,
        provider_id=provider_id,
        source_language=source_language,
        target_language=target_language,
        status="failed",
        elapsed_seconds=perf_counter() - started_at,
        error_code=code,
    )
    return APIError(status_code=status_code, code=code, message=message)


def create_translation_router(services: TranslationAPIServices) -> APIRouter:
    """Create translation routes over an injected, model-agnostic service."""

    router = APIRouter()

    @router.get(
        "/api/v1/translation-capabilities",
        response_model=TranslationCapabilitiesResponse,
        tags=["discovery"],
    )
    async def capabilities() -> TranslationCapabilitiesResponse:
        return TranslationCapabilitiesResponse(
            capabilities=[
                PublicTranslationCapability(
                    source_language=capability.source_language,
                    target_language=capability.target_language,
                    provider_id=capability.provider_id,
                    status=capability.status,
                )
                for capability in services.translation.capabilities.capabilities
            ],
            max_text_characters=services.catalog.max_text_characters,
        )

    @router.post(
        "/api/v1/translations",
        response_model=PublicTranslationResponse,
        tags=["translation"],
    )
    async def translate(
        request: Request,
        payload: CreateTranslationRequest,
    ) -> PublicTranslationResponse:
        request_id = _request_id(request)
        started_at = perf_counter()
        source = payload.source_language
        target = payload.target_language
        if source == target:
            raise _error(
                request_id=request_id,
                provider_id="unknown",
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=422,
                code="translation_direction_unavailable",
                message="Direction de traduction indisponible.",
            )
        try:
            capability = services.translation.capabilities.resolve(source, target)
        except TranslationDirectionUnavailableError as exc:
            raise _error(
                request_id=request_id,
                provider_id="unknown",
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=422,
                code="translation_direction_unavailable",
                message="Direction de traduction indisponible.",
            ) from exc

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivoirevoice-translation")
        future = asyncio.get_running_loop().run_in_executor(
            executor,
            partial(
                services.translation.translate,
                text=payload.text,
                source_language=source,
                target_language=target,
            ),
        )
        try:
            result = await asyncio.wait_for(future, timeout=services.catalog.timeout_seconds)
        except TimeoutError as exc:
            raise _error(
                request_id=request_id,
                provider_id=capability.provider_id,
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=504,
                code="translation_timeout",
                message="Le fournisseur de traduction a dépassé le délai autorisé.",
            ) from exc
        except TranslationTextTooLongError as exc:
            raise _error(
                request_id=request_id,
                provider_id=capability.provider_id,
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=413,
                code="text_too_long",
                message="Texte trop long.",
            ) from exc
        except TranslationProviderUnavailableError as exc:
            raise _error(
                request_id=request_id,
                provider_id=capability.provider_id,
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=503,
                code="translation_provider_unavailable",
                message="Fournisseur de traduction indisponible.",
            ) from exc
        except (TranslationFailedError, BackendNotLoadedError) as exc:
            raise _error(
                request_id=request_id,
                provider_id=capability.provider_id,
                source_language=source,
                target_language=target,
                started_at=started_at,
                status_code=422,
                code="translation_failed",
                message="La traduction a échoué.",
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        elapsed = perf_counter() - started_at
        _safe_log(
            request_id=request_id,
            provider_id=capability.provider_id,
            source_language=source,
            target_language=target,
            status="completed",
            elapsed_seconds=elapsed,
        )
        return PublicTranslationResponse(
            id=f"tl_{uuid4().hex}",
            status="completed",
            source_language=result.source_language,
            target_language=result.target_language,
            translated_text=result.text,
            provider_id=result.provider,
            model=result.model,
            reliability=capability.status,
            experimental=capability.experimental,
            processing_seconds=result.latency_ms / 1_000,
        )

    return router

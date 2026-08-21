from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from ivoirevoice.api.app import create_app
from ivoirevoice.api.translation_routes import TranslationAPIServices
from ivoirevoice.exceptions import TranslationProviderUnavailableError
from ivoirevoice.services.translation_service import TranslationCatalog, TranslationService
from ivoirevoice.translation.base import (
    TranslationDirection,
    TranslationProvider,
    TranslationResult,
)
from ivoirevoice.translation.capabilities import CapabilityRegistry, TranslationCapability

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeProvider(TranslationProvider):
    def __init__(
        self,
        events: list[str],
        *,
        delay: float = 0,
        unavailable: bool = False,
    ) -> None:
        self.events = events
        self.delay = delay
        self.unavailable = unavailable

    @property
    def provider_id(self) -> str:
        return "fake_provider"

    @property
    def public_model_name(self) -> str:
        return "public/fake-model"

    @property
    def supported_directions(self) -> frozenset[TranslationDirection]:
        return frozenset({("fr", "en")})

    def load(self) -> None:
        self.events.append("load")
        if self.unavailable:
            raise TranslationProviderUnavailableError("/private/model/path")

    def translate(self, text: str, source_language: str, target_language: str) -> TranslationResult:
        self.events.append("translate")
        if self.delay:
            time.sleep(self.delay)
        return TranslationResult(
            text="synthetic translated result",
            source_language="fr",
            target_language="en",
            provider=self.provider_id,
            model=self.public_model_name,
            status="completed",
            latency_ms=10,
        )

    def unload(self) -> None:
        self.events.append("unload")


def _services(
    factory: Callable[[], TranslationProvider],
    *,
    timeout: float = 1,
) -> TranslationAPIServices:
    catalog = TranslationCatalog(max_text_characters=40, timeout_seconds=timeout, providers=())
    capabilities = CapabilityRegistry(
        (TranslationCapability("fr", "en", "fake_provider", "experimental"),)
    )
    return TranslationAPIServices(
        catalog=catalog,
        translation=TranslationService(
            catalog,
            capabilities,
            {"fake_provider": factory},
        ),
    )


async def _client(services: TranslationAPIServices) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app(translation_services=services))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_capability_discovery_does_not_construct_provider() -> None:
    constructed: list[str] = []
    services = _services(lambda: constructed.append("created") or FakeProvider([]))
    async for client in _client(services):
        response = await client.get("/api/v1/translation-capabilities")
        languages = await client.get("/api/v1/languages")

    assert response.status_code == 200
    assert response.json() == {
        "capabilities": [
            {
                "source_language": "fr",
                "target_language": "en",
                "provider_id": "fake_provider",
                "status": "experimental",
            }
        ],
        "max_text_characters": 40,
    }
    french = next(item for item in languages.json()["languages"] if item["code"] == "fr")
    assert french["translation_targets"]["en"] == "experimental"
    assert constructed == []


async def test_translation_is_synchronous_ephemeral_and_logs_metadata_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []
    services = _services(lambda: FakeProvider(events))
    private_input = "confidential source value"
    caplog.set_level(logging.INFO)
    async for client in _client(services):
        response = await client.post(
            "/api/v1/translations",
            json={
                "text": private_input,
                "source_language": "fr",
                "target_language": "en",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "id": payload["id"],
        "status": "completed",
        "source_language": "fr",
        "target_language": "en",
        "translated_text": "synthetic translated result",
        "provider_id": "fake_provider",
        "model": "public/fake-model",
        "reliability": "experimental",
        "experimental": True,
        "processing_seconds": 0.01,
    }
    assert payload["id"].startswith("tl_")
    assert events == ["load", "translate", "unload"]
    assert private_input not in caplog.text
    assert "synthetic translated result" not in caplog.text
    assert "/private/" not in response.text + caplog.text


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ({"text": "source", "source_language": "en", "target_language": "fr"},
         "translation_direction_unavailable"),
        ({"text": "source", "source_language": "fr", "target_language": "fr"},
         "translation_direction_unavailable"),
        ({"text": "x" * 41, "source_language": "fr", "target_language": "en"},
         "text_too_long"),
    ],
)
async def test_translation_validation_errors_are_stable(
    payload: dict[str, str],
    expected_code: str,
) -> None:
    services = _services(lambda: FakeProvider([]))
    async for client in _client(services):
        response = await client.post("/api/v1/translations", json=payload)
    assert response.status_code in {413, 422}
    assert response.json()["error"]["code"] == expected_code
    assert "source" not in response.text


async def test_unavailable_provider_is_sanitized_and_unloaded() -> None:
    events: list[str] = []
    services = _services(lambda: FakeProvider(events, unavailable=True))
    async for client in _client(services):
        response = await client.post(
            "/api/v1/translations",
            json={"text": "source", "source_language": "fr", "target_language": "en"},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "translation_provider_unavailable"
    assert "/private/" not in response.text
    assert events == ["load", "unload"]


async def test_translation_timeout_is_safe() -> None:
    events: list[str] = []
    services = _services(lambda: FakeProvider(events, delay=0.05), timeout=0.005)
    async for client in _client(services):
        response = await client.post(
            "/api/v1/translations",
            json={"text": "source", "source_language": "fr", "target_language": "en"},
        )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "translation_timeout"


async def test_translation_requires_a_bounded_content_length() -> None:
    services = _services(lambda: FakeProvider([]))
    async for client in _client(services):
        request = client.build_request(
            "POST",
            "/api/v1/translations",
            content=b'{"text":"source","source_language":"fr","target_language":"en"}',
            headers={"Content-Type": "application/json"},
        )
        del request.headers["Content-Length"]
        response = await client.send(request)
    assert response.status_code == 411
    assert response.json()["error"]["code"] == "invalid_request"

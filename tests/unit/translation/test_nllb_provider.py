from __future__ import annotations

from typing import Any

import pytest

from ivoirevoice.exceptions import BackendNotLoadedError, TranslationDirectionUnavailableError
from ivoirevoice.translation.nllb import NLLBSettings, NLLBTranslationProvider


class FakeBatch(dict[str, object]):
    def __init__(self) -> None:
        super().__init__({"input_ids": [[1, 2]]})
        self.device: str | None = None

    def to(self, device: str) -> FakeBatch:
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self) -> None:
        self.src_lang = ""
        self.batch = FakeBatch()

    def __call__(self, text: str, **kwargs: object) -> FakeBatch:
        assert text == "source synthétique"
        assert kwargs["max_length"] == 512
        return self.batch

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == "eng_Latn"
        return 42

    def batch_decode(self, generated: object, **kwargs: object) -> list[str]:
        assert generated == [[7, 8]]
        assert kwargs["skip_special_tokens"] is True
        return ["synthetic result"]


class FakeModel:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def generate(self, **kwargs: Any) -> list[list[int]]:
        self.kwargs = kwargs
        return [[7, 8]]


def _provider() -> tuple[NLLBTranslationProvider, FakeTokenizer, FakeModel]:
    tokenizer = FakeTokenizer()
    model = FakeModel()
    settings = NLLBSettings(
        provider_id="nllb_test",
        public_model_id="public/model",
        revision="a" * 40,
        model_reference="public/model",
        cache_dir=None,
        device="cpu",
    )
    provider = NLLBTranslationProvider(
        settings,
        frozenset({("fr", "en")}),
        runtime_loader=lambda _settings: (tokenizer, model),
    )
    return provider, tokenizer, model


def test_nllb_provider_requires_load_and_exact_direction() -> None:
    provider, _, _ = _provider()
    with pytest.raises(BackendNotLoadedError):
        provider.translate("source synthétique", "fr", "en")
    provider.load()
    with pytest.raises(TranslationDirectionUnavailableError):
        provider.translate("source synthétique", "en", "fr")


def test_nllb_provider_uses_explicit_language_tokens_and_public_metadata() -> None:
    provider, tokenizer, model = _provider()
    provider.load()
    result = provider.translate("source synthétique", "fr", "en")
    assert tokenizer.src_lang == "fra_Latn"
    assert tokenizer.batch.device == "cpu"
    assert model.kwargs["forced_bos_token_id"] == 42
    assert model.kwargs["num_beams"] == 4
    assert result.text == "synthetic result"
    assert result.provider == "nllb_test"
    assert result.model == "public/model"
    assert result.status == "completed"
    provider.unload()
    with pytest.raises(BackendNotLoadedError):
        provider.translate("source synthétique", "fr", "en")

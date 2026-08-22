from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from ivoirevoice.exceptions import ConfigError

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "prepare_flores_translation_eval.py"
SPEC = importlib.util.spec_from_file_location("prepare_flores_translation_eval", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare_module
SPEC.loader.exec_module(prepare_module)


def _archive(path: Path) -> str:
    with tarfile.open(path, "w:gz") as archive:
        for code, prefix in (
            ("fra_Latn", "français"),
            ("eng_Latn", "english"),
            ("dyu_Latn", "dioula fixture"),
        ):
            content = "\n".join(f"{prefix} {index}" for index in range(5)).encode()
            info = tarfile.TarInfo(f"flores200_dataset/dev/{code}.dev")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prepare_creates_six_aligned_canonical_files_without_public_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    output = repository / "translation_data" / "evaluation"
    archive = tmp_path / "flores.tar.gz"
    digest = _archive(archive)
    monkeypatch.setattr(prepare_module, "_repository_root", lambda: repository)

    hashes = prepare_module.prepare(
        archive_path=archive,
        output_root=output,
        expected_archive_sha256=digest,
        sample_count=3,
        seed=42,
    )

    assert len(hashes) == 6
    fr_en = output / "fr_en" / "evaluation.jsonl"
    records = [json.loads(line) for line in fr_en.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3
    assert all(record["license"] == "CC-BY-SA-4.0" for record in records)
    assert all(record["source_language"] == "fr" for record in records)
    assert all(record["target_language"] == "en" for record in records)


def test_prepare_rejects_wrong_hash_and_asr_like_archive_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    output = repository / "translation_data" / "evaluation"
    archive = tmp_path / "flores.tar.gz"
    _archive(archive)
    monkeypatch.setattr(prepare_module, "_repository_root", lambda: repository)
    with pytest.raises(ConfigError, match="hash"):
        prepare_module.prepare(
            archive_path=archive,
            output_root=output,
            expected_archive_sha256="0" * 64,
            sample_count=3,
            seed=42,
        )

    protected = tmp_path / "voices_data" / "flores.tar.gz"
    protected.parent.mkdir()
    protected.write_bytes(archive.read_bytes())
    with pytest.raises(ConfigError, match="ASR privé"):
        prepare_module.prepare(
            archive_path=protected,
            output_root=output,
            expected_archive_sha256=hashlib.sha256(protected.read_bytes()).hexdigest(),
            sample_count=3,
            seed=42,
        )

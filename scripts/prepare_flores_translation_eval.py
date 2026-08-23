"""Derive canonical, ignored evaluation JSONL files from official FLORES-200."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import unicodedata
from pathlib import Path

from ivoirevoice.exceptions import ConfigError
from ivoirevoice.translation.evaluation import DIRECTION_IDS, sha256_file

FLORES_SOURCE_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_LICENSE = "CC-BY-SA-4.0"
LANGUAGE_FILES = {
    "fr": "fra_Latn",
    "en": "eng_Latn",
    "dyu": "dyu_Latn",
}
FORBIDDEN_PATH_PARTS = {
    "artifacts",
    "checkpoints",
    "final_holdout",
    "final-holdout",
    "voices_data",
    "voices-data",
}


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _validate_paths(archive: Path, output_root: Path) -> tuple[Path, Path]:
    source = archive.expanduser().resolve()
    destination = output_root.expanduser().resolve()
    if not source.is_file() or source.is_symlink() or source.is_relative_to(_repository_root()):
        raise ConfigError("L'archive FLORES doit être un fichier externe régulier.")
    if {part.lower() for part in source.parts}.intersection(FORBIDDEN_PATH_PARTS):
        raise ConfigError("L'archive FLORES ne peut pas provenir d'un espace ASR privé.")
    expected_root = (_repository_root() / "translation_data" / "evaluation").resolve()
    if destination != expected_root:
        raise ConfigError("La sélection locale doit rester sous translation_data/evaluation.")
    return source, destination


def _read_language_lines(archive: tarfile.TarFile, provider_code: str) -> tuple[str, ...]:
    accepted_names = {
        f"flores200_dataset/dev/{provider_code}.dev",
        f"./flores200_dataset/dev/{provider_code}.dev",
    }
    matches = [member for member in archive.getmembers() if member.name in accepted_names]
    if len(matches) != 1:
        raise ConfigError("L'archive FLORES ne contient pas une langue obligatoire.")
    member = matches[0]
    if not member.isfile() or member.size <= 0 or member.size > 10 * 1024 * 1024:
        raise ConfigError("Un membre FLORES obligatoire est invalide.")
    extracted = archive.extractfile(member)
    if extracted is None:
        raise ConfigError("Impossible de lire un membre FLORES obligatoire.")
    try:
        content = extracted.read().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ConfigError("Impossible de décoder les données FLORES.") from exc
    lines = tuple(unicodedata.normalize("NFC", line.strip()) for line in content.splitlines())
    if not lines or any(not line or "\r" in line or "\n" in line for line in lines):
        raise ConfigError("Une phrase FLORES est vide ou invalide.")
    return lines


def _selected_indices(item_count: int, sample_count: int, seed: int) -> tuple[int, ...]:
    if sample_count <= 0 or sample_count > item_count:
        raise ConfigError("Le nombre d'échantillons FLORES est invalide.")
    ranked = sorted(
        range(item_count),
        key=lambda index: hashlib.sha256(f"{seed}:{index}".encode()).hexdigest(),
    )
    return tuple(sorted(ranked[:sample_count]))


def _atomic_same_or_new(path: Path, content: str) -> None:
    encoded = content.encode("utf-8")
    if path.exists():
        if path.is_file() and path.read_bytes() == encoded:
            return
        raise ConfigError("Une sélection locale différente existe déjà.")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare(
    *,
    archive_path: Path,
    output_root: Path,
    expected_archive_sha256: str,
    sample_count: int,
    seed: int,
) -> dict[str, str]:
    """Create six aligned private files and return only their aggregate hashes."""

    archive_path, output_root = _validate_paths(archive_path, output_root)
    if not len(expected_archive_sha256) == 64 or not all(
        character in "0123456789abcdef" for character in expected_archive_sha256
    ):
        raise ConfigError("Le hash attendu de l'archive est invalide.")
    if sha256_file(archive_path) != expected_archive_sha256:
        raise ConfigError("Le hash de l'archive FLORES ne correspond pas à la sélection approuvée.")
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            language_lines = {
                language: _read_language_lines(archive, provider_code)
                for language, provider_code in LANGUAGE_FILES.items()
            }
    except (OSError, tarfile.TarError) as exc:
        raise ConfigError("Impossible d'ouvrir l'archive FLORES.") from exc
    counts = {len(lines) for lines in language_lines.values()}
    if len(counts) != 1:
        raise ConfigError("Les fichiers FLORES ne sont pas alignés.")
    item_count = counts.pop()
    indices = _selected_indices(item_count, sample_count, seed)
    hashes: dict[str, str] = {}
    for direction, direction_id in DIRECTION_IDS.items():
        records: list[str] = []
        for index in indices:
            record = {
                "id": f"flores_dev_{index + 1:04d}",
                "source_language": direction[0],
                "target_language": direction[1],
                "source_text": language_lines[direction[0]][index],
                "reference_text": language_lines[direction[1]][index],
                "license": FLORES_LICENSE,
                "source": FLORES_SOURCE_URL,
            }
            records.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
        destination = output_root / direction_id / "evaluation.jsonl"
        _atomic_same_or_new(destination, "\n".join(records) + "\n")
        hashes[direction_id] = sha256_file(destination)
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-archive-sha256", required=True)
    parser.add_argument("--sample-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    try:
        hashes = prepare(
            archive_path=arguments.archive,
            output_root=arguments.output_root,
            expected_archive_sha256=arguments.expected_archive_sha256,
            sample_count=arguments.sample_count,
            seed=arguments.seed,
        )
    except ConfigError as exc:
        print(f"ERREUR: {exc}")
        return 1
    print(f"FLORES directions prepared: {len(hashes)}")
    print(f"Samples per direction: {arguments.sample_count}")
    for direction_id, digest in sorted(hashes.items()):
        print(f"{direction_id}: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

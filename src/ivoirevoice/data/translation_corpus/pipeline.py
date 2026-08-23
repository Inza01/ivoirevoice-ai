"""Non-destructive import, audit, deduplication, review and split pipeline."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import string
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from ivoirevoice.data.translation_corpus.contracts import (
    LanguageVariety,
    LanguageVerification,
    LicenseDecision,
    ParallelPair,
    ProvenanceRecord,
    QualityStatus,
    ReviewerRole,
    ReviewEvent,
    ReviewStatus,
    SplitName,
)
from ivoirevoice.data.translation_corpus.settings import TranslationCorpusSettings
from ivoirevoice.exceptions import ConfigError

HTML_PATTERN = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
URL_ONLY_PATTERN = re.compile(r"^https?://\S+$", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")
RAW_PAIR_FIELDS = frozenset(
    {
        "id",
        "source_language",
        "target_language",
        "source_text",
        "target_text",
        "source_dataset",
        "source_license",
        "source_url",
        "provenance_id",
        "country",
        "variety",
        "source_label",
        "validated_label",
        "domain",
        "document_id",
        "license_decision",
        "language_verification",
    }
)


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Private processed records plus publication-safe aggregates."""

    pairs: tuple[ParallelPair, ...]
    near_duplicate_groups: tuple[tuple[str, ...], ...]
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Deterministic split proposal and aggregate evidence."""

    pairs: tuple[ParallelPair, ...]
    strategy: str
    counts: dict[str, int]


def normalize_parallel_text(value: str) -> str:
    """Apply NFC and whitespace normalization while preserving linguistic marks."""

    if not isinstance(value, str):
        raise ConfigError("Le texte parallèle doit être une chaîne Unicode.")
    return WHITESPACE_PATTERN.sub(" ", unicodedata.normalize("NFC", value).strip())


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise ConfigError(f"Fichier privé requis absent : {path.name}")
    rows: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
                raise ConfigError(f"{path.name}:{line_number} doit contenir un objet JSON.")
            rows.append(dict(raw))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Impossible de lire {path.name} : {exc}") from exc
    if not rows:
        raise ConfigError(f"Le fichier privé {path.name} ne contient aucune entrée.")
    return tuple(rows)


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
    temporary.replace(path)


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
    temporary.replace(path)


def _raw_string(raw: Mapping[str, Any], field: str, path: Path, index: int) -> str:
    value = raw[field]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path.name}:{index} champ '{field}' invalide ou vide.")
    return value


def import_raw_pairs(path: Path) -> tuple[ParallelPair, ...]:
    """Convert a strict private input into canonical normalized records."""

    pairs: list[ParallelPair] = []
    ids: set[str] = set()
    for index, raw in enumerate(_read_jsonl(path), 1):
        if set(raw) != RAW_PAIR_FIELDS:
            raise ConfigError(
                f"{path.name}:{index} schéma brut invalide; "
                f"absents={sorted(RAW_PAIR_FIELDS - set(raw))}, "
                f"inconnus={sorted(set(raw) - RAW_PAIR_FIELDS)}."
            )
        pair_id = _raw_string(raw, "id", path, index).strip()
        if pair_id in ids:
            raise ConfigError(f"Identifiant de paire dupliqué : {pair_id}")
        ids.add(pair_id)
        source_raw = _raw_string(raw, "source_text", path, index)
        target_raw = _raw_string(raw, "target_text", path, index)
        try:
            pair = ParallelPair(
                id=pair_id,
                source_language=_raw_string(raw, "source_language", path, index),
                target_language=_raw_string(raw, "target_language", path, index),
                source_text_raw=source_raw,
                target_text_raw=target_raw,
                source_text_normalized=normalize_parallel_text(source_raw),
                target_text_normalized=normalize_parallel_text(target_raw),
                source_dataset=_raw_string(raw, "source_dataset", path, index),
                source_license=_raw_string(raw, "source_license", path, index),
                source_url=_raw_string(raw, "source_url", path, index),
                provenance_id=_raw_string(raw, "provenance_id", path, index),
                country=_raw_string(raw, "country", path, index),
                variety=LanguageVariety(_raw_string(raw, "variety", path, index)),
                source_label=_raw_string(raw, "source_label", path, index),
                validated_label=_raw_string(raw, "validated_label", path, index),
                domain=_raw_string(raw, "domain", path, index),
                document_id=_raw_string(raw, "document_id", path, index),
                license_decision=LicenseDecision(
                    _raw_string(raw, "license_decision", path, index)
                ),
                language_verification=LanguageVerification(
                    _raw_string(raw, "language_verification", path, index)
                ),
            ).with_computed_hash()
        except ValueError as exc:
            raise ConfigError(f"{path.name}:{index} contient une valeur enum invalide.") from exc
        pairs.append(pair)
    return tuple(pairs)


def read_canonical_pairs(path: Path) -> tuple[ParallelPair, ...]:
    pairs = tuple(ParallelPair.from_dict(raw) for raw in _read_jsonl(path))
    ids = [pair.id for pair in pairs]
    if len(ids) != len(set(ids)):
        raise ConfigError("Le manifeste canonique contient des IDs dupliqués.")
    return pairs


def write_canonical_pairs(path: Path, pairs: Sequence[ParallelPair]) -> None:
    _atomic_jsonl(path, (pair.to_dict() for pair in pairs))


def read_provenance(path: Path) -> tuple[ProvenanceRecord, ...]:
    records = tuple(ProvenanceRecord.from_dict(raw) for raw in _read_jsonl(path))
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ConfigError("data_provenance.jsonl contient des IDs dupliqués.")
    return records


def _punctuation_ratio(text: str) -> float:
    if not text:
        return 1.0
    punctuation = sum(unicodedata.category(character).startswith("P") for character in text)
    return punctuation / len(text)


def _quality_flags(pair: ParallelPair, settings: TranslationCorpusSettings) -> set[str]:
    flags: set[str] = set(pair.quality_flags)
    for side, text in (
        ("source", pair.source_text_normalized),
        ("target", pair.target_text_normalized),
    ):
        if len(text) < settings.minimum_characters:
            flags.add(f"very_short_{side}")
        if len(text) > settings.maximum_characters:
            flags.add(f"very_long_{side}")
        if "\ufffd" in text or any(
            unicodedata.category(character) == "Cc" for character in text
        ):
            flags.add(f"garbled_encoding_{side}")
        if HTML_PATTERN.search(html.unescape(text)):
            flags.add(f"html_{side}")
        if URL_ONLY_PATTERN.fullmatch(text):
            flags.add(f"url_only_{side}")
        if not any(character.isalpha() for character in text):
            flags.add(f"non_language_{side}")
        if _punctuation_ratio(text) > settings.high_punctuation_ratio:
            flags.add(f"high_punctuation_ratio_{side}")
    if pair.source_text_normalized.casefold() == pair.target_text_normalized.casefold():
        flags.add("identical_source_target")
    if pair.language_verification is LanguageVerification.SUSPECTED_MISMATCH:
        flags.add("language_mismatch_suspected")
    if pair.variety is LanguageVariety.UNKNOWN_MANDING:
        flags.add("variety_unverified")
    if pair.license_decision is LicenseDecision.QUARANTINED:
        flags.add("license_quarantined")
    return flags


def _similarity_value(pair: ParallelPair) -> str:
    parts = sorted(
        (
            pair.source_text_normalized.casefold(),
            pair.target_text_normalized.casefold(),
        )
    )
    value = "\x1f".join(parts)
    return " ".join(value.translate(str.maketrans("", "", string.punctuation)).split())


def _shingles(value: str, width: int = 4) -> frozenset[str]:
    if len(value) <= width:
        return frozenset({value})
    return frozenset(value[index : index + width] for index in range(len(value) - width + 1))


def find_near_duplicate_groups(
    pairs: Sequence[ParallelPair],
    threshold: float,
) -> tuple[tuple[str, ...], ...]:
    """Find scalable high-similarity candidates without deleting them."""

    values = [_similarity_value(pair) for pair in pairs]
    shingles = [_shingles(value) for value in values]
    frequency = Counter(shingle for signature in shingles for shingle in signature)
    index: dict[str, list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()
    for current, signature in enumerate(shingles):
        selected = sorted(signature, key=lambda item: (frequency[item], item))[:8]
        for shingle in selected:
            for previous in index[shingle]:
                candidates.add((previous, current))
            index[shingle].append(current)
    parent = list(range(len(pairs)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in sorted(candidates):
        if pairs[left].sha256 == pairs[right].sha256:
            continue
        shorter, longer = sorted((len(values[left]), len(values[right])))
        if longer == 0 or shorter / longer < threshold:
            continue
        if SequenceMatcher(None, values[left], values[right], autojunk=False).ratio() >= threshold:
            union(left, right)
    grouped: dict[int, list[str]] = defaultdict(list)
    for index_value, pair in enumerate(pairs):
        grouped[find(index_value)].append(pair.id)
    return tuple(
        tuple(sorted(ids))
        for ids in sorted(grouped.values(), key=lambda value: value[0])
        if len(ids) > 1
    )


def audit_pairs(
    pairs: Sequence[ParallelPair],
    provenance: Sequence[ProvenanceRecord],
    settings: TranslationCorpusSettings,
) -> AuditResult:
    """Validate provenance, retain every row and reject exact duplicates only."""

    provenance_by_id = {record.id: record for record in provenance}
    if len(provenance_by_id) != len(provenance):
        raise ConfigError("Les identifiants de provenance doivent être uniques.")
    missing = sorted({pair.provenance_id for pair in pairs} - set(provenance_by_id))
    if missing:
        raise ConfigError(f"Provenance absente pour {len(missing)} identifiant(s).")
    for pair in pairs:
        record = provenance_by_id[pair.provenance_id]
        if (
            pair.source_dataset != record.dataset
            or pair.source_license != record.license
            or pair.source_url != record.source_url
            or pair.license_decision is not record.license_decision
        ):
            raise ConfigError("Une paire ne correspond pas à sa provenance déclarée.")
    normalized = tuple(
        replace(
            pair,
            source_text_normalized=normalize_parallel_text(pair.source_text_raw),
            target_text_normalized=normalize_parallel_text(pair.target_text_raw),
            sha256="",
        ).with_computed_hash()
        for pair in pairs
    )
    pair_groups: dict[str, list[int]] = defaultdict(list)
    source_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    target_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, pair in enumerate(normalized):
        pair_groups[pair.sha256].append(index)
        source_groups[(pair.source_language, pair.source_text_normalized.casefold())].append(index)
        target_groups[(pair.target_language, pair.target_text_normalized.casefold())].append(index)
    near_groups = find_near_duplicate_groups(normalized, settings.near_duplicate_threshold)
    near_ids = {pair_id for group in near_groups for pair_id in group}
    processed: list[ParallelPair] = []
    for index, pair in enumerate(normalized):
        flags = _quality_flags(pair, settings)
        pair_group = sorted(pair_groups[pair.sha256], key=lambda item: normalized[item].id)
        if len(pair_group) > 1:
            flags.add("exact_duplicate_pair")
        if len(source_groups[(pair.source_language, pair.source_text_normalized.casefold())]) > 1:
            flags.add("duplicate_source")
        if len(target_groups[(pair.target_language, pair.target_text_normalized.casefold())]) > 1:
            flags.add("duplicate_target")
        if pair.id in near_ids:
            flags.add("near_duplicate")
        exact_duplicate_rejected = len(pair_group) > 1 and index != pair_group[0]
        if exact_duplicate_rejected:
            quality_status = QualityStatus.REJECTED
            review_status = ReviewStatus.REJECTED
        elif flags:
            quality_status = QualityStatus.REVIEW_REQUIRED
            review_status = pair.review_status
        else:
            quality_status = QualityStatus.ACCEPTED
            review_status = pair.review_status
        processed.append(
            replace(
                pair,
                quality_flags=tuple(sorted(flags)),
                quality_status=quality_status,
                review_status=review_status,
            )
        )
    return AuditResult(
        pairs=tuple(processed),
        near_duplicate_groups=near_groups,
        summary=aggregate_summary(processed, near_groups),
    )


def aggregate_summary(
    pairs: Sequence[ParallelPair],
    near_groups: Sequence[Sequence[str]] = (),
) -> dict[str, Any]:
    """Build a sentence-free public summary."""

    def counts(values: Iterable[str]) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    flags = Counter(flag for pair in pairs for flag in pair.quality_flags)
    directions = (f"{pair.source_language}_{pair.target_language}" for pair in pairs)
    return {
        "schema_version": 1,
        "pair_count": len(pairs),
        "counts_by_direction": counts(directions),
        "counts_by_variety": counts(pair.variety.value for pair in pairs),
        "counts_by_domain": counts(pair.domain for pair in pairs),
        "counts_by_license": counts(pair.source_license for pair in pairs),
        "counts_by_license_decision": counts(pair.license_decision.value for pair in pairs),
        "counts_by_quality_status": counts(pair.quality_status.value for pair in pairs),
        "counts_by_review_status": counts(pair.review_status.value for pair in pairs),
        "counts_by_split": counts(pair.split.value for pair in pairs),
        "quality_flags": dict(sorted(flags.items())),
        "exact_duplicate_pairs": flags["exact_duplicate_pair"],
        "near_duplicate_groups": len(near_groups),
        "language_mismatch_suspected": flags["language_mismatch_suspected"],
        "double_reviewed_pairs": sum(pair.review_count >= 2 for pair in pairs),
        "contains_sentence_text": False,
        "status": "AGGREGATE_ONLY",
    }


def apply_review_events(
    pairs: Sequence[ParallelPair],
    events: Sequence[ReviewEvent],
) -> tuple[ParallelPair, ...]:
    """Fold private pseudonymous reviews into canonical pair-level decisions."""

    pair_ids = {pair.id for pair in pairs}
    if unknown := sorted({event.pair_id for event in events} - pair_ids):
        raise ConfigError(f"Des revues ciblent {len(unknown)} paire(s) inconnue(s).")
    grouped: dict[str, dict[str, ReviewEvent]] = defaultdict(dict)
    for event in events:
        grouped[event.pair_id][event.reviewer_code_hash] = event
    result: list[ParallelPair] = []
    for pair in pairs:
        reviews = tuple(grouped.get(pair.id, {}).values())
        if not reviews:
            result.append(pair)
            continue
        statuses = {review.final_status for review in reviews}
        if statuses == {ReviewStatus.APPROVED}:
            final_status = ReviewStatus.APPROVED
        elif statuses == {ReviewStatus.REJECTED}:
            final_status = ReviewStatus.REJECTED
        else:
            final_status = ReviewStatus.NEEDS_REVISION
        roles = {review.reviewer_role for review in reviews}
        role = (
            ReviewerRole.ADJUDICATOR
            if ReviewerRole.ADJUDICATOR in roles
            else ReviewerRole.LINGUIST
            if ReviewerRole.LINGUIST in roles
            else ReviewerRole.COMPETENT_SPEAKER
            if ReviewerRole.COMPETENT_SPEAKER in roles
            else ReviewerRole.TRANSLATOR
        )
        result.append(
            replace(
                pair,
                review_status=final_status,
                reviewer_role=role,
                review_count=len(reviews),
                quality_score=sum(review.mean_score for review in reviews) / len(reviews),
            )
        )
    return tuple(result)


class _DisjointSet:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def propose_splits(
    pairs: Sequence[ParallelPair],
    settings: TranslationCorpusSettings,
    near_duplicate_groups: Sequence[Sequence[str]] = (),
) -> SplitResult:
    """Assign reviewed pairs by documents and overlap groups, never individual rows."""

    eligible = tuple(
        pair
        for pair in pairs
        if pair.review_status is ReviewStatus.APPROVED
        and pair.quality_status is not QualityStatus.REJECTED
        and pair.license_decision is not LicenseDecision.QUARANTINED
    )
    if len(eligible) < settings.minimum_split_pairs:
        return SplitResult(
            pairs=tuple(replace(pair, split=SplitName.UNASSIGNED) for pair in eligible),
            strategy="review_only_too_small_to_freeze",
            counts={"train": 0, "validation": 0, "test": 0, "unassigned": len(eligible)},
        )
    disjoint = _DisjointSet(pair.id for pair in eligible)
    by_document: dict[str, list[str]] = defaultdict(list)
    by_content: dict[str, list[str]] = defaultdict(list)
    by_text: dict[tuple[str, str], list[str]] = defaultdict(list)
    for pair in eligible:
        by_document[pair.document_id].append(pair.id)
        by_content[pair.content_unit_sha256].append(pair.id)
        by_text[(pair.source_language, pair.source_text_normalized.casefold())].append(pair.id)
        by_text[(pair.target_language, pair.target_text_normalized.casefold())].append(pair.id)
    for groups in (by_document.values(), by_content.values(), by_text.values()):
        for group in groups:
            for pair_id in group[1:]:
                disjoint.union(group[0], pair_id)
    eligible_ids = {pair.id for pair in eligible}
    for near_group in near_duplicate_groups:
        admitted = [pair_id for pair_id in near_group if pair_id in eligible_ids]
        for pair_id in admitted[1:]:
            disjoint.union(admitted[0], pair_id)
    grouped: dict[str, list[ParallelPair]] = defaultdict(list)
    for pair in eligible:
        grouped[disjoint.find(pair.id)].append(pair)
    ratio_strategy = (
        "small_corpus_minimum_holdouts"
        if len(eligible) < settings.pilot_target_pairs
        else "ratio_80_10_10_grouped"
    )
    if len(eligible) < settings.pilot_target_pairs:
        holdout = max(5, math.floor(len(eligible) * 0.1 + 0.5))
        targets = {
            SplitName.TRAIN: len(eligible) - 2 * holdout,
            SplitName.VALIDATION: holdout,
            SplitName.TEST: holdout,
        }
    else:
        validation = math.floor(len(eligible) * settings.validation_ratio + 0.5)
        test = math.floor(len(eligible) * settings.test_ratio + 0.5)
        targets = {
            SplitName.TRAIN: len(eligible) - validation - test,
            SplitName.VALIDATION: validation,
            SplitName.TEST: test,
        }
    ordered_groups = sorted(
        grouped.values(),
        key=lambda group: hashlib.sha256(
            f"{settings.seed}:{min(pair.id for pair in group)}".encode()
        ).hexdigest(),
    )
    counts = {split: 0 for split in targets}
    assignments: dict[str, SplitName] = {}
    for pair_group in ordered_groups:
        split = max(
            targets,
            key=lambda candidate: (
                targets[candidate] - counts[candidate],
                candidate is SplitName.TRAIN,
                candidate.value,
            ),
        )
        for pair in pair_group:
            assignments[pair.id] = split
        counts[split] += len(pair_group)
    assigned = tuple(replace(pair, split=assignments[pair.id]) for pair in eligible)
    if any(counts[split] == 0 for split in targets):
        return SplitResult(
            pairs=tuple(replace(pair, split=SplitName.UNASSIGNED) for pair in eligible),
            strategy="groups_prevent_reliable_split",
            counts={"train": 0, "validation": 0, "test": 0, "unassigned": len(eligible)},
        )
    validate_split_integrity(assigned, near_duplicate_groups)
    return SplitResult(
        pairs=assigned,
        strategy=ratio_strategy,
        counts={split.value: counts[split] for split in targets},
    )


def validate_split_integrity(
    pairs: Sequence[ParallelPair],
    near_duplicate_groups: Sequence[Sequence[str]] = (),
) -> None:
    """Reject exact, source, document and near overlap across splits."""

    memberships: dict[tuple[str, str], set[SplitName]] = defaultdict(set)
    for pair in pairs:
        if pair.split is SplitName.UNASSIGNED:
            raise ConfigError("Une paire gelée ne peut pas rester sans split.")
        memberships[("document", pair.document_id)].add(pair.split)
        memberships[("content", pair.content_unit_sha256)].add(pair.split)
        memberships[
            ("source", f"{pair.source_language}:{pair.source_text_normalized.casefold()}")
        ].add(pair.split)
        memberships[
            ("target", f"{pair.target_language}:{pair.target_text_normalized.casefold()}")
        ].add(pair.split)
    if leaking := [key for key, splits in memberships.items() if len(splits) > 1]:
        raise ConfigError(f"Chevauchement inter-split détecté dans {len(leaking)} groupe(s).")
    by_id = {pair.id: pair for pair in pairs}
    for group in near_duplicate_groups:
        splits = {by_id[pair_id].split for pair_id in group if pair_id in by_id}
        if len(splits) > 1:
            raise ConfigError("Des near duplicates apparaissent dans plusieurs splits.")


def write_public_report(directory: Path, summary: Mapping[str, Any]) -> None:
    """Publish reviewed aggregates only, with no IDs, paths or sentences."""

    forbidden = {"source_text", "target_text", "reference_text", "prediction", "id"}

    def contains_forbidden_key(value: object) -> bool:
        if isinstance(value, Mapping):
            return any(
                key in forbidden or contains_forbidden_key(item)
                for key, item in value.items()
            )
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return any(contains_forbidden_key(item) for item in value)
        return False

    if contains_forbidden_key(summary):
        raise ConfigError("Le rapport public contient une clé privée interdite.")
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "corpus_summary.json"
    markdown_path = directory / "corpus_summary.md"
    payload = json.dumps(dict(summary), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if str(Path.home()) in payload:
        raise ConfigError("Un chemin personnel a été détecté dans le rapport public.")
    _atomic_text(json_path, payload)
    direction_rows = "\n".join(
        f"| {direction.upper().replace('_', ' → ')} | {count} |"
        for direction, count in sorted(summary.get("counts_by_direction", {}).items())
    )
    markdown = (
        "# Dioula parallel corpus — aggregate report\n\n"
        f"- Status: `{summary.get('status', 'AGGREGATE_ONLY')}`\n"
        f"- Pairs: {summary.get('pair_count', 0)}\n"
        f"- Exact duplicate flags: {summary.get('exact_duplicate_pairs', 0)}\n"
        f"- Near-duplicate groups: {summary.get('near_duplicate_groups', 0)}\n"
        f"- Suspected language mismatches: {summary.get('language_mismatch_suspected', 0)}\n\n"
        "| Direction | Count |\n|---|---:|\n"
        f"{direction_rows}\n\n"
        "No sentence, pair identifier, reviewer identity or private path is published.\n"
    )
    _atomic_text(markdown_path, markdown)

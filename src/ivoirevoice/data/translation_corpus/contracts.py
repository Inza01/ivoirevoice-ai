"""Strict privacy-safe contracts for Dioula parallel corpus records."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Self
from urllib.parse import urlparse

from ivoirevoice.exceptions import ConfigError

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PAIR_LANGUAGES = frozenset({"fr", "en", "dyu"})


class LanguageVariety(StrEnum):
    """Variety labels that must never be inferred from `dyu` alone."""

    IVOIRIAN_DIOULA = "ivoirian_dioula"
    BURKINA_JULA = "burkina_jula"
    UNKNOWN_MANDING = "unknown_manding"


class LicenseDecision(StrEnum):
    """Admission decision independent from the raw license label."""

    COMMERCIAL_SAFE = "commercial_safe"
    NONCOMMERCIAL_ONLY = "noncommercial_only"
    QUARANTINED = "quarantined"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    NEEDS_REVISION = "needs_revision"
    REJECTED = "rejected"


class QualityStatus(StrEnum):
    ACCEPTED = "accepted"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"


class SplitName(StrEnum):
    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class LanguageVerification(StrEnum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    SUSPECTED_MISMATCH = "suspected_mismatch"


class ReviewerRole(StrEnum):
    NONE = "none"
    COMPETENT_SPEAKER = "competent_speaker"
    LINGUIST = "linguist"
    TRANSLATOR = "translator"
    ADJUDICATOR = "adjudicator"


def _required_string(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Le champ canonique '{field}' doit être une chaîne non vide.")
    return value.strip()


def _enum_value(enum_type: type[StrEnum], value: Any, field: str) -> Any:
    if not isinstance(value, str):
        raise ConfigError(f"Le champ canonique '{field}' doit être une chaîne.")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ConfigError(f"Valeur non admise pour '{field}' : {value}") from exc


def _https_url(value: str, field: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ConfigError(f"Le champ '{field}' doit être une URL HTTPS traçable.")
    return value


def compute_pair_sha256(
    source_language: str,
    target_language: str,
    source_text_normalized: str,
    target_text_normalized: str,
) -> str:
    """Hash direction and normalized text without exposing either sentence."""

    payload = "\x1f".join(
        (
            source_language,
            target_language,
            source_text_normalized,
            target_text_normalized,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_content_unit_sha256(source_text: str, target_text: str) -> str:
    """Group reversed directions of the same content in one split."""

    return hashlib.sha256("\x1f".join(sorted((source_text, target_text))).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ParallelPair:
    """Canonical private parallel-pair representation."""

    id: str
    source_language: str
    target_language: str
    source_text_raw: str
    target_text_raw: str
    source_text_normalized: str
    target_text_normalized: str
    source_dataset: str
    source_license: str
    source_url: str
    provenance_id: str
    country: str
    variety: LanguageVariety
    source_label: str
    validated_label: str
    domain: str
    document_id: str
    license_decision: LicenseDecision
    language_verification: LanguageVerification = LanguageVerification.UNVERIFIED
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewer_role: ReviewerRole = ReviewerRole.NONE
    review_count: int = 0
    quality_score: float | None = None
    quality_status: QualityStatus = QualityStatus.REVIEW_REQUIRED
    quality_flags: tuple[str, ...] = ()
    split: SplitName = SplitName.UNASSIGNED
    sha256: str = ""

    def __post_init__(self) -> None:
        if self.source_language not in PAIR_LANGUAGES or self.target_language not in PAIR_LANGUAGES:
            raise ConfigError("Les langues canoniques admises sont fr, en et dyu.")
        if self.source_language == self.target_language or "dyu" not in {
            self.source_language,
            self.target_language,
        }:
            raise ConfigError("Une paire doit relier directement dyu à fr ou en.")
        if not self.id.strip() or not self.document_id.strip() or not self.provenance_id.strip():
            raise ConfigError("id, document_id et provenance_id sont obligatoires.")
        if not self.source_text_raw.strip() or not self.target_text_raw.strip():
            raise ConfigError("Les textes bruts source et cible ne peuvent pas être vides.")
        if not self.source_text_normalized or not self.target_text_normalized:
            raise ConfigError("Les textes normalisés source et cible ne peuvent pas être vides.")
        _https_url(self.source_url, "source_url")
        if self.review_count < 0:
            raise ConfigError("review_count ne peut pas être négatif.")
        if self.quality_score is not None and not 1 <= self.quality_score <= 5:
            raise ConfigError("quality_score doit être compris entre 1 et 5.")
        if self.review_status is ReviewStatus.APPROVED and (
            self.review_count < 1 or self.reviewer_role is ReviewerRole.NONE
        ):
            raise ConfigError("Une paire approved exige au moins une revue et un rôle compétent.")
        expected_hash = compute_pair_sha256(
            self.source_language,
            self.target_language,
            self.source_text_normalized,
            self.target_text_normalized,
        )
        if self.sha256 and self.sha256 != expected_hash:
            raise ConfigError("Le SHA-256 canonique de la paire ne correspond pas au contenu.")
        if self.sha256 and not SHA256_PATTERN.fullmatch(self.sha256):
            raise ConfigError("Le champ sha256 doit contenir 64 caractères hexadécimaux.")

    @property
    def content_unit_sha256(self) -> str:
        return compute_content_unit_sha256(
            self.source_text_normalized,
            self.target_text_normalized,
        )

    def with_computed_hash(self) -> Self:
        return replace(
            self,
            sha256=compute_pair_sha256(
                self.source_language,
                self.target_language,
                self.source_text_normalized,
                self.target_text_normalized,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["quality_flags"] = list(self.quality_flags)
        return value

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Self:
        expected = {field.name for field in cls.__dataclass_fields__.values()}
        unknown = set(raw) - expected
        missing = expected - set(raw)
        if unknown or missing:
            raise ConfigError(
                f"Schéma de paire invalide; champs absents={sorted(missing)}, "
                f"inconnus={sorted(unknown)}."
            )
        flags = raw["quality_flags"]
        if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
            raise ConfigError("quality_flags doit être une liste de chaînes.")
        score = raw["quality_score"]
        if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool)):
            raise ConfigError("quality_score doit être numérique ou nul.")
        review_count = raw["review_count"]
        if not isinstance(review_count, int) or isinstance(review_count, bool):
            raise ConfigError("review_count doit être un entier.")
        return cls(
            id=_required_string(raw, "id"),
            source_language=_required_string(raw, "source_language"),
            target_language=_required_string(raw, "target_language"),
            source_text_raw=_required_string(raw, "source_text_raw"),
            target_text_raw=_required_string(raw, "target_text_raw"),
            source_text_normalized=_required_string(raw, "source_text_normalized"),
            target_text_normalized=_required_string(raw, "target_text_normalized"),
            source_dataset=_required_string(raw, "source_dataset"),
            source_license=_required_string(raw, "source_license"),
            source_url=_https_url(_required_string(raw, "source_url"), "source_url"),
            provenance_id=_required_string(raw, "provenance_id"),
            country=_required_string(raw, "country"),
            variety=_enum_value(LanguageVariety, raw["variety"], "variety"),
            source_label=_required_string(raw, "source_label"),
            validated_label=_required_string(raw, "validated_label"),
            domain=_required_string(raw, "domain"),
            document_id=_required_string(raw, "document_id"),
            license_decision=_enum_value(
                LicenseDecision, raw["license_decision"], "license_decision"
            ),
            language_verification=_enum_value(
                LanguageVerification,
                raw["language_verification"],
                "language_verification",
            ),
            review_status=_enum_value(ReviewStatus, raw["review_status"], "review_status"),
            reviewer_role=_enum_value(ReviewerRole, raw["reviewer_role"], "reviewer_role"),
            review_count=review_count,
            quality_score=float(score) if score is not None else None,
            quality_status=_enum_value(
                QualityStatus, raw["quality_status"], "quality_status"
            ),
            quality_flags=tuple(flags),
            split=_enum_value(SplitName, raw["split"], "split"),
            sha256=str(raw["sha256"]),
        )


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Dataset-level provenance without reviewer identity or sentence text."""

    id: str
    dataset: str
    license: str
    source_url: str
    retrieval_date: str
    original_language_labels: tuple[str, ...]
    normalization_applied: tuple[str, ...]
    filtering_applied: tuple[str, ...]
    license_decision: LicenseDecision
    content_sha256: str

    def __post_init__(self) -> None:
        _https_url(self.source_url, "source_url")
        try:
            date.fromisoformat(self.retrieval_date)
        except ValueError as exc:
            raise ConfigError("retrieval_date doit respecter YYYY-MM-DD.") from exc
        if not SHA256_PATTERN.fullmatch(self.content_sha256):
            raise ConfigError("content_sha256 doit être un SHA-256 hexadécimal.")
        if not self.original_language_labels:
            raise ConfigError("original_language_labels ne peut pas être vide.")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for field in (
            "original_language_labels",
            "normalization_applied",
            "filtering_applied",
        ):
            value[field] = list(value[field])
        return value

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Self:
        expected = {field.name for field in cls.__dataclass_fields__.values()}
        if set(raw) != expected:
            raise ConfigError("Schéma de provenance incomplet ou contenant des champs inconnus.")
        sequence_fields: dict[str, tuple[str, ...]] = {}
        for field in (
            "original_language_labels",
            "normalization_applied",
            "filtering_applied",
        ):
            value = raw[field]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ConfigError(f"{field} doit être une liste de chaînes.")
            sequence_fields[field] = tuple(value)
        return cls(
            id=_required_string(raw, "id"),
            dataset=_required_string(raw, "dataset"),
            license=_required_string(raw, "license"),
            source_url=_https_url(_required_string(raw, "source_url"), "source_url"),
            retrieval_date=_required_string(raw, "retrieval_date"),
            original_language_labels=sequence_fields["original_language_labels"],
            normalization_applied=sequence_fields["normalization_applied"],
            filtering_applied=sequence_fields["filtering_applied"],
            license_decision=_enum_value(
                LicenseDecision, raw["license_decision"], "license_decision"
            ),
            content_sha256=_required_string(raw, "content_sha256"),
        )


@dataclass(frozen=True, slots=True)
class ReviewEvent:
    """Private pseudonymous human-review event using anchored 1–5 scores."""

    pair_id: str
    reviewer_code_hash: str
    reviewer_role: ReviewerRole
    reviewed_at_utc: str
    fidelity: int
    fluency: int
    grammar: int
    naturalness: int
    terminology: int
    completeness: int
    cultural_appropriateness: int
    final_status: ReviewStatus
    comment: str = ""

    def __post_init__(self) -> None:
        if self.reviewer_role is ReviewerRole.NONE:
            raise ConfigError("Une revue doit indiquer un rôle compétent.")
        for field in (
            "fidelity",
            "fluency",
            "grammar",
            "naturalness",
            "terminology",
            "completeness",
            "cultural_appropriateness",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not 1 <= value <= 5:
                raise ConfigError(f"Le score '{field}' doit être compris entre 1 et 5.")
        if self.final_status not in {
            ReviewStatus.APPROVED,
            ReviewStatus.NEEDS_REVISION,
            ReviewStatus.REJECTED,
        }:
            raise ConfigError(
                "Le statut final de revue doit être approved, needs_revision ou rejected."
            )
        if not SHA256_PATTERN.fullmatch(self.reviewer_code_hash):
            raise ConfigError("reviewer_code_hash doit être un SHA-256.")
        try:
            reviewed_at = datetime.fromisoformat(self.reviewed_at_utc)
        except ValueError as exc:
            raise ConfigError("reviewed_at_utc doit être un timestamp ISO-8601.") from exc
        if reviewed_at.tzinfo is None:
            raise ConfigError("reviewed_at_utc doit contenir un fuseau horaire.")

    @property
    def mean_score(self) -> float:
        return sum(
            (
                self.fidelity,
                self.fluency,
                self.grammar,
                self.naturalness,
                self.terminology,
                self.completeness,
                self.cultural_appropriateness,
            )
        ) / 7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def create(
        cls,
        *,
        pair_id: str,
        reviewer_code: str,
        reviewer_role: ReviewerRole,
        fidelity: int,
        fluency: int,
        grammar: int,
        naturalness: int,
        terminology: int,
        completeness: int,
        cultural_appropriateness: int,
        final_status: ReviewStatus,
        comment: str = "",
    ) -> Self:
        """Create an event without ever persisting the raw reviewer code."""

        if len(reviewer_code.strip()) < 6:
            raise ConfigError("Le code pseudonyme du reviewer doit contenir au moins 6 caractères.")
        return cls(
            pair_id=pair_id,
            reviewer_code_hash=hashlib.sha256(reviewer_code.strip().encode()).hexdigest(),
            reviewer_role=reviewer_role,
            reviewed_at_utc=datetime.now(UTC).isoformat(),
            fidelity=fidelity,
            fluency=fluency,
            grammar=grammar,
            naturalness=naturalness,
            terminology=terminology,
            completeness=completeness,
            cultural_appropriateness=cultural_appropriateness,
            final_status=final_status,
            comment=comment.strip(),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Self:
        expected = {field.name for field in cls.__dataclass_fields__.values()}
        if set(raw) != expected:
            raise ConfigError("Schéma de revue incomplet ou contenant des champs inconnus.")
        scores: dict[str, int] = {}
        for field in (
            "fidelity",
            "fluency",
            "grammar",
            "naturalness",
            "terminology",
            "completeness",
            "cultural_appropriateness",
        ):
            value = raw[field]
            if not isinstance(value, int) or isinstance(value, bool):
                raise ConfigError(f"Le score '{field}' doit être un entier.")
            scores[field] = value
        return cls(
            pair_id=_required_string(raw, "pair_id"),
            reviewer_code_hash=_required_string(raw, "reviewer_code_hash"),
            reviewer_role=_enum_value(
                ReviewerRole,
                raw["reviewer_role"],
                "reviewer_role",
            ),
            reviewed_at_utc=_required_string(raw, "reviewed_at_utc"),
            fidelity=scores["fidelity"],
            fluency=scores["fluency"],
            grammar=scores["grammar"],
            naturalness=scores["naturalness"],
            terminology=scores["terminology"],
            completeness=scores["completeness"],
            cultural_appropriateness=scores["cultural_appropriateness"],
            final_status=_enum_value(
                ReviewStatus,
                raw["final_status"],
                "final_status",
            ),
            comment=str(raw["comment"]),
        )

"""Reproducible, aggregate-only translation baseline evaluation service."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import yaml

from ivoirevoice.exceptions import ConfigError, TranslationFailedError
from ivoirevoice.translation.base import TranslationDirection, TranslationProvider
from ivoirevoice.translation.evaluation import (
    DIRECTION_IDS,
    EvaluationItem,
    MetricResult,
    compute_translation_metrics,
    load_evaluation_items,
    sha256_file,
)

PUBLIC_MODEL_ID = "facebook/nllb-200-distilled-600M"
PUBLIC_MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
PUBLIC_MODEL_LICENSE = "CC-BY-NC-4.0"
FLORES_LICENSE = "CC-BY-SA-4.0"
FLORES_ARCHIVE_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
EXPECTED_CONFIRMATION = "EVALUATE_PINNED_NLLB_ON_LICENSED_FLORES_DEV"
FORBIDDEN_PRIVATE_KEYS = {
    "source_text",
    "reference_text",
    "prediction",
    "reviewer",
    "reviewer_code",
    "comment",
    "private_path",
}
FORBIDDEN_DATA_PARTS = {
    "artifacts",
    "checkpoints",
    "final_holdout",
    "final-holdout",
    "voices_data",
    "voices-data",
}


@dataclass(frozen=True, slots=True)
class DatasetSettings:
    """Licensed local dataset selection settings."""

    name: str
    split: str
    license: str
    source_url: str
    archive_sha256: str
    root: Path
    sample_count_per_direction: int
    selection_seed: int
    file_name: str


@dataclass(frozen=True, slots=True)
class MetricSettings:
    """Pinned SacreBLEU configuration."""

    bleu_tokenizer: str
    chrf_character_order: int
    chrf_word_order: int
    chrf_beta: int


@dataclass(frozen=True, slots=True)
class OutputSettings:
    """Separated public aggregate and private sample destinations."""

    public_directory: Path
    private_directory: Path
    summary_json: str
    summary_markdown: str


@dataclass(frozen=True, slots=True)
class TranslationEvaluationSettings:
    """Fully validated settings for one pinned baseline run."""

    provider_id: str
    model_id: str
    model_revision: str
    model_license: str
    device: str
    confirmation: str
    dataset: DatasetSettings
    directions: tuple[TranslationDirection, ...]
    metrics: MetricSettings
    output: OutputSettings


@dataclass(frozen=True, slots=True)
class LoadedDirection:
    """A validated direction and its content hash."""

    direction: TranslationDirection
    items: tuple[EvaluationItem, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class DirectionSummary:
    """Public aggregate for one exact direction."""

    source_language: str
    target_language: str
    count: int
    dataset_sha256: str
    bleu: float
    chrf: float
    bleu_signature: str
    chrf_signature: str
    average_source_characters: float
    average_reference_characters: float
    average_prediction_characters: float
    average_latency_seconds: float
    median_latency_seconds: float
    p95_latency_seconds: float
    throughput_items_per_second: float
    failure_count: int
    human_evaluation: str
    quality_decision: str
    status: str


@dataclass(frozen=True, slots=True)
class BaselineSummary:
    """Public aggregate result with no sentence or private filesystem metadata."""

    schema_version: int
    run_id: str
    status: str
    provider_id: str
    model_id: str
    model_revision: str
    model_license: str
    source_commit: str
    dataset_name: str
    dataset_split: str
    dataset_license: str
    dataset_source_url: str
    dataset_archive_sha256: str
    sample_selection: str
    device: str
    gpu_name: str | None
    torch_version: str
    transformers_version: str
    sacrebleu_version: str
    model_load_seconds: float
    total_translation_seconds: float
    peak_gpu_memory_mib: float
    directions: dict[str, DirectionSummary]
    limitations: tuple[str, ...]


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"La section {label} doit être un objet YAML.")
    return cast(dict[str, Any], dict(value))


def _string(data: Mapping[str, Any], field: str, label: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label}.{field} doit être une chaîne non vide.")
    return value.strip()


def _integer(data: Mapping[str, Any], field: str, label: str, *, minimum: int = 0) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigError(f"{label}.{field} doit être un entier supérieur ou égal à {minimum}.")
    return value


def _safe_private_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    parts = {part.lower() for part in resolved.parts}
    if parts.intersection(FORBIDDEN_DATA_PARTS):
        raise ConfigError("Le répertoire d'évaluation ne peut pas viser un espace ASR privé.")
    repository = _repository_root()
    if resolved.is_relative_to(repository):
        allowed = repository / "translation_data" / "evaluation"
        if not resolved.is_relative_to(allowed):
            raise ConfigError(
                "Les sorties privées dans le dépôt doivent rester sous translation_data."
            )
    return resolved


def _direction(value: object, label: str) -> TranslationDirection:
    if not isinstance(value, str) or value.count("->") != 1:
        raise ConfigError(f"{label} doit utiliser la forme source->cible.")
    source, target = (part.strip() for part in value.split("->"))
    direction = cast(TranslationDirection, (source, target))
    if direction not in DIRECTION_IDS:
        raise ConfigError(f"{label} n'est pas une direction IvoireVoice prise en charge.")
    return direction


def load_translation_evaluation_settings(
    path: str | Path | None = None,
) -> TranslationEvaluationSettings:
    """Load strict evaluation settings without reading datasets or model weights."""

    source = (
        Path(path)
        if path is not None
        else _repository_root() / "configs" / "translation" / "baseline_evaluation.yaml"
    )
    try:
        raw: object = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError("Impossible de lire la configuration d'évaluation traduction.") from exc
    evaluation = _mapping(_mapping(raw, "racine").get("evaluation"), "evaluation")
    provider_id = _string(evaluation, "provider_id", "evaluation")
    model_id = _string(evaluation, "model_id", "evaluation")
    revision = _string(evaluation, "model_revision", "evaluation")
    model_license = _string(evaluation, "model_license", "evaluation")
    confirmation = _string(evaluation, "confirmation", "evaluation")
    if (
        provider_id != "nllb_200_distilled_600m"
        or model_id != PUBLIC_MODEL_ID
        or revision != PUBLIC_MODEL_REVISION
        or model_license != PUBLIC_MODEL_LICENSE
        or confirmation != EXPECTED_CONFIRMATION
    ):
        raise ConfigError("Le modèle ou la confirmation du baseline a dérivé.")
    device = _string(evaluation, "device", "evaluation")
    if device != "cuda":
        raise ConfigError("Le baseline officiel doit utiliser CUDA sans fallback CPU.")

    dataset_raw = _mapping(evaluation.get("dataset"), "evaluation.dataset")
    dataset_root_variable = _string(
        dataset_raw, "root_environment_variable", "evaluation.dataset"
    )
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{2,127}", dataset_root_variable):
        raise ConfigError("La variable de racine dataset est invalide.")
    configured_dataset_root = os.getenv(dataset_root_variable)
    if not configured_dataset_root:
        raise ConfigError(f"La variable obligatoire '{dataset_root_variable}' n'est pas définie.")
    dataset = DatasetSettings(
        name=_string(dataset_raw, "name", "evaluation.dataset"),
        split=_string(dataset_raw, "split", "evaluation.dataset"),
        license=_string(dataset_raw, "license", "evaluation.dataset"),
        source_url=_string(dataset_raw, "source_url", "evaluation.dataset"),
        archive_sha256=_string(dataset_raw, "archive_sha256", "evaluation.dataset"),
        root=_safe_private_root(Path(configured_dataset_root)),
        sample_count_per_direction=_integer(
            dataset_raw, "sample_count_per_direction", "evaluation.dataset", minimum=1
        ),
        selection_seed=_integer(dataset_raw, "selection_seed", "evaluation.dataset"),
        file_name=_string(dataset_raw, "file_name", "evaluation.dataset"),
    )
    if (
        dataset.name != "FLORES-200"
        or dataset.split != "dev"
        or dataset.license != FLORES_LICENSE
        or dataset.archive_sha256 != FLORES_ARCHIVE_SHA256
        or dataset.sample_count_per_direction > 500
        or not dataset.source_url.startswith("https://dl.fbaipublicfiles.com/nllb/")
        or not re.fullmatch(r"[a-z0-9_.-]{1,64}\.jsonl", dataset.file_name)
    ):
        raise ConfigError("La sélection FLORES-200 approuvée a dérivé.")

    raw_directions = evaluation.get("directions")
    if not isinstance(raw_directions, list):
        raise ConfigError("evaluation.directions doit être une liste.")
    directions = tuple(
        _direction(value, f"evaluation.directions[{index}]")
        for index, value in enumerate(raw_directions)
    )
    if len(directions) != len(DIRECTION_IDS) or set(directions) != set(DIRECTION_IDS):
        raise ConfigError("Les six directions doivent être évaluées exactement une fois.")

    metrics_raw = _mapping(evaluation.get("metrics"), "evaluation.metrics")
    metrics = MetricSettings(
        bleu_tokenizer=_string(metrics_raw, "bleu_tokenizer", "evaluation.metrics"),
        chrf_character_order=_integer(
            metrics_raw, "chrf_character_order", "evaluation.metrics", minimum=1
        ),
        chrf_word_order=_integer(metrics_raw, "chrf_word_order", "evaluation.metrics"),
        chrf_beta=_integer(metrics_raw, "chrf_beta", "evaluation.metrics", minimum=1),
    )
    if metrics != MetricSettings("13a", 6, 0, 2):
        raise ConfigError("La configuration SacreBLEU approuvée a dérivé.")

    output_raw = _mapping(evaluation.get("output"), "evaluation.output")
    private_variable = _string(
        output_raw, "private_directory_environment_variable", "evaluation.output"
    )
    configured_private = os.getenv(private_variable)
    private_directory = _safe_private_root(
        Path(configured_private) if configured_private else dataset.root / "_private"
    )
    public_directory = (_repository_root() / _string(
        output_raw, "public_directory", "evaluation.output"
    )).resolve()
    expected_public = (_repository_root() / "reports" / "translation").resolve()
    if public_directory != expected_public:
        raise ConfigError("Les rapports publics doivent rester sous reports/translation.")
    summary_json = _string(output_raw, "summary_json", "evaluation.output")
    summary_markdown = _string(output_raw, "summary_markdown", "evaluation.output")
    if summary_json != "baseline_summary.json" or summary_markdown != "baseline_summary.md":
        raise ConfigError("Les noms des rapports publics ont dérivé.")
    return TranslationEvaluationSettings(
        provider_id=provider_id,
        model_id=model_id,
        model_revision=revision,
        model_license=model_license,
        device=device,
        confirmation=confirmation,
        dataset=dataset,
        directions=directions,
        metrics=metrics,
        output=OutputSettings(
            public_directory=public_directory,
            private_directory=private_directory,
            summary_json=summary_json,
            summary_markdown=summary_markdown,
        ),
    )


def load_evaluation_suite(
    settings: TranslationEvaluationSettings,
) -> tuple[LoadedDirection, ...]:
    """Validate every required file before a provider can be loaded."""

    loaded: list[LoadedDirection] = []
    for direction in settings.directions:
        direction_id = DIRECTION_IDS[direction]
        path = settings.dataset.root / direction_id / settings.dataset.file_name
        items = load_evaluation_items(
            path,
            expected_direction=direction,
            expected_license=settings.dataset.license,
        )
        if len(items) != settings.dataset.sample_count_per_direction:
            raise ConfigError("Le nombre d'éléments ne correspond pas à la sélection gelée.")
        loaded.append(LoadedDirection(direction, items, sha256_file(path)))
    return tuple(loaded)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ConfigError("Une distribution de latence est vide.")
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _private_prediction_line(
    item: EvaluationItem,
    prediction: str,
    latency_seconds: float,
) -> str:
    return json.dumps(
        {
            "id": item.item_id,
            "source_language": item.source_language,
            "target_language": item.target_language,
            "source_text": item.source_text,
            "reference_text": item.reference_text,
            "prediction": prediction,
            "license": item.license,
            "source": item.source,
            "latency_seconds": latency_seconds,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def evaluate_translation_baseline(
    *,
    settings: TranslationEvaluationSettings,
    provider: TranslationProvider,
    suite: Sequence[LoadedDirection],
    source_commit: str,
) -> BaselineSummary:
    """Run a model once and emit only aggregate values in the returned summary."""

    if (
        provider.provider_id != settings.provider_id
        or provider.public_model_name != settings.model_id
    ):
        raise ConfigError("Le fournisseur injecté ne correspond pas au modèle gelé.")
    if tuple(item.direction for item in suite) != settings.directions:
        raise ConfigError("La suite d'évaluation ne correspond pas aux directions gelées.")

    import sacrebleu
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise ConfigError("CUDA est obligatoire pour le baseline officiel.")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_started = perf_counter()
    summaries: dict[str, DirectionSummary] = {}
    private_lines: list[str] = []
    try:
        provider.load()
        torch.cuda.synchronize()
        model_load_seconds = perf_counter() - load_started
        translation_started = perf_counter()
        for loaded in suite:
            predictions: list[str] = []
            references: list[str] = []
            latencies: list[float] = []
            for item in loaded.items:
                result = provider.translate(
                    item.source_text,
                    item.source_language,
                    item.target_language,
                )
                latency_seconds = result.latency_ms / 1_000
                if (
                    result.source_language != item.source_language
                    or result.target_language != item.target_language
                    or not result.text.strip()
                    or not math.isfinite(latency_seconds)
                    or latency_seconds <= 0
                ):
                    raise TranslationFailedError("Une prédiction du baseline est invalide.")
                predictions.append(result.text)
                references.append(item.reference_text)
                latencies.append(latency_seconds)
                private_lines.append(_private_prediction_line(item, result.text, latency_seconds))
            metric_settings = settings.metrics
            metrics: MetricResult = compute_translation_metrics(
                predictions,
                references,
                bleu_tokenizer=metric_settings.bleu_tokenizer,
                chrf_character_order=metric_settings.chrf_character_order,
                chrf_word_order=metric_settings.chrf_word_order,
                chrf_beta=metric_settings.chrf_beta,
            )
            latency_total = sum(latencies)
            direction_id = DIRECTION_IDS[loaded.direction]
            summaries[direction_id] = DirectionSummary(
                source_language=loaded.direction[0],
                target_language=loaded.direction[1],
                count=len(loaded.items),
                dataset_sha256=loaded.sha256,
                bleu=metrics.bleu,
                chrf=metrics.chrf,
                bleu_signature=metrics.bleu_signature,
                chrf_signature=metrics.chrf_signature,
                average_source_characters=statistics.fmean(
                    len(item.source_text) for item in loaded.items
                ),
                average_reference_characters=statistics.fmean(
                    len(item.reference_text) for item in loaded.items
                ),
                average_prediction_characters=statistics.fmean(map(len, predictions)),
                average_latency_seconds=statistics.fmean(latencies),
                median_latency_seconds=statistics.median(latencies),
                p95_latency_seconds=_percentile(latencies, 0.95),
                throughput_items_per_second=len(loaded.items) / latency_total,
                failure_count=0,
                human_evaluation="NOT_CONDUCTED",
                quality_decision="NOT_EVALUATED",
                status="EXPERIMENTAL",
            )
        torch.cuda.synchronize()
        total_translation_seconds = perf_counter() - translation_started
        peak_gpu_memory_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    finally:
        provider.unload()

    private_name = f"predictions_{source_commit[:12]}_private.jsonl"
    _atomic_write(settings.output.private_directory / private_name, "\n".join(private_lines) + "\n")
    run_payload = {
        "model_revision": settings.model_revision,
        "source_commit": source_commit,
        "dataset_hashes": {key: value.dataset_sha256 for key, value in summaries.items()},
        "directions": list(summaries),
    }
    import hashlib

    run_id = hashlib.sha256(
        json.dumps(run_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return BaselineSummary(
        schema_version=1,
        run_id=run_id,
        status="AUTOMATED_BASELINE_COMPLETE_HUMAN_REVIEW_REQUIRED",
        provider_id=settings.provider_id,
        model_id=settings.model_id,
        model_revision=settings.model_revision,
        model_license=settings.model_license,
        source_commit=source_commit,
        dataset_name=settings.dataset.name,
        dataset_split=settings.dataset.split,
        dataset_license=settings.dataset.license,
        dataset_source_url=settings.dataset.source_url,
        dataset_archive_sha256=settings.dataset.archive_sha256,
        sample_selection=(
            f"sha256-ranked-{settings.dataset.sample_count_per_direction}-per-direction-"
            f"seed-{settings.dataset.selection_seed}"
        ),
        device=settings.device,
        gpu_name=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        sacrebleu_version=sacrebleu.__version__,
        model_load_seconds=model_load_seconds,
        total_translation_seconds=total_translation_seconds,
        peak_gpu_memory_mib=peak_gpu_memory_mib,
        directions=summaries,
        limitations=(
            "FLORES-200 was used in the original NLLB evaluation and is not independent evidence.",
            "The development subset is small and automatic scores have no frozen quality "
            "threshold.",
            "No qualified human review has been completed for any direction.",
            "All public capabilities remain experimental.",
            "The model license is non-commercial and the model card excludes production use.",
        ),
    )


def _public_payload(summary: BaselineSummary) -> dict[str, Any]:
    payload = asdict(summary)
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if str(Path.home().resolve()) in serialized:
        raise ConfigError("Le rapport public contient un chemin personnel.")
    if FORBIDDEN_PRIVATE_KEYS.intersection(_all_keys(payload)):
        raise ConfigError("Le rapport public contient une clé privée.")
    return payload


def _all_keys(value: object) -> set[str]:
    if isinstance(value, Mapping):
        keys = {str(key) for key in value}
        for nested in value.values():
            keys.update(_all_keys(nested))
        return keys
    if isinstance(value, (list, tuple)):
        nested_keys: set[str] = set()
        for nested in value:
            nested_keys.update(_all_keys(nested))
        return nested_keys
    return set()


def write_public_reports(
    settings: TranslationEvaluationSettings,
    summary: BaselineSummary,
) -> tuple[Path, Path]:
    """Atomically publish only reviewed aggregate JSON and Markdown."""

    payload = _public_payload(summary)
    json_content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    rows = []
    for direction_id, direction in summary.directions.items():
        rows.append(
            f"| {direction_id.replace('_', ' → ').upper()} | {direction.count} | "
            f"{direction.bleu:.4f} | {direction.chrf:.4f} | "
            f"{direction.average_latency_seconds:.4f} | {direction.human_evaluation} |"
        )
    markdown = "\n".join(
        (
            "# NLLB translation baseline — aggregate results",
            "",
            f"- Status: `{summary.status}`",
            f"- Model: `{summary.model_id}`",
            f"- Revision: `{summary.model_revision}`",
            f"- Model license: `{summary.model_license}`",
            f"- Dataset: {summary.dataset_name} `{summary.dataset_split}`",
            f"- Dataset license: `{summary.dataset_license}`",
            f"- Dataset archive SHA-256: `{summary.dataset_archive_sha256}`",
            f"- Run ID: `{summary.run_id}`",
            "",
            "| Direction | Count | BLEU | chrF | Mean latency (s) | Human review |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "## Performance",
            "",
            f"- Model load: {summary.model_load_seconds:.4f} seconds",
            f"- Total translation: {summary.total_translation_seconds:.4f} seconds",
            f"- Peak allocated GPU memory: {summary.peak_gpu_memory_mib:.2f} MiB",
            "",
            "## Decision",
            "",
            "Automatic metrics are measured, but every direction remains `EXPERIMENTAL` and",
            "`NOT_EVALUATED` for quality until thresholds and qualified human review are frozen.",
            "",
            "## Limitations",
            "",
            *(f"- {limitation}" for limitation in summary.limitations),
            "",
        )
    )
    json_path = settings.output.public_directory / settings.output.summary_json
    markdown_path = settings.output.public_directory / settings.output.summary_markdown
    _atomic_write(json_path, json_content)
    _atomic_write(markdown_path, markdown)
    return json_path, markdown_path

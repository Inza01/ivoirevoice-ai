"""CLI for the guarded, pinned NLLB translation baseline evaluation."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from ivoirevoice.exceptions import ConfigError
from ivoirevoice.services.translation_evaluation_service import (
    EXPECTED_CONFIRMATION,
    evaluate_translation_baseline,
    load_evaluation_suite,
    load_translation_evaluation_settings,
    write_public_reports,
)
from ivoirevoice.services.translation_service import load_translation_catalog
from ivoirevoice.translation.nllb import NLLBSettings, NLLBTranslationProvider


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_value(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=_repository_root(),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _require_clean_feature_branch() -> str:
    branch = _git_value("branch", "--show-current")
    if branch != "feat/translation-baseline-evaluation":
        raise ConfigError("Le baseline doit être exécuté depuis la branche Phase 2C.")
    if _git_value("status", "--porcelain"):
        raise ConfigError("Le baseline réel exige un worktree propre et un code commité.")
    return _git_value("rev-parse", "HEAD")


def _provider(config_path: str | Path | None) -> NLLBTranslationProvider:
    evaluation = load_translation_evaluation_settings(config_path)
    catalog = load_translation_catalog()
    matching = [item for item in catalog.providers if item.provider_id == evaluation.provider_id]
    if len(matching) != 1:
        raise ConfigError("Le fournisseur NLLB gelé n'est pas configuré exactement une fois.")
    definition = matching[0]
    if (
        definition.public_model_id != evaluation.model_id
        or definition.revision != evaluation.model_revision
        or not definition.local_files_only
        or set(definition.directions) != set(evaluation.directions)
    ):
        raise ConfigError("Le catalogue fournisseur ne correspond pas au baseline gelé.")
    return NLLBTranslationProvider(
        NLLBSettings(
            provider_id=definition.provider_id,
            public_model_id=definition.public_model_id,
            revision=definition.revision,
            model_reference=definition.model_reference,
            cache_dir=definition.cache_dir,
            device=evaluation.device,
            local_files_only=True,
        ),
        frozenset(definition.directions),
    )
def run(config_path: str | Path | None = None) -> int:
    """Execute the frozen real-model evaluation after every safe preflight."""

    settings = load_translation_evaluation_settings(config_path)
    if os.getenv("IVOIREVOICE_CONFIRM_TRANSLATION_EVAL") != EXPECTED_CONFIRMATION:
        raise ConfigError("La confirmation exacte du baseline traduction est obligatoire.")
    source_commit = _require_clean_feature_branch()
    suite = load_evaluation_suite(settings)
    provider = _provider(config_path)
    summary = evaluate_translation_baseline(
        settings=settings,
        provider=provider,
        suite=suite,
        source_commit=source_commit,
    )
    write_public_reports(settings, summary)
    print(f"Translation baseline status: {summary.status}")
    print(f"Run ID: {summary.run_id}")
    print(f"Directions: {len(summary.directions)}")
    print(f"Samples: {sum(item.count for item in summary.directions.values())}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/translation/baseline_evaluation.yaml",
        help="Configuration YAML publique de l'évaluation.",
    )
    arguments = parser.parse_args()
    try:
        return run(arguments.config)
    except (ConfigError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERREUR: {exc}")
        return 1
    except Exception as exc:  # pragma: no cover - outer privacy boundary
        print(f"ERREUR: échec contrôlé du baseline ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

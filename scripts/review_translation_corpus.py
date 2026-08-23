"""Launch a loopback-only human-review interface for private parallel text."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import gradio as gr

from ivoirevoice.data.translation_corpus.contracts import (
    ParallelPair,
    ReviewerRole,
    ReviewEvent,
    ReviewStatus,
)
from ivoirevoice.data.translation_corpus.pipeline import read_canonical_pairs
from ivoirevoice.data.translation_corpus.review import save_review_event
from ivoirevoice.data.translation_corpus.settings import (
    TranslationCorpusSettings,
    load_translation_corpus_settings,
)
from ivoirevoice.exceptions import ConfigError

DEFAULT_CONFIG = Path("configs/translation_data/corpus.yaml")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True, slots=True)
class ReviewView:
    """One private pair rendered for the local operator."""

    position: int
    total: int
    source_text: str
    target_text: str
    direction: str
    variety: str
    dataset: str
    license: str
    existing_status: str

    def outputs(self) -> tuple[object, ...]:
        return (
            self.position,
            f"Paire {self.position + 1} / {self.total}",
            self.source_text,
            self.target_text,
            self.direction,
            self.variety,
            self.dataset,
            self.license,
            self.existing_status,
        )


class ReviewWorkspace:
    """Keep private records in memory and persist pseudonymous review events."""

    def __init__(self, settings: TranslationCorpusSettings) -> None:
        self.settings = settings
        self.pairs = read_canonical_pairs(settings.audited_pairs_path)

    def view(self, position: int) -> ReviewView:
        safe_position = min(max(int(position), 0), len(self.pairs) - 1)
        pair = self.pairs[safe_position]
        return ReviewView(
            position=safe_position,
            total=len(self.pairs),
            source_text=pair.source_text_raw,
            target_text=pair.target_text_raw,
            direction=f"{pair.source_language.upper()} → {pair.target_language.upper()}",
            variety=pair.variety.value,
            dataset=pair.source_dataset,
            license=pair.source_license,
            existing_status=pair.review_status.value,
        )

    def move(self, position: int, delta: int) -> tuple[object, ...]:
        return self.view(position + delta).outputs()

    def save(
        self,
        position: int,
        reviewer_code: str,
        reviewer_role: str,
        fidelity: int,
        fluency: int,
        grammar: int,
        naturalness: int,
        terminology: int,
        completeness: int,
        cultural_appropriateness: int,
        final_status: str,
        comment: str,
    ) -> str:
        pair: ParallelPair = self.pairs[min(max(int(position), 0), len(self.pairs) - 1)]
        try:
            event = ReviewEvent.create(
                pair_id=pair.id,
                reviewer_code=reviewer_code,
                reviewer_role=ReviewerRole(reviewer_role),
                fidelity=int(fidelity),
                fluency=int(fluency),
                grammar=int(grammar),
                naturalness=int(naturalness),
                terminology=int(terminology),
                completeness=int(completeness),
                cultural_appropriateness=int(cultural_appropriateness),
                final_status=ReviewStatus(final_status),
                comment=comment,
            )
            save_review_event(self.settings.review_events_path, event)
        except (ConfigError, ValueError) as exc:
            return f"Revue refusée : {exc}"
        return "Revue enregistrée localement. Appliquez ensuite l'étape apply-reviews."


def create_review_interface(workspace: ReviewWorkspace) -> gr.Blocks:
    """Build the private interface without launching a server."""

    first = workspace.view(0)
    with gr.Blocks(title="IvoireVoice — revue corpus parallèle") as interface:
        gr.Markdown(
            "# Revue locale FR/EN–Dioula\n"
            "Les textes et commentaires restent sur cette machine. Le code reviewer brut "
            "n'est jamais persisté."
        )
        position = gr.State(first.position)
        progress = gr.Markdown(f"Paire 1 / {first.total}")
        with gr.Row():
            source_text = gr.Textbox(label="Source", value=first.source_text, interactive=False)
            target_text = gr.Textbox(label="Cible", value=first.target_text, interactive=False)
        with gr.Row():
            direction = gr.Textbox(label="Direction", value=first.direction, interactive=False)
            variety = gr.Textbox(label="Variété", value=first.variety, interactive=False)
            dataset = gr.Textbox(label="Dataset", value=first.dataset, interactive=False)
            license_name = gr.Textbox(label="Licence", value=first.license, interactive=False)
            current = gr.Textbox(
                label="Statut actuel", value=first.existing_status, interactive=False
            )
        reviewer_code = gr.Textbox(label="Code reviewer pseudonyme", type="password")
        reviewer_role = gr.Dropdown(
            label="Rôle",
            choices=[
                ReviewerRole.COMPETENT_SPEAKER.value,
                ReviewerRole.LINGUIST.value,
                ReviewerRole.TRANSLATOR.value,
                ReviewerRole.ADJUDICATOR.value,
            ],
            value=ReviewerRole.COMPETENT_SPEAKER.value,
        )
        with gr.Row():
            fidelity = gr.Slider(1, 5, step=1, value=3, label="Fidélité")
            fluency = gr.Slider(1, 5, step=1, value=3, label="Fluidité")
            grammar = gr.Slider(1, 5, step=1, value=3, label="Grammaire")
            naturalness = gr.Slider(1, 5, step=1, value=3, label="Naturalité")
        with gr.Row():
            terminology = gr.Slider(1, 5, step=1, value=3, label="Terminologie")
            completeness = gr.Slider(1, 5, step=1, value=3, label="Complétude")
            cultural = gr.Slider(
                1, 5, step=1, value=3, label="Adéquation culturelle"
            )
        final_status = gr.Radio(
            label="Décision finale",
            choices=[
                ReviewStatus.APPROVED.value,
                ReviewStatus.NEEDS_REVISION.value,
                ReviewStatus.REJECTED.value,
            ],
            value=ReviewStatus.NEEDS_REVISION.value,
        )
        comment = gr.Textbox(label="Commentaire privé", lines=3)
        feedback = gr.Markdown()
        with gr.Row():
            previous = gr.Button("Précédent")
            save = gr.Button("Enregistrer", variant="primary")
            following = gr.Button("Suivant")
        navigation_outputs = [
            position,
            progress,
            source_text,
            target_text,
            direction,
            variety,
            dataset,
            license_name,
            current,
        ]
        previous.click(
            fn=lambda value: workspace.move(value, -1),
            inputs=[position],
            outputs=navigation_outputs,
            show_api=False,
        )
        following.click(
            fn=lambda value: workspace.move(value, 1),
            inputs=[position],
            outputs=navigation_outputs,
            show_api=False,
        )
        save.click(
            fn=workspace.save,
            inputs=[
                position,
                reviewer_code,
                reviewer_role,
                fidelity,
                fluency,
                grammar,
                naturalness,
                terminology,
                completeness,
                cultural,
                final_status,
                comment,
            ],
            outputs=[feedback],
            show_api=False,
        )
    return cast(gr.Blocks, interface)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.host not in LOOPBACK_HOSTS:
        raise ConfigError("L'interface de revue doit écouter uniquement sur loopback.")
    if not 1 <= args.port <= 65535:
        raise ConfigError("Le port de revue doit être compris entre 1 et 65535.")
    settings = load_translation_corpus_settings(args.config)
    workspace = ReviewWorkspace(settings)
    interface: Any = create_review_interface(workspace)
    interface.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        show_api=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

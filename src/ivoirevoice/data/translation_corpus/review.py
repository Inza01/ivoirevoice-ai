"""Private review persistence and aggregation helpers."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ivoirevoice.data.translation_corpus.contracts import ReviewEvent
from ivoirevoice.exceptions import ConfigError


def load_review_events(path: Path) -> tuple[ReviewEvent, ...]:
    """Load local pseudonymous reviews without exposing their comments publicly."""

    if not path.exists():
        return ()
    events: list[ReviewEvent] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
                raise ConfigError(f"{path.name}:{line_number} doit être un objet JSON.")
            events.append(ReviewEvent.from_dict(dict(raw)))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Impossible de lire les revues privées : {exc}") from exc
    return tuple(events)


def save_review_event(path: Path, event: ReviewEvent) -> None:
    """Upsert one reviewer/pair event atomically, keeping the file local."""

    existing = {
        (item.pair_id, item.reviewer_code_hash): item for item in load_review_events(path)
    }
    existing[(event.pair_id, event.reviewer_code_hash)] = event
    ordered: Sequence[ReviewEvent] = tuple(
        existing[key] for key in sorted(existing)
    )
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
        for item in ordered:
            stream.write(json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
    temporary.replace(path)

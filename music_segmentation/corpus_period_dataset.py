from __future__ import annotations

from pathlib import Path

import pandas as pd
from music21 import converter, corpus


CORPUS_GROUPS = [
    {"corpus_name": "josquin", "canonical_composer": "Josquin des Prez", "period": "Renaissance", "limit": 4},
    {"corpus_name": "palestrina", "canonical_composer": "Giovanni Pierluigi da Palestrina", "period": "Renaissance", "limit": 4},
    {"corpus_name": "bach", "canonical_composer": "Johann Sebastian Bach", "period": "Baroque", "limit": 4},
    {"corpus_name": "monteverdi", "canonical_composer": "Claudio Monteverdi", "period": "Baroque", "limit": 4},
    {"corpus_name": "mozart", "canonical_composer": "Wolfgang Amadeus Mozart", "period": "Classical", "limit": 4},
    {"corpus_name": "haydn", "canonical_composer": "Joseph Haydn", "period": "Classical", "limit": 4},
    {"corpus_name": "beethoven", "canonical_composer": "Ludwig van Beethoven", "period": "Classical", "limit": 4},
    {"corpus_name": "schumann_clara", "canonical_composer": "Clara Schumann", "period": "Romantic", "limit": 4},
    {"corpus_name": "schumann_robert", "canonical_composer": "Robert Schumann", "period": "Romantic", "limit": 4},
    {"corpus_name": "schubert", "canonical_composer": "Franz Schubert", "period": "Romantic", "limit": 1},
    {"corpus_name": "chopin", "canonical_composer": "Frédéric Chopin", "period": "Romantic", "limit": 1},
]

EXTENSION_PRIORITY = {
    ".mxl": 0,
    ".xml": 1,
    ".musicxml": 2,
    ".krn": 3,
    ".abc": 4,
}

PERIOD_ROLE_MAP = {
    "Renaissance": "train",
    "Baroque": "train",
    "Classical": "train",
    "Romantic": "transfer_test",
}


def _preferred_paths(paths: list[Path], limit: int) -> list[Path]:
    usable = [
        path for path in paths
        if path.suffix.lower() in EXTENSION_PRIORITY
    ]
    usable = sorted(
        usable,
        key=lambda path: (
            EXTENSION_PRIORITY.get(path.suffix.lower(), 999),
            len(path.parts),
            str(path),
        ),
    )
    selected: list[Path] = []
    seen_keys: set[str] = set()
    for path in usable:
        stem_key = str(path.with_suffix("")).lower()
        if stem_key in seen_keys:
            continue
        seen_keys.add(stem_key)
        selected.append(path)
        if len(selected) >= limit:
            break
    return selected


def select_corpus_period_dataset(output_csv: str | Path) -> pd.DataFrame:
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for group in CORPUS_GROUPS:
        paths = [Path(path) for path in corpus.getComposer(group["corpus_name"])]
        for path in _preferred_paths(paths, int(group["limit"])):
            relative_parts = path.parts[-3:]
            piece_id = "__".join(part.replace(".", "_") for part in relative_parts)
            rows.append(
                {
                    "piece_id": piece_id,
                    "source_path": str(path),
                    "source_name": group["corpus_name"],
                    "canonical_composer": group["canonical_composer"],
                    "period": group["period"],
                    "period_role": PERIOD_ROLE_MAP[group["period"]],
                    "midi_filename": piece_id + ".mid",
                }
            )

    frame = pd.DataFrame(rows).sort_values(["period", "canonical_composer", "piece_id"]).reset_index(drop=True)
    frame.to_csv(output_csv, index=False)
    return frame


def export_corpus_midis(selection_csv: str | Path, output_dir: str | Path) -> list[str]:
    selection_csv = Path(selection_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = pd.read_csv(selection_csv)
    exported: list[str] = []
    kept_rows = []
    skipped_rows = []
    for row in selection.itertuples(index=False):
        output_path = output_dir / row.midi_filename
        try:
            if not output_path.exists():
                score = converter.parse(row.source_path)
                score.write("midi", fp=str(output_path))
            exported.append(str(output_path))
            kept_rows.append(row._asdict())
        except Exception as exc:
            skipped_rows.append(
                {
                    "piece_id": row.piece_id,
                    "source_path": row.source_path,
                    "error": str(exc),
                }
            )

    pd.DataFrame(kept_rows).to_csv(selection_csv, index=False)
    if skipped_rows:
        Path(output_dir, "skipped_exports.csv").write_text(
            pd.DataFrame(skipped_rows).to_csv(index=False),
            encoding="utf-8",
        )
    return exported

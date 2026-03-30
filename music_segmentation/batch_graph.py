from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from .temporal_graph import build_temporal_graph_artifacts


def build_graph_dataset(
    selection_csv: str | Path,
    midi_dir: str | Path,
    output_root: str | Path,
    window_seconds: float = 4.0,
    hop_seconds: float = 2.0,
    segmentation_method: str = "pelt",
) -> pd.DataFrame:
    selection_csv = Path(selection_csv)
    midi_dir = Path(midi_dir)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    selection = pd.read_csv(selection_csv)
    records: list[dict[str, str | int | float]] = []
    failures: list[dict[str, str]] = []
    for row in selection.itertuples(index=False):
        midi_path = midi_dir / row.midi_filename
        piece_output_dir = output_root / row.piece_id
        try:
            summary = build_temporal_graph_artifacts(
                midi_path=midi_path,
                output_dir=piece_output_dir,
                window_seconds=window_seconds,
                hop_seconds=hop_seconds,
                segmentation_method=segmentation_method,
            )
        except Exception as exc:
            failures.append(
                {
                    "piece_id": row.piece_id,
                    "midi_path": str(midi_path),
                    "error": str(exc),
                }
            )
            continue
        record = {
            "piece_id": row.piece_id,
            "title": getattr(row, "title", row.piece_id),
            "composer_name": getattr(row, "composer_name", row.canonical_composer),
            "canonical_composer": row.canonical_composer,
            "period": row.period,
            "period_role": row.period_role,
            "midi_path": str(midi_path),
            "graph_output_dir": str(piece_output_dir),
            "window_features_csv": str(piece_output_dir / "window_features.csv"),
            "family_window_features_csv": str(piece_output_dir / "family_window_features.csv"),
            "segmentation_json": str(piece_output_dir / "segmentation.json"),
            "boundaries_by_family_json": str(piece_output_dir / "boundaries_by_family.json"),
            "summary_json": str(piece_output_dir / "summary.json"),
            "n_nodes": summary["n_nodes"],
            "n_edges": summary["n_edges"],
            "window_count": summary["window_count"],
        }
        records.append(record)

    dataset_index = pd.DataFrame(records)
    index_path = output_root / "graph_dataset_index.csv"
    dataset_index.to_csv(index_path, index=False)
    (output_root / "graph_dataset_index.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )
    if failures:
        pd.DataFrame(failures).to_csv(output_root / "graph_dataset_failures.csv", index=False)
    return dataset_index

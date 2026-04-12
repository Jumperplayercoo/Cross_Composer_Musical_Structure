from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import pandas as pd
import pretty_midi


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "piece"


def prepare_brahms_only_dataset(
    brahms_dir: str | Path,
    output_csv: str | Path,
    midi_dir: str | Path,
) -> dict[str, str | int]:
    brahms_dir = Path(brahms_dir)
    output_csv = Path(output_csv)
    midi_dir = Path(midi_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    midi_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int | float]] = []
    failures: list[dict[str, str]] = []
    copy_failures: list[dict[str, str]] = []

    for path in sorted(brahms_dir.iterdir()):
        if path.suffix.lower() not in {".mid", ".midi"}:
            continue
        try:
            midi = pretty_midi.PrettyMIDI(str(path))
            note_count = sum(len(instrument.notes) for instrument in midi.instruments)
            duration_seconds = float(midi.get_end_time())
            piece_id = f"brahms__{_safe_slug(path.stem)}"
            midi_filename = f"{piece_id}{path.suffix.lower()}"
            destination = midi_dir / midi_filename
            if not destination.exists():
                shutil.copy2(path, destination)
            rows.append(
                {
                    "piece_id": piece_id,
                    "source_path": str(path),
                    "source_name": "brahms_midi_folder",
                    "title": path.stem,
                    "composer_name": "Johannes Brahms",
                    "canonical_composer": "Johannes Brahms",
                    "period": "Romantic",
                    "period_role": "train",
                    "midi_filename": midi_filename,
                    "note_count": int(note_count),
                    "duration_seconds": duration_seconds,
                    "instrument_count": int(len(midi.instruments)),
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "source_path": str(path),
                    "error": str(exc),
                }
            )

    frame = pd.DataFrame(rows).sort_values("piece_id").reset_index(drop=True)
    frame.to_csv(output_csv, index=False)

    manifest = {
        "output_csv": str(output_csv),
        "midi_dir": str(midi_dir),
        "piece_count": int(len(frame)),
        "failure_count": int(len(failures)),
        "copy_failure_count": int(len(copy_failures)),
    }
    (output_csv.parent / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    if failures:
        pd.DataFrame(failures).to_csv(output_csv.parent / "scan_failures.csv", index=False)
    if copy_failures:
        pd.DataFrame(copy_failures).to_csv(output_csv.parent / "copy_failures.csv", index=False)
    return manifest

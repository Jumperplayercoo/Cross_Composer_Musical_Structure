from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil

import pandas as pd
import pretty_midi


BRAHMS_ORCHESTRAL_FILES: tuple[str, ...] = (
    "1670brahms42.mid",
    "438SYM~1.MID",
    "439symph2-2.mid",
    "440symph2-3.mid",
    "441SYM~1.MID",
    "4631brmsreq6.mid",
    "4632brmsreq2.mid",
    "4633Brahsy43.mid",
    "4634Brahsy41.mid",
)

SCHOENBERG_ORCHESTRAL_FILES: tuple[str, ...] = (
    "fop1.mid",
    "fop2.mid",
    "fop3.mid",
    "fop4.mid",
    "fop5.mid",
)

WAGNER_ORCHESTRAL_FILES: tuple[str, ...] = (
    "1490meistrsn.mid",
    "1491rhine16.mid",
    "1492tannhsov.mid",
    "1494rienziov.mid",
    "3042tristane.mid",
    "4269lohen3.mid",
    "4270lohen1.mid",
    "4843sunrise.mid",
    "758valkyrie.mid",
    "759meisters.mid",
)


@dataclass(frozen=True)
class ComposerSelection:
    key: str
    composer_name: str
    period: str
    source_name: str
    prefix: str
    filenames: tuple[str, ...]


COMPOSER_SELECTIONS: dict[str, ComposerSelection] = {
    "brahms": ComposerSelection(
        key="brahms",
        composer_name="Johannes Brahms",
        period="Romantic",
        source_name="brahms_midi_folder",
        prefix="brahms",
        filenames=BRAHMS_ORCHESTRAL_FILES,
    ),
    "schoenberg": ComposerSelection(
        key="schoenberg",
        composer_name="Arnold Schoenberg",
        period="TwentiethCentury",
        source_name="schoenberg_midi_folder",
        prefix="schoenberg",
        filenames=SCHOENBERG_ORCHESTRAL_FILES,
    ),
    "wagner": ComposerSelection(
        key="wagner",
        composer_name="Richard Wagner",
        period="Romantic",
        source_name="wagner_midi_folder",
        prefix="wagner",
        filenames=WAGNER_ORCHESTRAL_FILES,
    ),
}


def composer_selection_keys() -> tuple[str, ...]:
    return tuple(COMPOSER_SELECTIONS.keys())


def composer_display_name(composer_key: str) -> str:
    return _get_selection(composer_key).composer_name


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "piece"


def _family_label(program: int, is_drum: bool) -> str:
    if is_drum:
        return "Percussion"
    name = pretty_midi.program_to_instrument_name(program)
    if any(token in name for token in ["Trumpet", "Trombone", "Tuba", "Horn"]):
        return "Brass"
    if any(
        token in name
        for token in [
            "Flute",
            "Oboe",
            "Clarinet",
            "Bassoon",
            "Piccolo",
            "English Horn",
            "Recorder",
            "Pan Flute",
            "Shakuhachi",
            "Whistle",
            "Ocarina",
            "Sax",
        ]
    ):
        return "Woodwinds"
    if any(token in name for token in ["Violin", "Viola", "Cello", "Contrabass", "String", "Pizzicato", "Harp"]):
        return "Strings"
    return "Other"


def _profile_midi(path: Path) -> dict[str, object]:
    midi = pretty_midi.PrettyMIDI(str(path))
    family_note_counts: dict[str, int] = {}
    for instrument in midi.instruments:
        family = _family_label(instrument.program, instrument.is_drum)
        family_note_counts[family] = family_note_counts.get(family, 0) + len(instrument.notes)
    return {
        "note_count": int(sum(len(instrument.notes) for instrument in midi.instruments)),
        "duration_seconds": float(midi.get_end_time()),
        "instrument_count": int(len(midi.instruments)),
        "family_note_counts": family_note_counts,
    }


def _get_selection(composer_key: str) -> ComposerSelection:
    normalized = composer_key.strip().lower()
    if normalized not in COMPOSER_SELECTIONS:
        raise ValueError(
            f"Unknown composer selection '{composer_key}'. Expected one of: {', '.join(composer_selection_keys())}."
        )
    return COMPOSER_SELECTIONS[normalized]


def _rows_for_selection(
    composer_dir: str | Path,
    selection: ComposerSelection,
    *,
    period_role: str,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    composer_dir = Path(composer_dir)
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for filename in selection.filenames:
        path = composer_dir / filename
        if not path.exists():
            failures.append({"source_path": str(path), "error": "missing_file"})
            continue
        try:
            profile = _profile_midi(path)
            piece_id = f"{selection.prefix}__{_safe_slug(path.stem)}"
            rows.append(
                {
                    "piece_id": piece_id,
                    "source_path": str(path),
                    "source_name": selection.source_name,
                    "title": path.stem,
                    "composer_name": selection.composer_name,
                    "canonical_composer": selection.composer_name,
                    "period": selection.period,
                    "period_role": period_role,
                    "midi_filename": f"{piece_id}{path.suffix.lower()}",
                    "note_count": profile["note_count"],
                    "duration_seconds": profile["duration_seconds"],
                    "instrument_count": profile["instrument_count"],
                    "family_note_counts_json": json.dumps(profile["family_note_counts"], sort_keys=True),
                    "orchestral_selection": "explicit_curated_filelist",
                }
            )
        except Exception as exc:
            failures.append({"source_path": str(path), "error": str(exc)})
    return rows, failures


def prepare_orchestral_transfer_dataset(
    *,
    train_composer_key: str,
    transfer_composer_key: str,
    output_csv: str | Path,
    midi_dir: str | Path,
    brahms_dir: str | Path = "Brahms_MIDI",
    schoenberg_dir: str | Path = "Schoenberg_MIDI",
    wagner_dir: str | Path = "Wagner_MIDI",
) -> dict[str, object]:
    train_selection = _get_selection(train_composer_key)
    transfer_selection = _get_selection(transfer_composer_key)
    if train_selection.key == transfer_selection.key:
        raise ValueError("Train and transfer composer selections must be different.")

    output_csv = Path(output_csv)
    midi_dir = Path(midi_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    midi_dir.mkdir(parents=True, exist_ok=True)

    composer_dirs = {
        "brahms": Path(brahms_dir),
        "schoenberg": Path(schoenberg_dir),
        "wagner": Path(wagner_dir),
    }

    train_rows, train_failures = _rows_for_selection(
        composer_dirs[train_selection.key],
        train_selection,
        period_role="train",
    )
    transfer_rows, transfer_failures = _rows_for_selection(
        composer_dirs[transfer_selection.key],
        transfer_selection,
        period_role="transfer_test",
    )

    frame = (
        pd.DataFrame([*train_rows, *transfer_rows])
        .sort_values(["period", "canonical_composer", "piece_id"])
        .reset_index(drop=True)
    )
    frame.to_csv(output_csv, index=False)

    copy_failures: list[dict[str, str]] = []
    for row in frame.itertuples(index=False):
        source_path = Path(row.source_path)
        destination = midi_dir / row.midi_filename
        try:
            if not destination.exists():
                shutil.copy2(source_path, destination)
        except Exception as exc:
            copy_failures.append(
                {
                    "source_path": str(source_path),
                    "destination": str(destination),
                    "error": str(exc),
                }
            )

    manifest = {
        "output_csv": str(output_csv),
        "midi_dir": str(midi_dir),
        "piece_count": int(len(frame)),
        "train_composer_key": train_selection.key,
        "train_composer_name": train_selection.composer_name,
        "train_period": train_selection.period,
        "transfer_composer_key": transfer_selection.key,
        "transfer_composer_name": transfer_selection.composer_name,
        "transfer_period": transfer_selection.period,
        "train_piece_count": int(sum(frame["canonical_composer"] == train_selection.composer_name)) if not frame.empty else 0,
        "transfer_piece_count": int(sum(frame["canonical_composer"] == transfer_selection.composer_name)) if not frame.empty else 0,
        "period_piece_count": {
            str(period): int(count)
            for period, count in frame["period"].value_counts().sort_index().items()
        }
        if not frame.empty
        else {},
        "composer_piece_count": {
            str(composer): int(count)
            for composer, count in frame["canonical_composer"].value_counts().sort_index().items()
        }
        if not frame.empty
        else {},
        "train_failure_count": int(len(train_failures)),
        "transfer_failure_count": int(len(transfer_failures)),
        "copy_failure_count": int(len(copy_failures)),
        "selected_files_by_composer": {
            train_selection.key: list(train_selection.filenames),
            transfer_selection.key: list(transfer_selection.filenames),
        },
    }
    (output_csv.parent / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if train_failures:
        pd.DataFrame(train_failures).to_csv(output_csv.parent / f"{train_selection.key}_scan_failures.csv", index=False)
    if transfer_failures:
        pd.DataFrame(transfer_failures).to_csv(
            output_csv.parent / f"{transfer_selection.key}_scan_failures.csv",
            index=False,
        )
    if copy_failures:
        pd.DataFrame(copy_failures).to_csv(output_csv.parent / "copy_failures.csv", index=False)
    return manifest


def prepare_full_methodology_dataset(
    brahms_dir: str | Path,
    output_csv: str | Path,
    midi_dir: str | Path,
    schoenberg_dir: str | Path = "Schoenberg_MIDI",
    wagner_dir: str | Path = "Wagner_MIDI",
    train_composer_key: str = "brahms",
    transfer_composer_key: str = "schoenberg",
) -> dict[str, object]:
    return prepare_orchestral_transfer_dataset(
        train_composer_key=train_composer_key,
        transfer_composer_key=transfer_composer_key,
        output_csv=output_csv,
        midi_dir=midi_dir,
        brahms_dir=brahms_dir,
        schoenberg_dir=schoenberg_dir,
        wagner_dir=wagner_dir,
    )

from __future__ import annotations

import json
from pathlib import Path
import tarfile

import pandas as pd

from .periods import DEFAULT_PERIOD_ROLE_MAP, annotate_period


def select_period_dataset(
    catalog_path: str | Path,
    output_csv: str | Path,
    max_pieces_per_composer: int = 4,
    max_duration_seconds: float = 240.0,
    min_notes: int = 150,
    max_notes: int = 5000,
) -> pd.DataFrame:
    catalog_path = Path(catalog_path)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(
        catalog_path,
        usecols=[
            "mid",
            "title",
            "composer_name",
            "n_tracks",
            "tracks",
            "song_length.seconds",
            "n_notes",
            "subset:all_valid",
            "subset:no_license_conflict",
        ],
    )
    frame = frame[(frame["subset:all_valid"] == True) & (frame["subset:no_license_conflict"] == True)].copy()
    annotations = frame["composer_name"].apply(annotate_period).apply(pd.Series)
    frame = pd.concat([frame, annotations], axis=1)
    frame = frame[frame["period"].notna()].copy()
    frame = frame[
        (frame["song_length.seconds"] <= max_duration_seconds)
        & (frame["n_notes"] >= min_notes)
        & (frame["n_notes"] <= max_notes)
    ].copy()
    frame["period_role"] = frame["period"].map(DEFAULT_PERIOD_ROLE_MAP)
    frame = frame.sort_values(
        ["period", "canonical_composer", "song_length.seconds", "n_notes"],
        ascending=[True, True, True, False],
    )
    selected = (
        frame.groupby("canonical_composer", group_keys=False)
        .head(max_pieces_per_composer)
        .reset_index(drop=True)
    )
    selected["piece_id"] = selected["mid"].str.replace("./mid/", "", regex=False).str.replace("/", "__", regex=False).str.replace(".mid", "", regex=False)
    selected["midi_filename"] = selected["piece_id"] + ".mid"
    selected.to_csv(output_csv, index=False)
    return selected


def extract_selected_midis(
    archive_path: str | Path,
    selection_csv: str | Path,
    output_dir: str | Path,
) -> list[str]:
    archive_path = Path(archive_path)
    selection_csv = Path(selection_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = pd.read_csv(selection_csv)
    wanted = {
        str(mid).lstrip("./"): output_dir / midi_filename
        for mid, midi_filename in zip(selection["mid"], selection["midi_filename"])
    }
    extracted: list[str] = []

    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            target_path = wanted.get(member.name)
            if target_path is None:
                continue
            extracted_file = archive.extractfile(member)
            if extracted_file is None:
                continue
            target_path.write_bytes(extracted_file.read())
            extracted.append(str(target_path))
            if len(extracted) == len(wanted):
                break

    if len(extracted) != len(wanted):
        missing = sorted(set(str(path) for path in wanted.values()) - set(extracted))
        raise FileNotFoundError(f"Missing extracted MIDI files: {missing[:10]}")

    manifest_path = output_dir / "extraction_manifest.json"
    manifest_path.write_text(json.dumps({"extracted_files": extracted}, indent=2), encoding="utf-8")
    return extracted

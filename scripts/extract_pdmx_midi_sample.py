from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile

import pandas as pd


def choose_sample(catalog_path: Path) -> pd.Series:
    frame = pd.read_csv(
        catalog_path,
        usecols=[
            "mid",
            "title",
            "composer_name",
            "tracks",
            "n_tracks",
            "song_length.seconds",
            "n_notes",
            "subset:all_valid",
            "subset:no_license_conflict",
        ],
    )
    frame = frame[frame["subset:all_valid"] == True]
    frame = frame[frame["subset:no_license_conflict"] == True]
    frame = frame[frame["n_tracks"] >= 8]
    frame = frame[frame["song_length.seconds"] <= 240]
    frame = frame.sort_values(
        ["n_tracks", "n_notes", "song_length.seconds"],
        ascending=[False, False, True],
    )
    if frame.empty:
        raise ValueError("No suitable sample row found in PDMX.csv.")
    return frame.iloc[0]


def lookup_sample(catalog_path: Path, member_name: str) -> pd.Series:
    frame = pd.read_csv(
        catalog_path,
        usecols=[
            "mid",
            "title",
            "composer_name",
            "tracks",
            "n_tracks",
            "song_length.seconds",
            "n_notes",
        ],
    )
    normalized = "./" + member_name.lstrip("./")
    matches = frame[frame["mid"] == normalized]
    if matches.empty:
        raise ValueError(f"Could not find {member_name} in {catalog_path}.")
    return matches.iloc[0]


def extract_member(archive_path: Path, member_name: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = member_name.lstrip("./")
    with tarfile.open(archive_path, "r|gz") as archive:
        for tar_member in archive:
            if tar_member.name != normalized:
                continue
            extracted = archive.extractfile(tar_member)
            if extracted is None:
                raise FileNotFoundError(f"Could not extract {normalized}")
            output_path.write_bytes(extracted.read())
            return
    raise FileNotFoundError(f"Could not locate {normalized} in {archive_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract one real MIDI file from the PDMX archive.")
    parser.add_argument(
        "--catalog",
        default="data/pdmx/PDMX.csv",
        help="path to the PDMX catalog CSV",
    )
    parser.add_argument(
        "--archive",
        default="data/pdmx/mid.tar.gz",
        help="path to the PDMX MIDI tarball",
    )
    parser.add_argument(
        "--output-dir",
        default="data/pdmx/sample_mid",
        help="where to place the extracted sample",
    )
    parser.add_argument(
        "--member",
        default="",
        help="optional exact tar member to extract instead of auto-selecting from the catalog",
    )
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    archive_path = Path(args.archive)
    output_dir = Path(args.output_dir)
    if args.member:
        member_name = args.member
        sample = lookup_sample(catalog_path, member_name)
    else:
        sample = choose_sample(catalog_path)
        member_name = str(sample["mid"])
    output_path = output_dir / Path(member_name).name
    extract_member(archive_path=archive_path, member_name=member_name, output_path=output_path)

    metadata = {
        "title": None if pd.isna(sample["title"]) else str(sample["title"]),
        "composer_name": None if pd.isna(sample["composer_name"]) else str(sample["composer_name"]),
        "mid_member": member_name,
        "output_midi": str(output_path),
        "n_tracks": int(sample["n_tracks"]),
        "n_notes": int(sample["n_notes"]),
        "song_length.seconds": float(sample["song_length.seconds"]),
        "tracks": str(sample["tracks"]),
    }
    metadata_path = output_dir / "sample_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()

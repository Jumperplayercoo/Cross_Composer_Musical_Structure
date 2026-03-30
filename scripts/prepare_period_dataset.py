from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.period_dataset import extract_selected_midis, select_period_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Select and extract a period-aware PDMX subset.")
    parser.add_argument("--catalog", default="data/pdmx/PDMX.csv")
    parser.add_argument("--archive", default="data/pdmx/mid.tar.gz")
    parser.add_argument("--selection-csv", default="data/period_dataset/selected_pieces.csv")
    parser.add_argument("--midi-dir", default="data/period_dataset/midis")
    parser.add_argument("--max-pieces-per-composer", type=int, default=4)
    parser.add_argument("--max-duration-seconds", type=float, default=240.0)
    args = parser.parse_args()

    selection = select_period_dataset(
        catalog_path=args.catalog,
        output_csv=args.selection_csv,
        max_pieces_per_composer=args.max_pieces_per_composer,
        max_duration_seconds=args.max_duration_seconds,
    )
    extracted = extract_selected_midis(
        archive_path=args.archive,
        selection_csv=args.selection_csv,
        output_dir=args.midi_dir,
    )
    print(
        {
            "selected_pieces": int(len(selection)),
            "selection_csv": str(Path(args.selection_csv)),
            "midi_dir": str(Path(args.midi_dir)),
            "extracted_count": len(extracted),
        }
    )


if __name__ == "__main__":
    main()

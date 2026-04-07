from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.focused_period_dataset import (
    create_focused_selection,
    export_focused_midis,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a focused Baroque-train / 20th-century-transfer symbolic dataset."
    )
    parser.add_argument(
        "--selection-csv",
        default="data/twentieth_century_focus/selected_pieces.csv",
    )
    parser.add_argument(
        "--midi-dir",
        default="data/twentieth_century_focus/midis",
    )
    args = parser.parse_args()

    selection = create_focused_selection(args.selection_csv)
    exported = export_focused_midis(args.selection_csv, args.midi_dir)
    print(
        {
            "selected_pieces": int(len(selection)),
            "exported_count": int(len(exported)),
            "selection_csv": str(Path(args.selection_csv)),
            "midi_dir": str(Path(args.midi_dir)),
        }
    )


if __name__ == "__main__":
    main()

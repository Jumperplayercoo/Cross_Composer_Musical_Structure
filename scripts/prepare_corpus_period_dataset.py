from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.corpus_period_dataset import export_corpus_midis, select_corpus_period_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a local music21 corpus dataset grouped by period.")
    parser.add_argument("--selection-csv", default="data/corpus_period_dataset/selected_pieces.csv")
    parser.add_argument("--midi-dir", default="data/corpus_period_dataset/midis")
    args = parser.parse_args()

    selection = select_corpus_period_dataset(args.selection_csv)
    exported = export_corpus_midis(args.selection_csv, args.midi_dir)
    print(
        {
            "selected_pieces": int(len(selection)),
            "selection_csv": str(Path(args.selection_csv)),
            "midi_dir": str(Path(args.midi_dir)),
            "exported_count": len(exported),
        }
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.brahms_only_dataset import prepare_brahms_only_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a Brahms-only MIDI dataset.")
    parser.add_argument("--brahms-dir", default="Brahms_MIDI")
    parser.add_argument("--selection-csv", default="data/brahms_only_dataset/selected_pieces.csv")
    parser.add_argument("--midi-dir", default="data/brahms_only_dataset/midis")
    args = parser.parse_args()

    result = prepare_brahms_only_dataset(
        brahms_dir=args.brahms_dir,
        output_csv=args.selection_csv,
        midi_dir=args.midi_dir,
    )
    print(result)


if __name__ == "__main__":
    main()

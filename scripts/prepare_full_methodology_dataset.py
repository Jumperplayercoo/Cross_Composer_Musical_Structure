from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.full_methodology_dataset import composer_selection_keys, prepare_orchestral_transfer_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a curated orchestral train/transfer MIDI dataset."
    )
    parser.add_argument("--brahms-dir", default="Brahms_MIDI")
    parser.add_argument("--schoenberg-dir", default="Schoenberg_MIDI")
    parser.add_argument("--wagner-dir", default="Wagner_MIDI")
    parser.add_argument("--train-composer", default="brahms", choices=composer_selection_keys())
    parser.add_argument("--transfer-composer", default="schoenberg", choices=composer_selection_keys())
    parser.add_argument("--selection-csv", default="data/full_methodology_dataset/selected_pieces.csv")
    parser.add_argument("--midi-dir", default="data/full_methodology_dataset/midis")
    args = parser.parse_args()

    result = prepare_orchestral_transfer_dataset(
        train_composer_key=args.train_composer,
        transfer_composer_key=args.transfer_composer,
        brahms_dir=args.brahms_dir,
        schoenberg_dir=args.schoenberg_dir,
        wagner_dir=args.wagner_dir,
        output_csv=args.selection_csv,
        midi_dir=args.midi_dir,
    )
    print(result)


if __name__ == "__main__":
    main()

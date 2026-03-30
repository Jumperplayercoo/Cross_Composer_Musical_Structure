from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.batch_graph import build_graph_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build temporal graph artifacts for a selected MIDI dataset.")
    parser.add_argument("--selection-csv", default="data/period_dataset/selected_pieces.csv")
    parser.add_argument("--midi-dir", default="data/period_dataset/midis")
    parser.add_argument("--output-root", default="outputs/period_graph_dataset")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--hop-seconds", type=float, default=2.0)
    parser.add_argument("--segmentation-method", choices=["novelty_peaks", "pelt"], default="pelt")
    args = parser.parse_args()

    result = build_graph_dataset(
        selection_csv=args.selection_csv,
        midi_dir=args.midi_dir,
        output_root=args.output_root,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        segmentation_method=args.segmentation_method,
    )
    print(
        {
            "piece_count": int(len(result)),
            "output_root": str(Path(args.output_root)),
            "graph_index_csv": str(Path(args.output_root) / "graph_dataset_index.csv"),
        }
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation import build_temporal_graph_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a temporal note graph from a MIDI file.")
    parser.add_argument("--input-midi", required=True, help="input MIDI file")
    parser.add_argument("--output-dir", required=True, help="directory for graph artifacts")
    parser.add_argument("--overlap-threshold", type=float, default=0.2)
    parser.add_argument("--near-onset-seconds", type=float, default=0.03)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--hop-seconds", type=float, default=2.0)
    parser.add_argument(
        "--segmentation-method",
        choices=["novelty_peaks", "pelt"],
        default="novelty_peaks",
    )
    args = parser.parse_args()

    summary = build_temporal_graph_artifacts(
        midi_path=args.input_midi,
        output_dir=args.output_dir,
        overlap_threshold=args.overlap_threshold,
        near_onset_seconds=args.near_onset_seconds,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        segmentation_method=args.segmentation_method,
    )
    print(summary)


if __name__ == "__main__":
    main()

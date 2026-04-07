from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.motif_recurrence import analyze_motif_recurrence


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute motif recurrence statistics across pieces, composers, and periods."
    )
    parser.add_argument(
        "--motif-clusters-csv",
        default="outputs/motif_segment_model/motif_clusters.csv",
    )
    parser.add_argument(
        "--nearest-neighbors-csv",
        default="outputs/motif_segment_model/nearest_neighbors.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/motif_recurrence_analysis",
    )
    args = parser.parse_args()

    result = analyze_motif_recurrence(
        motif_clusters_csv=args.motif_clusters_csv,
        nearest_neighbors_csv=args.nearest_neighbors_csv,
        output_dir=args.output_dir,
    )
    print(result)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.motif_learning import train_segment_embedding_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a contrastive segment embedding model on temporal-graph segments."
    )
    parser.add_argument(
        "--graph-index-csv",
        default="outputs/corpus_graph_dataset/graph_dataset_index.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/motif_segment_model",
    )
    parser.add_argument("--boundary-method", choices=["pelt", "novelty_peaks"], default="pelt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--embedding-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--family-level",
        action="store_true",
        help="Include family-level segmented sequences in addition to ensemble segments.",
    )
    args = parser.parse_args()

    result = train_segment_embedding_model(
        graph_index_csv=args.graph_index_csv,
        output_dir=args.output_dir,
        include_family_level=args.family_level,
        boundary_method=args.boundary_method,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        embedding_size=args.embedding_size,
        learning_rate=args.learning_rate,
    )
    print(result)


if __name__ == "__main__":
    main()

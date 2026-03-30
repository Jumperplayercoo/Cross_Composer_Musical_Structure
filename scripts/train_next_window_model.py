from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.next_window_model import train_next_window_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a next-window predictor on temporal graph features.")
    parser.add_argument("--graph-index-csv", default="outputs/period_graph_dataset/graph_dataset_index.csv")
    parser.add_argument("--output-dir", default="outputs/next_window_model")
    parser.add_argument("--context-length", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    args = parser.parse_args()

    result = train_next_window_model(
        graph_index_csv=args.graph_index_csv,
        output_dir=args.output_dir,
        context_length=args.context_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
    )
    print(result)


if __name__ == "__main__":
    main()

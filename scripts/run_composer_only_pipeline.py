from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.motif_learning import train_segment_embedding_model
from music_segmentation.motif_recurrence import analyze_motif_recurrence
from music_segmentation.next_window_model import predict_piece_continuation, train_next_window_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a composer-only orchestral model pipeline from an existing graph index.")
    parser.add_argument(
        "--main-graph-index-csv",
        default="outputs/paper_results_main/graphs/graph_dataset_index.csv",
    )
    parser.add_argument("--composer", required=True)
    parser.add_argument("--period", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--epochs-next-window", type=int, default=18)
    parser.add_argument("--epochs-motif", type=int, default=12)
    parser.add_argument("--continuation-horizon", type=int, default=6)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    graph_index = pd.read_csv(args.main_graph_index_csv)
    composer_index = graph_index[graph_index["canonical_composer"] == args.composer].copy().reset_index(drop=True)
    composer_index["period"] = args.period
    composer_index["period_role"] = "train"
    graph_index_path = run_root / "graph_dataset_index.csv"
    composer_index.to_csv(graph_index_path, index=False)

    next_window_result = train_next_window_model(
        graph_index_csv=graph_index_path,
        output_dir=run_root / "next_window_model",
        epochs=args.epochs_next_window,
    )
    motif_result = train_segment_embedding_model(
        graph_index_csv=graph_index_path,
        output_dir=run_root / "motif_model",
        epochs=args.epochs_motif,
    )
    recurrence_result = analyze_motif_recurrence(
        motif_clusters_csv=run_root / "motif_model" / "motif_clusters.csv",
        nearest_neighbors_csv=run_root / "motif_model" / "nearest_neighbors.csv",
        output_dir=run_root / "recurrence",
    )

    piece_splits = pd.read_csv(run_root / "next_window_model" / "piece_splits.csv")
    val_rows = piece_splits[piece_splits["split"] == "val_in_domain"]
    continuation_result = {}
    if not val_rows.empty:
        example_row = val_rows.iloc[0]
        continuation_result = predict_piece_continuation(
            model_path=run_root / "next_window_model" / "next_window_model.pt",
            window_features_csv=Path(example_row["window_features_csv"]),
            output_dir=run_root / "continuation_example",
            horizon=args.continuation_horizon,
        )

    summary = {
        "run_root": str(run_root),
        "composer": args.composer,
        "period": args.period,
        "piece_count": int(len(composer_index)),
        "next_window": next_window_result,
        "motif": motif_result,
        "recurrence": recurrence_result,
        "continuation": continuation_result,
    }
    (run_root / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.batch_graph import build_graph_dataset
from music_segmentation.full_methodology_dataset import (
    composer_display_name,
    composer_selection_keys,
    prepare_orchestral_transfer_dataset,
)
from music_segmentation.motif_learning import train_segment_embedding_model
from music_segmentation.motif_recurrence import analyze_motif_recurrence
from music_segmentation.next_window_model import predict_piece_continuation, train_next_window_model
from music_segmentation.source_catalog import export_source_catalog


def _write_output_manifest(base_dir: Path, *, train_composer_name: str, transfer_composer_name: str) -> None:
    manifest = {
        "dataset": {
            "selection_csv": {
                "type": "dataset manifest",
                "path": str(base_dir / "data" / "selected_pieces.csv"),
                "description": f"List of curated orchestral {train_composer_name} and {transfer_composer_name} pieces with composer, period, role, family profiles, and copied MIDI filename.",
            },
            "dataset_manifest_json": {
                "type": "dataset summary",
                "path": str(base_dir / "data" / "dataset_manifest.json"),
                "description": f"Counts of orchestral {train_composer_name} and {transfer_composer_name} pieces plus the explicit selected file lists and scan/copy status.",
            },
        },
        "graph_stage": {
            "graph_dataset_index_csv": {
                "type": "graph artifact index",
                "path": str(base_dir / "graphs" / "graph_dataset_index.csv"),
                "description": "Per-piece index of graph outputs and segmentation files.",
            },
            "per_piece_outputs": {
                "type": "graph + segmentation artifacts",
                "path": str(base_dir / "graphs"),
                "description": "Each piece directory contains note_nodes.csv, note_edges.csv, window_features.csv, family_window_features.csv, segmentation.json, boundaries_by_family.json, and plots.",
            },
        },
        "forecast_stage": {
            "eval_metrics_json": {
                "type": "next-window evaluation",
                "path": str(base_dir / "next_window_model" / "eval_metrics.json"),
                "description": "In-domain and transfer metrics for next-window prediction.",
            },
            "piece_splits_csv": {
                "type": "train/val/transfer split map",
                "path": str(base_dir / "next_window_model" / "piece_splits.csv"),
                "description": "Shows which pieces were used for train, validation, and transfer evaluation.",
            },
            "predictions_sample_csv": {
                "type": "forecast sample table",
                "path": str(base_dir / "next_window_model" / "predictions_sample.csv"),
                "description": "Predicted vs actual window-level features for a sample of windows.",
            },
            "continuation_dir": {
                "type": "piece continuation forecast",
                "path": str(base_dir / "continuation_examples"),
                "description": f"Forecast plots and CSVs for example {train_composer_name} and {transfer_composer_name} orchestral continuations.",
            },
        },
        "motif_stage": {
            "segment_catalog_csv": {
                "type": "segment inventory",
                "path": str(base_dir / "motif_model" / "segment_catalog.csv"),
                "description": "Chronological segment list with period/composer metadata.",
            },
            "segment_embeddings_csv": {
                "type": "segment embeddings",
                "path": str(base_dir / "motif_model" / "segment_embeddings.csv"),
                "description": "Embedding vector per segment.",
            },
            "motif_clusters_csv": {
                "type": "motif cluster assignments",
                "path": str(base_dir / "motif_model" / "motif_clusters.csv"),
                "description": "Cluster id and distance-to-cluster per segment.",
            },
            "motif_retrieval_metrics_json": {
                "type": "contrastive retrieval metrics",
                "path": str(base_dir / "motif_model" / "motif_retrieval_metrics.json"),
                "description": "Top-1 retrieval accuracy for train/val/transfer segments.",
            },
            "motif_timelines_dir": {
                "type": "motif timeline plots",
                "path": str(base_dir / "motif_model" / "motif_timelines"),
                "description": "Per-piece chronological motif cluster timelines.",
            },
        },
        "recurrence_stage": {
            "motif_recurrence_summary_json": {
                "type": "high-level recurrence summary",
                "path": str(base_dir / "recurrence" / "motif_recurrence_summary.json"),
                "description": "Composer and period recurrence summary metrics.",
            },
            "piece_recurrence_summary_csv": {
                "type": "piece-level recurrence metrics",
                "path": str(base_dir / "recurrence" / "piece_recurrence_summary.csv"),
                "description": "Recurrence fraction, density, lag, entropy, and dominant-cluster share per piece.",
            },
            "composer_recurrence_summary_csv": {
                "type": "composer-level recurrence metrics",
                "path": str(base_dir / "recurrence" / "composer_recurrence_summary.csv"),
                "description": "Aggregated recurrence metrics grouped by composer.",
            },
            "period_recurrence_summary_csv": {
                "type": "period-level recurrence metrics",
                "path": str(base_dir / "recurrence" / "period_recurrence_summary.csv"),
                "description": "Aggregated recurrence metrics grouped by period.",
            },
            "pair_overlap_csvs": {
                "type": "motif-bank overlap tables",
                "path": str(base_dir / "recurrence"),
                "description": "Pairwise overlap between periods and composers using cluster distributions.",
            },
        },
        "source_catalog": {
            "source_catalog_csv": {
                "type": "recommended source catalog",
                "path": str(base_dir / "source_catalog" / "source_catalog.csv"),
                "description": "Dataset expansion options derived from the methodology PDF.",
            },
        },
    }
    (base_dir / "output_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an orchestral train-to-transfer methodology pipeline.")
    parser.add_argument("--brahms-dir", default="Brahms_MIDI")
    parser.add_argument("--schoenberg-dir", default="Schoenberg_MIDI")
    parser.add_argument("--wagner-dir", default="Wagner_MIDI")
    parser.add_argument("--train-composer", default="brahms", choices=composer_selection_keys())
    parser.add_argument("--transfer-composer", default="schoenberg", choices=composer_selection_keys())
    parser.add_argument("--run-root", default="outputs/full_methodology_run")
    parser.add_argument("--epochs-next-window", type=int, default=20)
    parser.add_argument("--epochs-motif", type=int, default=18)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    data_dir = run_root / "data"
    midi_dir = data_dir / "midis"
    graphs_dir = run_root / "graphs"
    next_window_dir = run_root / "next_window_model"
    motif_dir = run_root / "motif_model"
    recurrence_dir = run_root / "recurrence"
    source_catalog_dir = run_root / "source_catalog"
    continuation_dir = run_root / "continuation_examples"
    continuation_dir.mkdir(parents=True, exist_ok=True)

    dataset_result = prepare_orchestral_transfer_dataset(
        train_composer_key=args.train_composer,
        transfer_composer_key=args.transfer_composer,
        brahms_dir=args.brahms_dir,
        schoenberg_dir=args.schoenberg_dir,
        wagner_dir=args.wagner_dir,
        output_csv=data_dir / "selected_pieces.csv",
        midi_dir=midi_dir,
    )
    graph_index = build_graph_dataset(
        selection_csv=data_dir / "selected_pieces.csv",
        midi_dir=midi_dir,
        output_root=graphs_dir,
        segmentation_method="pelt",
    )
    next_window_result = train_next_window_model(
        graph_index_csv=graphs_dir / "graph_dataset_index.csv",
        output_dir=next_window_dir,
        epochs=args.epochs_next_window,
    )
    motif_result = train_segment_embedding_model(
        graph_index_csv=graphs_dir / "graph_dataset_index.csv",
        output_dir=motif_dir,
        epochs=args.epochs_motif,
    )
    recurrence_result = analyze_motif_recurrence(
        motif_clusters_csv=motif_dir / "motif_clusters.csv",
        nearest_neighbors_csv=motif_dir / "nearest_neighbors.csv",
        output_dir=recurrence_dir,
    )
    source_result = export_source_catalog(source_catalog_dir)

    graph_index_frame = graph_index.copy()
    train_composer_name = composer_display_name(args.train_composer)
    transfer_composer_name = composer_display_name(args.transfer_composer)
    train_row = graph_index_frame[graph_index_frame["canonical_composer"] == train_composer_name].head(1)
    transfer_row = graph_index_frame[graph_index_frame["canonical_composer"] == transfer_composer_name].head(1)
    continuation_outputs = {}
    if not train_row.empty:
        continuation_outputs[args.train_composer] = predict_piece_continuation(
            model_path=next_window_dir / "next_window_model.pt",
            window_features_csv=Path(train_row.iloc[0]["window_features_csv"]),
            output_dir=continuation_dir / f"{args.train_composer}_example",
            horizon=6,
        )
    if not transfer_row.empty:
        continuation_outputs[args.transfer_composer] = predict_piece_continuation(
            model_path=next_window_dir / "next_window_model.pt",
            window_features_csv=Path(transfer_row.iloc[0]["window_features_csv"]),
            output_dir=continuation_dir / f"{args.transfer_composer}_example",
            horizon=4,
        )

    _write_output_manifest(
        run_root,
        train_composer_name=train_composer_name,
        transfer_composer_name=transfer_composer_name,
    )
    summary = {
        "run_root": str(run_root),
        "train_composer": train_composer_name,
        "transfer_composer": transfer_composer_name,
        "dataset": dataset_result,
        "graph_piece_count": int(len(graph_index)),
        "next_window": next_window_result,
        "motif": motif_result,
        "recurrence": recurrence_result,
        "source_catalog": source_result,
        "continuations": continuation_outputs,
        "output_manifest": str(run_root / "output_manifest.json"),
    }
    (run_root / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

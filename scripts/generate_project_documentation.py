from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_segmentation_rows(graph_index_csv: Path) -> pd.DataFrame:
    graph_index = pd.read_csv(graph_index_csv)
    rows = []
    for row in graph_index.itertuples(index=False):
        payload = _load_json(Path(row.segmentation_json))
        novelty = payload.get("novelty", [])
        boundaries = payload.get("boundaries", {})
        rows.append(
            {
                "piece_id": row.piece_id,
                "composer_name": row.composer_name,
                "canonical_composer": row.canonical_composer,
                "period": row.period,
                "window_count": int(row.window_count),
                "n_nodes": int(row.n_nodes),
                "n_edges": int(row.n_edges),
                "novelty_peak_count": int(len(boundaries.get("novelty_peaks", []))),
                "pelt_boundary_count": int(len(boundaries.get("pelt", []))),
                "mean_novelty": float(sum(novelty) / len(novelty)) if novelty else 0.0,
                "max_novelty": float(max(novelty)) if novelty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _aggregate_segmentation(segmentation_frame: pd.DataFrame, group_column: str) -> pd.DataFrame:
    rows = []
    for group, frame in segmentation_frame.groupby(group_column):
        rows.append(
            {
                group_column: group,
                "piece_count": int(len(frame)),
                "mean_window_count": float(frame["window_count"].mean()),
                "mean_pelt_boundary_count": float(frame["pelt_boundary_count"].mean()),
                "mean_novelty_peak_count": float(frame["novelty_peak_count"].mean()),
                "mean_novelty": float(frame["mean_novelty"].mean()),
                "mean_max_novelty": float(frame["max_novelty"].mean()),
                "mean_nodes": float(frame["n_nodes"].mean()),
                "mean_edges": float(frame["n_edges"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(group_column).reset_index(drop=True)


def _write_segmentation_summaries_for_main_run(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    segmentation_piece = _load_segmentation_rows(run_root / "graphs" / "graph_dataset_index.csv")
    segmentation_piece.to_csv(run_root / "segmentation_piece_summary.csv", index=False)
    segmentation_composer = _aggregate_segmentation(segmentation_piece, "canonical_composer")
    segmentation_composer.to_csv(run_root / "segmentation_composer_summary.csv", index=False)
    segmentation_period = _aggregate_segmentation(segmentation_piece, "period")
    segmentation_period.to_csv(run_root / "segmentation_period_summary.csv", index=False)
    return segmentation_piece, segmentation_composer, segmentation_period


def _write_segmentation_summaries_for_composer_run(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    segmentation_piece = _load_segmentation_rows(run_root / "graph_dataset_index.csv")
    segmentation_piece.to_csv(run_root / "segmentation_piece_summary.csv", index=False)
    segmentation_composer = _aggregate_segmentation(segmentation_piece, "canonical_composer")
    segmentation_composer.to_csv(run_root / "segmentation_composer_summary.csv", index=False)
    return segmentation_piece, segmentation_composer


def _cross_composer_pairs(main_run_root: Path) -> pd.DataFrame:
    overlap = pd.read_csv(main_run_root / "recurrence" / "composer_pair_overlap.csv")
    overlap = overlap[
        overlap["canonical_composer_left"] != overlap["canonical_composer_right"]
    ].copy()
    overlap = overlap.sort_values(
        ["distribution_js_divergence", "canonical_composer_left", "canonical_composer_right"]
    ).reset_index(drop=True)
    overlap.to_csv(main_run_root / "cross_composer_pair_overlap.csv", index=False)
    return overlap


def _pair_metrics(overlap_frame: pd.DataFrame, left_name: str, right_name: str) -> dict[str, float]:
    pair = overlap_frame[
        (
            (overlap_frame["canonical_composer_left"] == left_name)
            & (overlap_frame["canonical_composer_right"] == right_name)
        )
        | (
            (overlap_frame["canonical_composer_left"] == right_name)
            & (overlap_frame["canonical_composer_right"] == left_name)
        )
    ].reset_index(drop=True)
    if pair.empty:
        return {
            "distribution_cosine": float("nan"),
            "distribution_js_divergence": float("nan"),
            "cluster_set_jaccard": float("nan"),
        }
    row = pair.iloc[0]
    return {
        "distribution_cosine": float(row["distribution_cosine"]),
        "distribution_js_divergence": float(row["distribution_js_divergence"]),
        "cluster_set_jaccard": float(row["cluster_set_jaccard"]),
    }


def _main_run_summary(run_root: Path) -> dict[str, object]:
    return {
        "next_window": _load_json(run_root / "next_window_model" / "eval_metrics.json"),
        "motif": _load_json(run_root / "motif_model" / "motif_retrieval_metrics.json"),
        "recurrence": _load_json(run_root / "recurrence" / "motif_recurrence_summary.json"),
    }


def _composer_run_summary(run_root: Path) -> dict[str, object]:
    return {
        "next_window": _load_json(run_root / "next_window_model" / "eval_metrics.json"),
        "motif": _load_json(run_root / "motif_model" / "motif_retrieval_metrics.json"),
        "recurrence": _load_json(run_root / "recurrence" / "motif_recurrence_summary.json"),
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate orchestral-results documentation and summary tables.")
    parser.add_argument("--main-run-root", default="outputs/paper_results_main")
    parser.add_argument("--brahms-run-root", default="outputs/paper_results_brahms_only")
    parser.add_argument("--schoenberg-run-root", default="outputs/paper_results_schoenberg_only")
    parser.add_argument("--wagner-main-run-root", default="outputs/paper_results_wagner_to_schoenberg")
    parser.add_argument("--wagner-run-root", default="outputs/paper_results_wagner_only")
    parser.add_argument("--output-txt", default="outputs/RESULTS_GUIDE.txt")
    args = parser.parse_args()

    main_run_root = Path(args.main_run_root)
    brahms_run_root = Path(args.brahms_run_root)
    schoenberg_run_root = Path(args.schoenberg_run_root)
    wagner_main_run_root = Path(args.wagner_main_run_root)
    wagner_run_root = Path(args.wagner_run_root)
    output_txt = Path(args.output_txt)
    output_txt.parent.mkdir(parents=True, exist_ok=True)

    brahms_main = _main_run_summary(main_run_root)
    brahms_only = _composer_run_summary(brahms_run_root)
    schoenberg_only = _composer_run_summary(schoenberg_run_root)
    wagner_main = _main_run_summary(wagner_main_run_root)
    wagner_only = _composer_run_summary(wagner_run_root)

    _write_segmentation_summaries_for_main_run(main_run_root)
    _write_segmentation_summaries_for_main_run(wagner_main_run_root)
    _write_segmentation_summaries_for_composer_run(brahms_run_root)
    _write_segmentation_summaries_for_composer_run(schoenberg_run_root)
    _write_segmentation_summaries_for_composer_run(wagner_run_root)

    brahms_cross_pairs = _cross_composer_pairs(main_run_root)
    wagner_cross_pairs = _cross_composer_pairs(wagner_main_run_root)
    brahms_schoenberg_pair = _pair_metrics(brahms_cross_pairs, "Johannes Brahms", "Arnold Schoenberg")
    wagner_schoenberg_pair = _pair_metrics(wagner_cross_pairs, "Richard Wagner", "Arnold Schoenberg")

    guide = f"""RESULTS GUIDE FOR THE ORCHESTRAL BRAHMS / WAGNER / SCHOENBERG PROJECT

This expanded rerun keeps only orchestral works. Piano sonatas and other non-orchestral files were removed from the modeling corpus, and the new Wagner add-on follows the same phrasing / motif workflow as the earlier Brahms/Schoenberg results.

FINAL OUTPUT COLLECTIONS
1. Brahms-trained, Schoenberg-tested transfer run: {main_run_root}
2. Brahms-only orchestral run: {brahms_run_root}
3. Schoenberg-only orchestral run: {schoenberg_run_root}
4. Wagner-trained, Schoenberg-tested transfer run: {wagner_main_run_root}
5. Wagner-only orchestral run: {wagner_run_root}

FAMILY CATEGORIES
- The temporal graph and family-share outputs use these macro-families:
  Brass, Woodwinds, Percussion, Strings, and Other.
- For orchestral works, the first four families are the main focus.
- Other remains in the tables for instruments that do not fit those four families.

WHAT EACH RUN IS FOR
- Brahms main run: trains on Brahms orchestral works and evaluates transfer on Schoenberg orchestral works.
- Brahms-only run: checks whether the phrasing and motif pipeline works inside Brahms alone.
- Schoenberg-only run: checks the same pipeline inside Schoenberg alone.
- Wagner main run: trains on Wagner orchestral works and evaluates transfer on Schoenberg orchestral works.
- Wagner-only run: checks whether the phrasing and motif pipeline works inside Wagner alone.

BRAHMS-TO-SCHOENBERG TRANSFER RUN
- Dataset manifest: {main_run_root / 'data' / 'dataset_manifest.json'}
- Piece list: {main_run_root / 'data' / 'selected_pieces.csv'}
- Graph index: {main_run_root / 'graphs' / 'graph_dataset_index.csv'}
- Segmentation summary by piece: {main_run_root / 'segmentation_piece_summary.csv'}
- Segmentation summary by composer: {main_run_root / 'segmentation_composer_summary.csv'}
- Segmentation summary by period: {main_run_root / 'segmentation_period_summary.csv'}
- Forecast metrics: {main_run_root / 'next_window_model' / 'eval_metrics.json'}
- Forecast sample rows: {main_run_root / 'next_window_model' / 'predictions_sample.csv'}
- Continuation examples: {main_run_root / 'continuation_examples'}
- Motif retrieval metrics: {main_run_root / 'motif_model' / 'motif_retrieval_metrics.json'}
- Segment catalog: {main_run_root / 'motif_model' / 'segment_catalog.csv'}
- Motif clusters: {main_run_root / 'motif_model' / 'motif_clusters.csv'}
- Recurrence summary: {main_run_root / 'recurrence' / 'motif_recurrence_summary.json'}
- Cross-composer motif overlap: {main_run_root / 'cross_composer_pair_overlap.csv'}

BRAHMS-ONLY RUN
- Graph index: {brahms_run_root / 'graph_dataset_index.csv'}
- Segmentation summary: {brahms_run_root / 'segmentation_piece_summary.csv'}
- Forecast metrics: {brahms_run_root / 'next_window_model' / 'eval_metrics.json'}
- Motif retrieval metrics: {brahms_run_root / 'motif_model' / 'motif_retrieval_metrics.json'}
- Recurrence summary: {brahms_run_root / 'recurrence' / 'motif_recurrence_summary.json'}
- Continuation example: {brahms_run_root / 'continuation_example'}

SCHOENBERG-ONLY RUN
- Graph index: {schoenberg_run_root / 'graph_dataset_index.csv'}
- Segmentation summary: {schoenberg_run_root / 'segmentation_piece_summary.csv'}
- Forecast metrics: {schoenberg_run_root / 'next_window_model' / 'eval_metrics.json'}
- Motif retrieval metrics: {schoenberg_run_root / 'motif_model' / 'motif_retrieval_metrics.json'}
- Recurrence summary: {schoenberg_run_root / 'recurrence' / 'motif_recurrence_summary.json'}
- Continuation example: {schoenberg_run_root / 'continuation_example'}

WAGNER-TO-SCHOENBERG TRANSFER RUN
- Dataset manifest: {wagner_main_run_root / 'data' / 'dataset_manifest.json'}
- Piece list: {wagner_main_run_root / 'data' / 'selected_pieces.csv'}
- Graph index: {wagner_main_run_root / 'graphs' / 'graph_dataset_index.csv'}
- Segmentation summary by piece: {wagner_main_run_root / 'segmentation_piece_summary.csv'}
- Segmentation summary by composer: {wagner_main_run_root / 'segmentation_composer_summary.csv'}
- Segmentation summary by period: {wagner_main_run_root / 'segmentation_period_summary.csv'}
- Forecast metrics: {wagner_main_run_root / 'next_window_model' / 'eval_metrics.json'}
- Forecast sample rows: {wagner_main_run_root / 'next_window_model' / 'predictions_sample.csv'}
- Continuation examples: {wagner_main_run_root / 'continuation_examples'}
- Motif retrieval metrics: {wagner_main_run_root / 'motif_model' / 'motif_retrieval_metrics.json'}
- Segment catalog: {wagner_main_run_root / 'motif_model' / 'segment_catalog.csv'}
- Motif clusters: {wagner_main_run_root / 'motif_model' / 'motif_clusters.csv'}
- Recurrence summary: {wagner_main_run_root / 'recurrence' / 'motif_recurrence_summary.json'}
- Cross-composer motif overlap: {wagner_main_run_root / 'cross_composer_pair_overlap.csv'}

WAGNER-ONLY RUN
- Graph index: {wagner_run_root / 'graph_dataset_index.csv'}
- Segmentation summary: {wagner_run_root / 'segmentation_piece_summary.csv'}
- Forecast metrics: {wagner_run_root / 'next_window_model' / 'eval_metrics.json'}
- Motif retrieval metrics: {wagner_run_root / 'motif_model' / 'motif_retrieval_metrics.json'}
- Recurrence summary: {wagner_run_root / 'recurrence' / 'motif_recurrence_summary.json'}
- Continuation example: {wagner_run_root / 'continuation_example'}

METRICS TESTED
- Next-window model:
  MSE = mean squared error between predicted and actual future graph windows.
  MAE = mean absolute error.
  Cosine = directional similarity between predicted and actual feature vectors.
  Baseline = persistence baseline that repeats the previous window.
- Motif model:
  Top-1 retrieval accuracy = whether an augmented version of a segment retrieves its matching segment embedding.
- Segmentation:
  pelt_boundary_count = number of structural boundaries found by graph-based changepoint detection.
  novelty_peak_count = number of local novelty peaks.
  mean_novelty and max_novelty = strength of within-piece structural change signals.
- Recurrence:
  recurrent_segment_fraction = fraction of segments whose motif cluster returns later in the piece.
  recurrence_density = proportion of segment pairs that share a motif cluster.
  return_lag_seconds = average time until a motif cluster comes back.
  cluster entropy = diversity of motif clusters used in a piece or composer bank.
  overlap tables = cosine, Jensen-Shannon divergence, and Jaccard overlap for motif-cluster distributions.

MAIN FINDINGS FROM THE BRAHMS RESULTS
- Brahms-trained forecast train MSE: {_fmt(brahms_main['next_window']['train_in_domain']['model_mse'])}
- Brahms-trained forecast val MSE: {_fmt(brahms_main['next_window']['val_in_domain']['model_mse'])}
- Brahms-trained forecast on Schoenberg MSE: {_fmt(brahms_main['next_window'].get('transfer_TwentiethCentury', {}).get('model_mse', float('nan')))}
- Brahms-trained motif retrieval on Schoenberg: {_fmt(brahms_main['motif'].get('transfer_TwentiethCentury', {}).get('top1_accuracy', float('nan')))}
- Brahms-only forecast val MSE: {_fmt(brahms_only['next_window']['val_in_domain']['model_mse'])}
- Brahms-only motif val top-1: {_fmt(brahms_only['motif'].get('val_in_domain', {}).get('top1_accuracy', float('nan')))}
- Schoenberg-only forecast val MSE: {_fmt(schoenberg_only['next_window']['val_in_domain']['model_mse'])}
- Schoenberg-only motif val top-1: {_fmt(schoenberg_only['motif'].get('val_in_domain', {}).get('top1_accuracy', float('nan')))}
- Brahms recurrent-segment fraction: {_fmt(brahms_only['recurrence']['periods'].get('Romantic', {}).get('mean_recurrent_segment_fraction', float('nan')))}
- Schoenberg recurrent-segment fraction: {_fmt(schoenberg_only['recurrence']['periods'].get('TwentiethCentury', {}).get('mean_recurrent_segment_fraction', float('nan')))}
- Brahms versus Schoenberg motif-distribution cosine: {_fmt(brahms_schoenberg_pair['distribution_cosine'])}
- Brahms versus Schoenberg motif-distribution JS divergence: {_fmt(brahms_schoenberg_pair['distribution_js_divergence'])}
- Brahms versus Schoenberg motif-cluster Jaccard overlap: {_fmt(brahms_schoenberg_pair['cluster_set_jaccard'])}

MAIN FINDINGS FROM THE WAGNER ADD-ON
- Wagner-trained forecast train MSE: {_fmt(wagner_main['next_window']['train_in_domain']['model_mse'])}
- Wagner-trained forecast val MSE: {_fmt(wagner_main['next_window']['val_in_domain']['model_mse'])}
- Wagner-trained forecast on Schoenberg MSE: {_fmt(wagner_main['next_window'].get('transfer_TwentiethCentury', {}).get('model_mse', float('nan')))}
- Wagner-trained motif retrieval on Schoenberg: {_fmt(wagner_main['motif'].get('transfer_TwentiethCentury', {}).get('top1_accuracy', float('nan')))}
- Wagner-only forecast val MSE: {_fmt(wagner_only['next_window']['val_in_domain']['model_mse'])}
- Wagner-only motif val top-1: {_fmt(wagner_only['motif'].get('val_in_domain', {}).get('top1_accuracy', float('nan')))}
- Wagner recurrent-segment fraction: {_fmt(wagner_only['recurrence']['periods'].get('Romantic', {}).get('mean_recurrent_segment_fraction', float('nan')))}
- Wagner versus Schoenberg motif-distribution cosine: {_fmt(wagner_schoenberg_pair['distribution_cosine'])}
- Wagner versus Schoenberg motif-distribution JS divergence: {_fmt(wagner_schoenberg_pair['distribution_js_divergence'])}
- Wagner versus Schoenberg motif-cluster Jaccard overlap: {_fmt(wagner_schoenberg_pair['cluster_set_jaccard'])}

HOW TO READ THE OUTPUTS
- In each piece graph folder, note_nodes.csv and note_edges.csv show the temporal note graph itself.
- window_features.csv tracks phrase-scale graph behavior over time.
- family_window_features.csv breaks those changes into Brass, Woodwinds, Percussion, Strings, and Other.
- segmentation.json shows the full-ensemble boundaries and novelty curve.
- boundaries_by_family.json shows which families shift structurally at which windows.
- segment_catalog.csv is the list of phrase-like candidate motif segments created from the graph boundaries.
- motif_clusters.csv shows which segments the embedding model considers related.
- recurrence tables quantify how often motif material returns and how far apart those returns are.

COMMANDS TO OBTAIN MORE RESULTS
- Re-run the main Brahms-to-Schoenberg transfer pipeline:
  python scripts\\run_full_methodology_pipeline.py --train-composer brahms --transfer-composer schoenberg --brahms-dir Brahms_MIDI --schoenberg-dir Schoenberg_MIDI --run-root outputs\\paper_results_main
- Re-run the Brahms-only orchestral pipeline:
  python scripts\\run_composer_only_pipeline.py --main-graph-index-csv outputs\\paper_results_main\\graphs\\graph_dataset_index.csv --composer "Johannes Brahms" --period Romantic --run-root outputs\\paper_results_brahms_only
- Re-run the Schoenberg-only orchestral pipeline:
  python scripts\\run_composer_only_pipeline.py --main-graph-index-csv outputs\\paper_results_main\\graphs\\graph_dataset_index.csv --composer "Arnold Schoenberg" --period TwentiethCentury --run-root outputs\\paper_results_schoenberg_only
- Re-run the Wagner-to-Schoenberg transfer pipeline:
  python scripts\\run_full_methodology_pipeline.py --train-composer wagner --transfer-composer schoenberg --wagner-dir Wagner_MIDI --schoenberg-dir Schoenberg_MIDI --run-root outputs\\paper_results_wagner_to_schoenberg
- Re-run the Wagner-only orchestral pipeline:
  python scripts\\run_composer_only_pipeline.py --main-graph-index-csv outputs\\paper_results_wagner_to_schoenberg\\graphs\\graph_dataset_index.csv --composer "Richard Wagner" --period Romantic --run-root outputs\\paper_results_wagner_only
- Regenerate this guide:
  python scripts\\generate_project_documentation.py --main-run-root outputs\\paper_results_main --brahms-run-root outputs\\paper_results_brahms_only --schoenberg-run-root outputs\\paper_results_schoenberg_only --wagner-main-run-root outputs\\paper_results_wagner_to_schoenberg --wagner-run-root outputs\\paper_results_wagner_only --output-txt outputs\\RESULTS_GUIDE.txt

DESIGN REFERENCES
- Killick, Fearnhead, Eckley (2012) for PELT changepoint detection.
- Hernandez-Olivan et al. for graph-based symbolic structure analysis.
- Recent contrastive symbolic-music representation papers for the motif embedding stage.
- The methodology PDF you provided for the multilevel graph-to-motif workflow.

IMPORTANT LIMITATIONS
- The Brahms, Wagner, and Schoenberg orchestral subsets are still small compared with modern machine-learning datasets.
- Transfer and motif results should be interpreted as focused case-study evidence, not broad population claims.
- Some orchestral MIDI files still contain non-core tracks, which is why Other can appear even in orchestral runs.
"""
    output_txt.write_text(guide, encoding="utf-8")
    print(
        {
            "main_run_root": str(main_run_root),
            "brahms_run_root": str(brahms_run_root),
            "schoenberg_run_root": str(schoenberg_run_root),
            "wagner_main_run_root": str(wagner_main_run_root),
            "wagner_run_root": str(wagner_run_root),
            "documentation_txt": str(output_txt),
            "brahms_cross_composer_pair_overlap_csv": str(main_run_root / "cross_composer_pair_overlap.csv"),
            "wagner_cross_composer_pair_overlap_csv": str(wagner_main_run_root / "cross_composer_pair_overlap.csv"),
        }
    )


if __name__ == "__main__":
    main()

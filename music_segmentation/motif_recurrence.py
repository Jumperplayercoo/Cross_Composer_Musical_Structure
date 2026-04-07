from __future__ import annotations

import json
from math import comb, log2
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _entropy_from_counts(counts: pd.Series) -> float:
    if counts.empty:
        return 0.0
    probabilities = counts.to_numpy(dtype=float)
    probabilities = probabilities / probabilities.sum()
    return float(-np.sum([p * log2(p) for p in probabilities if p > 0]))


def _distribution(values: pd.Series, labels: list[int]) -> np.ndarray:
    return (
        values.value_counts(normalize=True)
        .reindex(labels, fill_value=0.0)
        .to_numpy(dtype=float)
    )


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    midpoint = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, midpoint) + 0.5 * _kl(q, midpoint)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _summarize_piece(piece_frame: pd.DataFrame) -> tuple[dict[str, str | int | float], list[dict[str, str | int | float]]]:
    piece_frame = piece_frame.sort_values(["start_seconds", "window_start", "segment_id"]).reset_index(drop=True)
    cluster_counts = piece_frame["cluster_id"].value_counts().sort_index()
    repeated_counts = cluster_counts[cluster_counts >= 2]
    recurrent_segment_fraction = (
        float(repeated_counts.sum() / len(piece_frame)) if len(piece_frame) > 0 else 0.0
    )
    recurrence_pair_count = int(sum(comb(int(count), 2) for count in repeated_counts))
    possible_pairs = comb(len(piece_frame), 2) if len(piece_frame) >= 2 else 0
    recurrence_density = (
        float(recurrence_pair_count / possible_pairs) if possible_pairs > 0 else 0.0
    )
    dominant_cluster_share = (
        float(cluster_counts.max() / len(piece_frame)) if len(piece_frame) > 0 else 0.0
    )
    adjacent_same_cluster_rate = (
        float(np.mean(piece_frame["cluster_id"].to_numpy()[1:] == piece_frame["cluster_id"].to_numpy()[:-1]))
        if len(piece_frame) >= 2
        else 0.0
    )

    recurrence_rows: list[dict[str, str | int | float]] = []
    lag_segments: list[int] = []
    lag_seconds: list[float] = []
    return_lag_segments: list[int] = []
    return_lag_seconds: list[float] = []

    for cluster_id, cluster_frame in piece_frame.groupby("cluster_id"):
        cluster_frame = cluster_frame.sort_values("start_seconds").reset_index(drop=True)
        for left_index in range(len(cluster_frame)):
            if left_index + 1 < len(cluster_frame):
                return_lag_segments.append(
                    int(cluster_frame.loc[left_index + 1, "window_start"] - cluster_frame.loc[left_index, "window_start"])
                )
                return_lag_seconds.append(
                    float(cluster_frame.loc[left_index + 1, "start_seconds"] - cluster_frame.loc[left_index, "start_seconds"])
                )
            for right_index in range(left_index + 1, len(cluster_frame)):
                lag_in_segments = int(
                    cluster_frame.loc[right_index, "window_start"] - cluster_frame.loc[left_index, "window_start"]
                )
                lag_in_seconds = float(
                    cluster_frame.loc[right_index, "start_seconds"] - cluster_frame.loc[left_index, "start_seconds"]
                )
                lag_segments.append(lag_in_segments)
                lag_seconds.append(lag_in_seconds)
                recurrence_rows.append(
                    {
                        "piece_id": cluster_frame.loc[left_index, "piece_id"],
                        "period": cluster_frame.loc[left_index, "period"],
                        "composer_name": cluster_frame.loc[left_index, "composer_name"],
                        "cluster_id": int(cluster_id),
                        "source_segment_id": cluster_frame.loc[left_index, "segment_id"],
                        "repeated_segment_id": cluster_frame.loc[right_index, "segment_id"],
                        "lag_segments": lag_in_segments,
                        "lag_seconds": lag_in_seconds,
                    }
                )

    summary = {
        "piece_id": piece_frame.loc[0, "piece_id"],
        "period": piece_frame.loc[0, "period"],
        "composer_name": piece_frame.loc[0, "composer_name"],
        "canonical_composer": piece_frame.loc[0, "canonical_composer"],
        "split": piece_frame.loc[0, "split"],
        "n_segments": int(len(piece_frame)),
        "n_unique_clusters": int(cluster_counts.shape[0]),
        "recurrent_segment_fraction": recurrent_segment_fraction,
        "recurrence_pair_count": recurrence_pair_count,
        "recurrence_density": recurrence_density,
        "dominant_cluster_share": dominant_cluster_share,
        "cluster_entropy": _entropy_from_counts(cluster_counts),
        "adjacent_same_cluster_rate": adjacent_same_cluster_rate,
        "mean_pair_lag_segments": float(np.mean(lag_segments)) if lag_segments else 0.0,
        "median_pair_lag_segments": float(np.median(lag_segments)) if lag_segments else 0.0,
        "mean_pair_lag_seconds": float(np.mean(lag_seconds)) if lag_seconds else 0.0,
        "median_pair_lag_seconds": float(np.median(lag_seconds)) if lag_seconds else 0.0,
        "mean_return_lag_segments": float(np.mean(return_lag_segments)) if return_lag_segments else 0.0,
        "mean_return_lag_seconds": float(np.mean(return_lag_seconds)) if return_lag_seconds else 0.0,
    }
    return summary, recurrence_rows


def _aggregate_entity(piece_summary: pd.DataFrame, group_column: str) -> pd.DataFrame:
    rows = []
    for entity, entity_frame in piece_summary.groupby(group_column):
        rows.append(
            {
                group_column: entity,
                "piece_count": int(len(entity_frame)),
                "segment_count": int(entity_frame["n_segments"].sum()),
                "mean_recurrent_segment_fraction": float(entity_frame["recurrent_segment_fraction"].mean()),
                "mean_recurrence_density": float(entity_frame["recurrence_density"].mean()),
                "mean_dominant_cluster_share": float(entity_frame["dominant_cluster_share"].mean()),
                "mean_cluster_entropy": float(entity_frame["cluster_entropy"].mean()),
                "mean_adjacent_same_cluster_rate": float(entity_frame["adjacent_same_cluster_rate"].mean()),
                "mean_return_lag_seconds": float(entity_frame["mean_return_lag_seconds"].mean()),
                "median_return_lag_seconds": float(entity_frame["mean_return_lag_seconds"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values(group_column).reset_index(drop=True)


def _pairwise_overlap(cluster_frame: pd.DataFrame, group_column: str, cluster_labels: list[int]) -> pd.DataFrame:
    distributions = {
        entity: _distribution(frame["cluster_id"], cluster_labels)
        for entity, frame in cluster_frame.groupby(group_column)
    }
    cluster_sets = {
        entity: set(frame["cluster_id"].astype(int).tolist())
        for entity, frame in cluster_frame.groupby(group_column)
    }

    rows = []
    entities = sorted(distributions)
    for left in entities:
        for right in entities:
            left_dist = distributions[left]
            right_dist = distributions[right]
            union = cluster_sets[left] | cluster_sets[right]
            intersection = cluster_sets[left] & cluster_sets[right]
            rows.append(
                {
                    f"{group_column}_left": left,
                    f"{group_column}_right": right,
                    "distribution_cosine": _cosine_similarity(left_dist, right_dist),
                    "distribution_js_divergence": _js_divergence(left_dist, right_dist),
                    "cluster_set_jaccard": (
                        float(len(intersection) / len(union)) if union else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def _nearest_neighbor_summary(
    nearest_neighbors_csv: str | Path,
    cluster_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nearest = pd.read_csv(nearest_neighbors_csv).rename(
        columns={"segment_id": "source_segment_id"}
    )
    metadata_columns = [
        "segment_id",
        "piece_id",
        "period",
        "composer_name",
        "canonical_composer",
        "cluster_id",
    ]
    metadata = cluster_frame[metadata_columns].copy()
    metadata = metadata.rename(
        columns={
            "segment_id": "source_segment_id",
            "piece_id": "source_piece_id",
            "period": "source_period",
            "composer_name": "source_composer_name",
            "canonical_composer": "source_canonical_composer",
            "cluster_id": "source_cluster_id",
        }
    )
    merged = nearest.merge(metadata, on="source_segment_id", how="left")
    target_meta = cluster_frame[metadata_columns].copy().rename(
        columns={
            "segment_id": "nearest_segment_id",
            "piece_id": "neighbor_piece_id",
            "period": "neighbor_period",
            "composer_name": "neighbor_composer_name",
            "canonical_composer": "neighbor_canonical_composer",
            "cluster_id": "neighbor_cluster_id",
        }
    )
    merged = merged.merge(target_meta, on="nearest_segment_id", how="left")
    merged["same_period"] = merged["source_period"] == merged["neighbor_period"]
    merged["same_composer"] = (
        merged["source_canonical_composer"] == merged["neighbor_canonical_composer"]
    )
    merged["cross_period"] = ~merged["same_period"]
    merged["cross_composer"] = ~merged["same_composer"]

    rows = []
    for group_column in ["source_period", "source_canonical_composer"]:
        for entity, frame in merged.groupby(group_column):
            rows.append(
                {
                    "group_type": group_column.replace("source_", ""),
                    "entity": entity,
                    "n_segments": int(len(frame)),
                    "mean_nearest_similarity": float(frame["nearest_similarity"].mean()),
                    "same_period_rate": float(frame["same_period"].mean()),
                    "same_composer_rate": float(frame["same_composer"].mean()),
                    "cross_period_rate": float(frame["cross_period"].mean()),
                    "cross_composer_rate": float(frame["cross_composer"].mean()),
                }
            )
    return merged, pd.DataFrame(rows)


def _plot_entity_bars(summary_frame: pd.DataFrame, label_column: str, output_path: Path, title: str) -> None:
    if summary_frame.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ordered = summary_frame.sort_values(label_column)
    axes[0].bar(ordered[label_column], ordered["mean_recurrent_segment_fraction"])
    axes[0].set_title("Recurrent Segment Fraction")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(ordered[label_column], ordered["mean_return_lag_seconds"])
    axes[1].set_title("Mean Return Lag (s)")
    axes[1].tick_params(axis="x", rotation=30)
    figure.suptitle(title)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def _plot_cluster_usage(cluster_frame: pd.DataFrame, output_path: Path) -> None:
    if cluster_frame.empty:
        return
    distribution = (
        cluster_frame.groupby(["period", "cluster_id"]).size().unstack(fill_value=0)
    )
    normalized = distribution.div(distribution.sum(axis=1), axis=0)
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    bottom = np.zeros(len(normalized))
    for cluster_id in normalized.columns:
        values = normalized[cluster_id].to_numpy(dtype=float)
        axis.bar(normalized.index, values, bottom=bottom, label=f"cluster {cluster_id}")
        bottom += values
    axis.set_title("Motif Cluster Usage by Period")
    axis.legend(ncol=3, fontsize=8)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def analyze_motif_recurrence(
    motif_clusters_csv: str | Path,
    nearest_neighbors_csv: str | Path,
    output_dir: str | Path,
) -> dict[str, str | int | float]:
    motif_clusters_csv = Path(motif_clusters_csv)
    nearest_neighbors_csv = Path(nearest_neighbors_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_frame = pd.read_csv(motif_clusters_csv)
    piece_rows = []
    recurrence_rows: list[dict[str, str | int | float]] = []
    for _, piece_frame in cluster_frame.groupby("piece_id"):
        piece_summary, piece_recurrence = _summarize_piece(piece_frame)
        piece_rows.append(piece_summary)
        recurrence_rows.extend(piece_recurrence)

    piece_summary_frame = pd.DataFrame(piece_rows).sort_values("piece_id").reset_index(drop=True)
    recurrence_frame = pd.DataFrame(recurrence_rows)
    composer_summary = _aggregate_entity(piece_summary_frame, "canonical_composer")
    period_summary = _aggregate_entity(piece_summary_frame, "period")

    cluster_labels = sorted(cluster_frame["cluster_id"].astype(int).unique().tolist())
    composer_overlap = _pairwise_overlap(cluster_frame, "canonical_composer", cluster_labels)
    period_overlap = _pairwise_overlap(cluster_frame, "period", cluster_labels)
    nearest_detail, nearest_summary = _nearest_neighbor_summary(
        nearest_neighbors_csv=nearest_neighbors_csv,
        cluster_frame=cluster_frame,
    )

    piece_summary_frame.to_csv(output_dir / "piece_recurrence_summary.csv", index=False)
    recurrence_frame.to_csv(output_dir / "recurrence_instances.csv", index=False)
    composer_summary.to_csv(output_dir / "composer_recurrence_summary.csv", index=False)
    period_summary.to_csv(output_dir / "period_recurrence_summary.csv", index=False)
    composer_overlap.to_csv(output_dir / "composer_pair_overlap.csv", index=False)
    period_overlap.to_csv(output_dir / "period_pair_overlap.csv", index=False)
    nearest_detail.to_csv(output_dir / "nearest_neighbor_detail.csv", index=False)
    nearest_summary.to_csv(output_dir / "nearest_neighbor_entity_summary.csv", index=False)

    _plot_entity_bars(
        period_summary,
        "period",
        output_dir / "recurrence_by_period.png",
        "Motif Recurrence by Period",
    )
    _plot_entity_bars(
        composer_summary,
        "canonical_composer",
        output_dir / "recurrence_by_composer.png",
        "Motif Recurrence by Composer",
    )
    _plot_cluster_usage(cluster_frame, output_dir / "cluster_usage_by_period.png")

    summary_payload = {
        "piece_count": int(piece_summary_frame["piece_id"].nunique()),
        "composer_count": int(piece_summary_frame["canonical_composer"].nunique()),
        "period_count": int(piece_summary_frame["period"].nunique()),
        "total_recurrence_pairs": int(len(recurrence_frame)),
        "global_mean_recurrent_segment_fraction": float(piece_summary_frame["recurrent_segment_fraction"].mean()),
        "global_mean_return_lag_seconds": float(piece_summary_frame["mean_return_lag_seconds"].mean()),
        "periods": {
            row.period: {
                "mean_recurrent_segment_fraction": float(row.mean_recurrent_segment_fraction),
                "mean_return_lag_seconds": float(row.mean_return_lag_seconds),
            }
            for row in period_summary.itertuples(index=False)
        },
        "composers": {
            row.canonical_composer: {
                "mean_recurrent_segment_fraction": float(row.mean_recurrent_segment_fraction),
                "mean_return_lag_seconds": float(row.mean_return_lag_seconds),
            }
            for row in composer_summary.itertuples(index=False)
        },
    }
    (output_dir / "motif_recurrence_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    return {
        "output_dir": str(output_dir),
        "piece_count": int(piece_summary_frame["piece_id"].nunique()),
        "recurrence_pairs": int(len(recurrence_frame)),
        "composer_count": int(piece_summary_frame["canonical_composer"].nunique()),
        "period_count": int(piece_summary_frame["period"].nunique()),
    }

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from .next_window_model import assign_piece_splits, numeric_feature_columns, set_seed


METADATA_COLUMNS = {
    "piece_id",
    "period",
    "split",
    "composer_name",
    "canonical_composer",
    "segment_id",
    "level",
    "family",
    "window_start",
    "window_end",
    "start_seconds",
    "end_seconds",
    "n_windows",
}


@dataclass
class RawSegment:
    segment_id: str
    piece_id: str
    period: str
    split: str
    composer_name: str
    canonical_composer: str
    level: str
    family: str
    window_start: int
    window_end: int
    start_seconds: float
    end_seconds: float
    frame: pd.DataFrame


@dataclass
class SequenceStandardizer:
    mean: np.ndarray
    std: np.ndarray
    columns: list[str]

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


def _boundary_starts(
    segmentation_payload: dict,
    n_windows: int,
    preferred_method: str = "pelt",
) -> list[int]:
    boundaries = segmentation_payload.get("boundaries", {})
    starts = boundaries.get(preferred_method) or boundaries.get("novelty_peaks") or [0, max(0, n_windows - 1)]
    cleaned = sorted({int(boundary) for boundary in starts if 0 <= int(boundary) < n_windows})
    if 0 not in cleaned:
        cleaned.insert(0, 0)
    if not cleaned:
        cleaned = [0]
    return cleaned


def _starts_to_intervals(starts: list[int], n_windows: int) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    cleaned = sorted({int(boundary) for boundary in starts if 0 <= boundary < n_windows})
    if not cleaned:
        cleaned = [0]
    if cleaned[0] != 0:
        cleaned = [0, *cleaned]
    for index, start in enumerate(cleaned):
        end = cleaned[index + 1] if index + 1 < len(cleaned) else n_windows
        if end <= start:
            continue
        intervals.append((start, end))
    return intervals


def _segment_records_from_frame(
    frame: pd.DataFrame,
    starts: list[int],
    *,
    piece_id: str,
    period: str,
    split: str,
    composer_name: str,
    canonical_composer: str,
    level: str,
    family: str = "",
) -> list[RawSegment]:
    frame = frame.sort_values("window_index").reset_index(drop=True)
    intervals = _starts_to_intervals(starts, len(frame))
    records: list[RawSegment] = []
    for segment_index, (window_start, window_end) in enumerate(intervals):
        segment_frame = frame.iloc[window_start:window_end].reset_index(drop=True)
        if segment_frame.empty:
            continue
        segment_suffix = family.lower().replace("/", "_").replace(" ", "_") if family else level
        records.append(
            RawSegment(
                segment_id=f"{piece_id}::{segment_suffix}::{segment_index:03d}",
                piece_id=piece_id,
                period=period,
                split=split,
                composer_name=composer_name,
                canonical_composer=canonical_composer,
                level=level,
                family=family,
                window_start=int(window_start),
                window_end=int(window_end - 1),
                start_seconds=float(segment_frame["start_seconds"].iloc[0]),
                end_seconds=float(segment_frame["end_seconds"].iloc[-1]),
                frame=segment_frame,
            )
        )
    return records


def _load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_segment_corpus(
    graph_index_csv: str | Path,
    include_family_level: bool = True,
    boundary_method: str = "pelt",
) -> tuple[list[RawSegment], list[str], pd.DataFrame]:
    split_index = assign_piece_splits(pd.read_csv(graph_index_csv))
    segments: list[RawSegment] = []
    feature_union: set[str] = set()

    for row in split_index.itertuples(index=False):
        window_frame = pd.read_csv(row.window_features_csv)
        for column in window_frame.columns:
            if pd.api.types.is_numeric_dtype(window_frame[column]):
                window_frame[column] = window_frame[column].fillna(0.0)
        segmentation_payload = _load_json(row.segmentation_json)
        starts = _boundary_starts(segmentation_payload, len(window_frame), preferred_method=boundary_method)
        piece_segments = _segment_records_from_frame(
            window_frame,
            starts,
            piece_id=row.piece_id,
            period=row.period,
            split=row.split,
            composer_name=row.composer_name,
            canonical_composer=row.canonical_composer,
            level="ensemble",
        )
        segments.extend(piece_segments)
        feature_union.update(numeric_feature_columns(window_frame))

        if include_family_level and hasattr(row, "family_window_features_csv") and hasattr(row, "boundaries_by_family_json"):
            family_features_path = Path(row.family_window_features_csv)
            family_boundaries_path = Path(row.boundaries_by_family_json)
            if family_features_path.exists() and family_boundaries_path.exists():
                family_frame = pd.read_csv(family_features_path)
                if "family" not in family_frame.columns or family_frame["family"].nunique(dropna=True) <= 1:
                    continue
                family_boundaries = _load_json(family_boundaries_path).get("families", {})
                for family, family_rows in family_frame.groupby("family"):
                    family_rows = family_rows.reset_index(drop=True)
                    boundary_payload = family_boundaries.get(family, {})
                    starts = _boundary_starts(
                        boundary_payload,
                        len(family_rows),
                        preferred_method=boundary_method,
                    )
                    segments.extend(
                        _segment_records_from_frame(
                            family_rows,
                            starts,
                            piece_id=row.piece_id,
                            period=row.period,
                            split=row.split,
                            composer_name=row.composer_name,
                            canonical_composer=row.canonical_composer,
                            level="family",
                            family=family,
                        )
                    )
                    feature_union.update(numeric_feature_columns(family_rows))

    feature_columns = sorted(feature_union)
    catalog_rows = []
    for segment in segments:
        catalog_rows.append(
            {
                "segment_id": segment.segment_id,
                "piece_id": segment.piece_id,
                "period": segment.period,
                "split": segment.split,
                "composer_name": segment.composer_name,
                "canonical_composer": segment.canonical_composer,
                "level": segment.level,
                "family": segment.family,
                "window_start": segment.window_start,
                "window_end": segment.window_end,
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                "n_windows": int(len(segment.frame)),
            }
        )
    return segments, feature_columns, pd.DataFrame(catalog_rows)


def _align_segment(segment: RawSegment, feature_columns: list[str]) -> np.ndarray:
    frame = segment.frame.copy()
    for column in feature_columns:
        if column not in frame.columns:
            frame[column] = 0.0
    aligned = frame[feature_columns].to_numpy(dtype=float)
    return aligned


def fit_sequence_standardizer(segments: Iterable[RawSegment], feature_columns: list[str]) -> SequenceStandardizer:
    stacked = np.vstack([_align_segment(segment, feature_columns) for segment in segments])
    stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std == 0] = 1.0
    return SequenceStandardizer(mean=mean, std=std, columns=feature_columns)


class SegmentContrastiveDataset(Dataset):
    def __init__(
        self,
        sequences: list[np.ndarray],
        metadata: list[dict[str, str | int | float]],
        feature_columns: list[str],
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.sequences = sequences
        self.metadata = metadata
        self.feature_columns = feature_columns
        self.augment = augment
        self.seed = seed
        self.feature_lookup = {column: index for index, column in enumerate(feature_columns)}

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, dict[str, str | int | float]]:
        sequence = self.sequences[index]
        if not self.augment:
            return sequence, sequence, self.metadata[index]
        rng = np.random.default_rng(self.seed + index)
        view1 = _augment_sequence(sequence, self.feature_lookup, rng)
        view2 = _augment_sequence(sequence, self.feature_lookup, rng)
        return view1, view2, self.metadata[index]


def _augment_sequence(
    sequence: np.ndarray,
    feature_lookup: dict[str, int],
    rng: np.random.Generator,
) -> np.ndarray:
    augmented = sequence.copy()
    length = len(augmented)
    if length > 3 and rng.random() < 0.8:
        crop = int(max(2, round(length * rng.uniform(0.75, 1.0))))
        start = int(rng.integers(0, max(1, length - crop + 1)))
        augmented = augmented[start:start + crop]

    noise = rng.normal(0.0, 0.04, size=augmented.shape)
    augmented = augmented + noise

    if rng.random() < 0.5:
        dropout_mask = rng.random(size=augmented.shape) < 0.06
        augmented = np.where(dropout_mask, 0.0, augmented)

    for feature_name, low, high in [
        ("mean_pitch", -0.25, 0.25),
        ("pitch_range", -0.15, 0.15),
        ("mean_velocity", -0.20, 0.20),
        ("active_notes", -0.20, 0.20),
        ("graph_density", -0.10, 0.10),
    ]:
        if feature_name in feature_lookup and rng.random() < 0.7:
            augmented[:, feature_lookup[feature_name]] += rng.uniform(low, high)

    return augmented.astype(np.float32, copy=False)


def _contrastive_collate(
    batch: list[tuple[np.ndarray, np.ndarray, dict[str, str | int | float]]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, str | int | float]]]:
    view1, view2, metadata = zip(*batch)
    lengths1 = torch.tensor([len(item) for item in view1], dtype=torch.long)
    lengths2 = torch.tensor([len(item) for item in view2], dtype=torch.long)
    max_len1 = int(lengths1.max().item())
    max_len2 = int(lengths2.max().item())
    feature_dim = view1[0].shape[1]
    padded1 = torch.zeros((len(batch), max_len1, feature_dim), dtype=torch.float32)
    padded2 = torch.zeros((len(batch), max_len2, feature_dim), dtype=torch.float32)
    for index, (left, right) in enumerate(zip(view1, view2)):
        padded1[index, : len(left)] = torch.from_numpy(left)
        padded2[index, : len(right)] = torch.from_numpy(right)
    return padded1, lengths1, padded2, lengths2, list(metadata)


class SegmentEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 96, embedding_size: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.embedding_head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, embedding_size),
        )
        self.projection_head = nn.Sequential(
            nn.LayerNorm(embedding_size),
            nn.Linear(embedding_size, embedding_size),
            nn.ReLU(),
            nn.Linear(embedding_size, embedding_size),
        )

    def encode(self, sequence_batch: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            sequence_batch,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, hidden = self.gru(packed)
        unpacked, _ = pad_packed_sequence(packed_output, batch_first=True)
        hidden_forward = hidden[-2]
        hidden_backward = hidden[-1]
        combined = torch.cat([hidden_forward, hidden_backward], dim=1)
        embedding = self.embedding_head(combined)
        return nn.functional.normalize(embedding, dim=1)

    def project(self, embedding: torch.Tensor) -> torch.Tensor:
        projected = self.projection_head(embedding)
        return nn.functional.normalize(projected, dim=1)

    def forward(self, sequence_batch: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(sequence_batch, lengths)
        projection = self.project(embedding)
        return embedding, projection


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    similarity = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    similarity = similarity.masked_fill(mask, -1e9)

    positives = torch.cat(
        [
            torch.diag(similarity, batch_size),
            torch.diag(similarity, -batch_size),
        ]
    )
    logits = similarity
    labels = torch.arange(2 * batch_size, device=z.device)
    labels = (labels + batch_size) % (2 * batch_size)
    loss = nn.functional.cross_entropy(logits, labels)
    return loss


def _encode_dataset(
    model: SegmentEncoder,
    sequences: list[np.ndarray],
    metadata: list[dict[str, str | int | float]],
    batch_size: int = 32,
    device: torch.device | None = None,
) -> tuple[np.ndarray, list[dict[str, str | int | float]]]:
    if device is None:
        device = torch.device("cpu")
    dataset = SegmentContrastiveDataset(
        sequences=sequences,
        metadata=metadata,
        feature_columns=[],
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_contrastive_collate)
    all_embeddings = []
    all_metadata: list[dict[str, str | int | float]] = []
    model.eval()
    with torch.no_grad():
        for padded, lengths, _, _, batch_meta in loader:
            padded = padded.to(device)
            lengths = lengths.to(device)
            embeddings = model.encode(padded, lengths).cpu().numpy()
            all_embeddings.append(embeddings)
            all_metadata.extend(batch_meta)
    if not all_embeddings:
        return np.empty((0, 0)), []
    return np.vstack(all_embeddings), all_metadata


def _retrieval_accuracy(
    model: SegmentEncoder,
    sequences: list[np.ndarray],
    metadata: list[dict[str, str | int | float]],
    feature_columns: list[str],
    device: torch.device,
    seed: int = 42,
) -> dict[str, float]:
    if not sequences:
        return {"top1_accuracy": float("nan"), "n_segments": 0.0}

    feature_lookup = {column: index for index, column in enumerate(feature_columns)}
    rng = np.random.default_rng(seed)
    view1 = [_augment_sequence(sequence, feature_lookup, rng) for sequence in sequences]
    view2 = [_augment_sequence(sequence, feature_lookup, rng) for sequence in sequences]

    emb1, _ = _encode_dataset(
        model,
        view1,
        metadata,
        device=device,
    )
    emb2, _ = _encode_dataset(
        model,
        view2,
        metadata,
        device=device,
    )
    similarity = emb1 @ emb2.T
    predictions = similarity.argmax(axis=1)
    labels = np.arange(len(sequences))
    return {
        "top1_accuracy": float(np.mean(predictions == labels)),
        "n_segments": float(len(sequences)),
    }


def _pca_projection(embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
    safe_embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    centered = safe_embeddings - safe_embeddings.mean(axis=0, keepdims=True)
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:n_components].T
        return centered @ components
    except np.linalg.LinAlgError:
        return np.zeros((len(safe_embeddings), n_components), dtype=float)


def _kmeans(embeddings: np.ndarray, n_clusters: int, seed: int = 42, iterations: int = 50) -> tuple[np.ndarray, np.ndarray]:
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(seed)
    n_samples = len(embeddings)
    if n_samples == 0:
        return np.empty((0, 0)), np.empty((0,), dtype=int)
    chosen = rng.choice(n_samples, size=n_clusters, replace=False)
    centroids = embeddings[chosen].copy()
    labels = np.zeros(n_samples, dtype=int)
    for _ in range(iterations):
        distances = np.linalg.norm(embeddings[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster_id in range(n_clusters):
            members = embeddings[labels == cluster_id]
            if len(members) == 0:
                centroids[cluster_id] = embeddings[int(rng.integers(0, n_samples))]
            else:
                centroids[cluster_id] = members.mean(axis=0)
    return centroids, labels


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _save_timeline_plots(assignment_frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for piece_id, piece_frame in assignment_frame.groupby("piece_id"):
        piece_frame = piece_frame.sort_values(["start_seconds", "level", "family"]).reset_index(drop=True)
        figure, axis = plt.subplots(figsize=(12, 3), constrained_layout=True)
        y_positions = np.arange(len(piece_frame))
        scatter = axis.scatter(
            piece_frame["start_seconds"],
            y_positions,
            c=piece_frame["cluster_id"],
            cmap="tab20",
            s=50,
        )
        axis.set_title(piece_id)
        axis.set_xlabel("Segment Start (s)")
        axis.set_ylabel("Segments")
        figure.colorbar(scatter, ax=axis, label="Motif Cluster")
        figure.savefig(output_dir / f"{piece_id}.png", dpi=200)
        plt.close(figure)
        piece_frame.to_csv(output_dir / f"{piece_id}.csv", index=False)


def train_segment_embedding_model(
    graph_index_csv: str | Path,
    output_dir: str | Path,
    *,
    include_family_level: bool = True,
    boundary_method: str = "pelt",
    epochs: int = 30,
    batch_size: int = 16,
    hidden_size: int = 96,
    embedding_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict[str, str | int | float]:
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_segments, feature_columns, catalog_frame = build_segment_corpus(
        graph_index_csv=graph_index_csv,
        include_family_level=include_family_level,
        boundary_method=boundary_method,
    )
    if catalog_frame.empty:
        raise ValueError("No segments were created from the graph dataset.")

    raw_segments_by_id = {segment.segment_id: segment for segment in raw_segments}
    train_ids = set(catalog_frame.loc[catalog_frame["split"] == "train_in_domain", "segment_id"])
    train_segments = [raw_segments_by_id[segment_id] for segment_id in train_ids]
    standardizer = fit_sequence_standardizer(train_segments, feature_columns)

    sequences: list[np.ndarray] = []
    metadata: list[dict[str, str | int | float]] = []
    for segment in raw_segments:
        aligned = _align_segment(segment, feature_columns)
        standardized = np.nan_to_num(
            standardizer.transform(aligned),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        sequences.append(standardized)
        metadata.append(
            {
                "segment_id": segment.segment_id,
                "piece_id": segment.piece_id,
                "period": segment.period,
                "split": segment.split,
                "composer_name": segment.composer_name,
                "canonical_composer": segment.canonical_composer,
                "level": segment.level,
                "family": segment.family,
                "window_start": segment.window_start,
                "window_end": segment.window_end,
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                "n_windows": int(len(segment.frame)),
            }
        )

    split_to_indices: dict[str, list[int]] = {}
    for index, meta in enumerate(metadata):
        split_to_indices.setdefault(str(meta["split"]), []).append(index)

    train_indices = split_to_indices.get("train_in_domain", [])
    val_indices = split_to_indices.get("val_in_domain", [])
    transfer_indices = [index for split, indices in split_to_indices.items() if split.startswith("transfer_") for index in indices]

    train_dataset = SegmentContrastiveDataset(
        sequences=[sequences[index] for index in train_indices],
        metadata=[metadata[index] for index in train_indices],
        feature_columns=feature_columns,
        augment=True,
        seed=seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_contrastive_collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegmentEncoder(
        input_size=len(feature_columns),
        hidden_size=hidden_size,
        embedding_size=embedding_size,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history_rows = []
    best_val_accuracy = float("-inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for left, left_lengths, right, right_lengths, _ in train_loader:
            left = left.to(device)
            left_lengths = left_lengths.to(device)
            right = right.to(device)
            right_lengths = right_lengths.to(device)
            _, proj_left = model(left, left_lengths)
            _, proj_right = model(right, right_lengths)
            loss = nt_xent_loss(proj_left, proj_right)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * left.size(0)
            seen += left.size(0)

        val_metrics = _retrieval_accuracy(
            model,
            [sequences[index] for index in val_indices],
            [metadata[index] for index in val_indices],
            feature_columns,
            device,
            seed=seed + epoch,
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_top1_accuracy": val_metrics["top1_accuracy"],
        }
        history_rows.append(epoch_row)
        if val_metrics["top1_accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["top1_accuracy"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    history_frame = pd.DataFrame(history_rows)
    history_frame.to_csv(output_dir / "training_history.csv", index=False)
    figure, axis = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axis[0].plot(history_frame["epoch"], history_frame["train_loss"])
    axis[0].set_title("Contrastive Train Loss")
    axis[1].plot(history_frame["epoch"], history_frame["val_top1_accuracy"])
    axis[1].set_title("Validation Retrieval Top-1")
    figure.savefig(output_dir / "training_curves.png", dpi=200)
    plt.close(figure)

    embeddings, metadata_out = _encode_dataset(
        model,
        sequences=sequences,
        metadata=metadata,
        device=device,
    )
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    projection = _pca_projection(embeddings, n_components=2)
    projection_frame = pd.DataFrame(metadata_out)
    projection_frame["pca_x"] = projection[:, 0]
    projection_frame["pca_y"] = projection[:, 1]
    projection_frame.to_csv(output_dir / "embedding_projection.csv", index=False)

    proj_figure, proj_axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for split_name, split_frame in projection_frame.groupby("split"):
        proj_axis.scatter(split_frame["pca_x"], split_frame["pca_y"], label=split_name, s=24, alpha=0.75)
    proj_axis.set_title("Segment Embedding PCA")
    proj_axis.legend()
    proj_figure.savefig(output_dir / "embedding_projection.png", dpi=220)
    plt.close(proj_figure)

    embedding_frame = pd.DataFrame(metadata_out)
    for dim in range(embeddings.shape[1]):
        embedding_frame[f"embedding_{dim:02d}"] = embeddings[:, dim]
    embedding_frame.to_csv(output_dir / "segment_embeddings.csv", index=False)

    train_mask = embedding_frame["split"] == "train_in_domain"
    train_embeddings = embeddings[train_mask.to_numpy()]
    n_clusters = max(3, min(8, int(round(np.sqrt(max(len(train_embeddings), 1))))))
    centroids, train_labels = _kmeans(train_embeddings, n_clusters=n_clusters, seed=seed)
    all_distances = np.linalg.norm(embeddings[:, None, :] - centroids[None, :, :], axis=2)
    cluster_ids = all_distances.argmin(axis=1)
    cluster_distance = all_distances.min(axis=1)

    assignment_frame = embedding_frame.copy()
    assignment_frame["cluster_id"] = cluster_ids
    assignment_frame["distance_to_cluster"] = cluster_distance
    assignment_frame.to_csv(output_dir / "motif_clusters.csv", index=False)
    (output_dir / "motif_clusters.json").write_text(
        json.dumps(
            {
                row.segment_id: int(row.cluster_id)
                for row in assignment_frame.itertuples(index=False)
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    similarity = embeddings @ embeddings.T
    np.fill_diagonal(similarity, -np.inf)
    nearest_indices = similarity.argmax(axis=1)
    nearest_rows = []
    for row_index, nearest_index in enumerate(nearest_indices):
        nearest_rows.append(
            {
                "segment_id": assignment_frame.iloc[row_index]["segment_id"],
                "nearest_segment_id": assignment_frame.iloc[nearest_index]["segment_id"],
                "nearest_similarity": float(similarity[row_index, nearest_index]),
                "same_piece": bool(
                    assignment_frame.iloc[row_index]["piece_id"]
                    == assignment_frame.iloc[nearest_index]["piece_id"]
                ),
                "same_cluster": bool(
                    assignment_frame.iloc[row_index]["cluster_id"]
                    == assignment_frame.iloc[nearest_index]["cluster_id"]
                ),
            }
        )
    pd.DataFrame(nearest_rows).to_csv(output_dir / "nearest_neighbors.csv", index=False)

    metrics_payload = {}
    for split_name, indices in split_to_indices.items():
        metrics_payload[split_name] = _retrieval_accuracy(
            model,
            [sequences[index] for index in indices],
            [metadata[index] for index in indices],
            feature_columns,
            device,
            seed=seed + len(indices),
        )
    (output_dir / "motif_retrieval_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    train_distribution = (
        assignment_frame.loc[assignment_frame["split"] == "train_in_domain", "cluster_id"]
        .value_counts(normalize=True)
        .reindex(range(n_clusters), fill_value=0.0)
        .to_numpy(dtype=float)
    )
    comparison_payload = {}
    for split_name, split_frame in assignment_frame.groupby("split"):
        distribution = (
            split_frame["cluster_id"]
            .value_counts(normalize=True)
            .reindex(range(n_clusters), fill_value=0.0)
            .to_numpy(dtype=float)
        )
        comparison_payload[split_name] = {
            "n_segments": int(len(split_frame)),
            "mean_distance_to_cluster": float(split_frame["distance_to_cluster"].mean()),
            "std_distance_to_cluster": float(split_frame["distance_to_cluster"].std(ddof=0)),
            "cluster_js_divergence_vs_train": float(_js_divergence(distribution, train_distribution)),
            "cluster_distribution": {
                str(cluster_id): float(value)
                for cluster_id, value in enumerate(distribution.tolist())
            },
        }
    (output_dir / "transfer_period_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2),
        encoding="utf-8",
    )

    _save_timeline_plots(assignment_frame, output_dir / "motif_timelines")

    catalog_frame.to_csv(output_dir / "segment_catalog.csv", index=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "standardizer_mean": standardizer.mean.tolist(),
            "standardizer_std": standardizer.std.tolist(),
            "hidden_size": hidden_size,
            "embedding_size": embedding_size,
            "include_family_level": include_family_level,
            "boundary_method": boundary_method,
        },
        output_dir / "segment_encoder.pt",
    )

    return {
        "graph_index_csv": str(graph_index_csv),
        "output_dir": str(output_dir),
        "feature_count": len(feature_columns),
        "segment_count": int(len(catalog_frame)),
        "train_segments": int(len(train_indices)),
        "val_segments": int(len(val_indices)),
        "transfer_segments": int(len(transfer_indices)),
        "n_clusters": int(n_clusters),
        "best_val_top1": float(best_val_accuracy),
    }

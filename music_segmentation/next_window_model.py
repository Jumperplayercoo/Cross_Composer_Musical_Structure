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
from torch.utils.data import DataLoader, Dataset


NUMERIC_EXCLUDE = {
    "window_index",
    "start_seconds",
    "end_seconds",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column not in NUMERIC_EXCLUDE and pd.api.types.is_numeric_dtype(frame[column])
    ]


def assign_piece_splits(index_frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    set_seed(seed)
    frame = index_frame.copy()
    frame["split"] = frame["period_role"]

    train_mask = frame["period_role"] == "train"
    train_pieces = frame.loc[train_mask, "piece_id"].tolist()
    rng = random.Random(seed)
    rng.shuffle(train_pieces)
    val_count = max(1, int(round(0.2 * len(train_pieces)))) if train_pieces else 0
    val_pieces = set(train_pieces[:val_count])
    frame.loc[train_mask, "split"] = frame.loc[train_mask, "piece_id"].apply(
        lambda piece_id: "val_in_domain" if piece_id in val_pieces else "train_in_domain"
    )
    frame.loc[frame["period_role"] == "transfer_test", "split"] = frame.loc[
        frame["period_role"] == "transfer_test", "period"
    ].apply(lambda period: f"transfer_{period}")
    return frame


class WindowSequenceDataset(Dataset):
    def __init__(
        self,
        sequences: list[np.ndarray],
        targets: list[np.ndarray],
        metadata: list[dict[str, str | int]],
    ) -> None:
        self.sequences = [torch.tensor(item, dtype=torch.float32) for item in sequences]
        self.targets = [torch.tensor(item, dtype=torch.float32) for item in targets]
        self.metadata = metadata

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]:
        return self.sequences[index], self.targets[index], self.metadata[index]


class NextWindowGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(inputs)
        final_hidden = hidden[-1]
        return self.head(final_hidden)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray
    columns: list[str]

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


def fit_standardizer(train_frames: Iterable[pd.DataFrame], columns: list[str]) -> Standardizer:
    stacked = np.vstack([frame[columns].to_numpy(dtype=float) for frame in train_frames])
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std == 0] = 1.0
    return Standardizer(mean=mean, std=std, columns=columns)


def make_sequences(
    frame: pd.DataFrame,
    context_length: int,
    feature_columns: list[str],
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict[str, str | int]]]:
    sequences: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    metadata: list[dict[str, str | int]] = []
    values = frame[feature_columns].to_numpy(dtype=float)
    for index in range(context_length, len(frame)):
        sequences.append(values[index - context_length:index])
        targets.append(values[index])
        metadata.append(
            {
                "piece_id": str(frame.iloc[index]["piece_id"]),
                "period": str(frame.iloc[index]["period"]),
                "split": str(frame.iloc[index]["split"]),
                "target_window_index": int(frame.iloc[index]["window_index"]),
            }
        )
    return sequences, targets, metadata


def load_window_feature_frame(index_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for row in index_frame.itertuples(index=False):
        frame = pd.read_csv(row.window_features_csv)
        frame["piece_id"] = row.piece_id
        frame["period"] = row.period
        frame["split"] = row.split
        frame["composer_name"] = row.composer_name
        frame["canonical_composer"] = row.canonical_composer
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def build_datasets(
    graph_index_frame: pd.DataFrame,
    context_length: int = 4,
) -> tuple[dict[str, WindowSequenceDataset], Standardizer, list[str], pd.DataFrame]:
    split_index = assign_piece_splits(graph_index_frame)
    combined = load_window_feature_frame(split_index)
    for column in combined.columns:
        if pd.api.types.is_numeric_dtype(combined[column]):
            combined[column] = combined[column].fillna(0.0)
        else:
            combined[column] = combined[column].fillna("")
    feature_columns = numeric_feature_columns(combined)

    train_frames = []
    for piece_id in split_index.loc[split_index["split"] == "train_in_domain", "piece_id"]:
        piece_frame = combined[combined["piece_id"] == piece_id].sort_values("window_index").reset_index(drop=True)
        train_frames.append(piece_frame)
    standardizer = fit_standardizer(train_frames, feature_columns)
    combined_scaled = standardizer.transform(combined[feature_columns].to_numpy(dtype=float))
    combined = combined.copy()
    combined[feature_columns] = pd.DataFrame(
        combined_scaled,
        columns=feature_columns,
        index=combined.index,
    )

    datasets: dict[str, WindowSequenceDataset] = {}
    for split_name, split_frame in combined.groupby("split"):
        sequences: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        metadata: list[dict[str, str | int]] = []
        for _, piece_frame in split_frame.groupby("piece_id"):
            piece_frame = piece_frame.sort_values("window_index").reset_index(drop=True)
            seq, tgt, meta = make_sequences(piece_frame, context_length, feature_columns)
            sequences.extend(seq)
            targets.extend(tgt)
            metadata.extend(meta)
        datasets[split_name] = WindowSequenceDataset(sequences, targets, metadata)

    return datasets, standardizer, feature_columns, split_index


def _evaluate_model(
    model: nn.Module,
    dataset: WindowSequenceDataset,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[dict[str, str | int]]]:
    if len(dataset) == 0:
        return {"mse": float("nan"), "mae": float("nan"), "cosine": float("nan")}, np.empty((0, 0)), np.empty((0, 0)), []
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    model.eval()
    predictions = []
    targets = []
    metadata: list[dict[str, str | int]] = []
    with torch.no_grad():
        for inputs, batch_targets, batch_meta in loader:
            inputs = inputs.to(device)
            batch_predictions = model(inputs).cpu().numpy()
            predictions.append(batch_predictions)
            targets.append(batch_targets.numpy())
            if isinstance(batch_meta, dict):
                batch_size = len(next(iter(batch_meta.values())))
                for index in range(batch_size):
                    row = {}
                    for key, value in batch_meta.items():
                        item = value[index]
                        if hasattr(item, "item"):
                            item = item.item()
                        row[key] = item
                    metadata.append(row)
            else:
                metadata.extend(batch_meta)
    prediction_array = np.vstack(predictions)
    target_array = np.vstack(targets)
    mse = float(np.mean((prediction_array - target_array) ** 2))
    mae = float(np.mean(np.abs(prediction_array - target_array)))
    numerators = np.sum(prediction_array * target_array, axis=1)
    denominators = np.linalg.norm(prediction_array, axis=1) * np.linalg.norm(target_array, axis=1)
    cosine = float(np.mean(np.divide(numerators, denominators, out=np.zeros_like(numerators), where=denominators > 0)))
    return {"mse": mse, "mae": mae, "cosine": cosine}, prediction_array, target_array, metadata


def _evaluate_persistence_baseline(dataset: WindowSequenceDataset) -> dict[str, float]:
    if len(dataset) == 0:
        return {"mse": float("nan"), "mae": float("nan"), "cosine": float("nan")}
    predictions = np.vstack([sequence[-1].numpy() for sequence in dataset.sequences])
    targets = np.vstack([target.numpy() for target in dataset.targets])
    mse = float(np.mean((predictions - targets) ** 2))
    mae = float(np.mean(np.abs(predictions - targets)))
    numerators = np.sum(predictions * targets, axis=1)
    denominators = np.linalg.norm(predictions, axis=1) * np.linalg.norm(targets, axis=1)
    cosine = float(np.mean(np.divide(numerators, denominators, out=np.zeros_like(numerators), where=denominators > 0)))
    return {"mse": mse, "mae": mae, "cosine": cosine}


def _plot_training_history(history_frame: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot(history_frame["epoch"], history_frame["train_loss"], label="train")
    axes[0].plot(history_frame["epoch"], history_frame["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history_frame["epoch"], history_frame["val_cosine"], label="val cosine")
    axes[1].set_title("Validation Cosine")
    axes[1].legend()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_piece_forecast(
    feature_columns: list[str],
    standardizer: Standardizer,
    prediction_array: np.ndarray,
    target_array: np.ndarray,
    metadata: list[dict[str, str | int]],
    output_path: Path,
) -> None:
    if len(metadata) == 0:
        return
    feature_lookup = {name: index for index, name in enumerate(feature_columns)}
    tracked = [
        feature for feature in [
            "active_notes",
            "graph_density",
            "family_share::Brass",
            "family_share::Woodwinds",
            "family_share::Percussion",
            "family_share::Strings",
            "family_share::Other",
        ] if feature in feature_lookup
    ]
    if not tracked:
        return

    rows = []
    predictions = standardizer.inverse_transform(prediction_array)
    targets = standardizer.inverse_transform(target_array)
    for meta, predicted, actual in zip(metadata, predictions, targets):
        row = {
            "piece_id": meta["piece_id"],
            "window_index": int(meta["target_window_index"]),
        }
        for feature in tracked:
            idx = feature_lookup[feature]
            row[f"pred::{feature}"] = predicted[idx]
            row[f"actual::{feature}"] = actual[idx]
        rows.append(row)
    frame = pd.DataFrame(rows)
    piece_id = frame["piece_id"].value_counts().index[0]
    piece_frame = frame[frame["piece_id"] == piece_id].sort_values("window_index")

    figure, axes = plt.subplots(len(tracked), 1, figsize=(12, 3 * len(tracked)), constrained_layout=True)
    if len(tracked) == 1:
        axes = [axes]
    for axis, feature in zip(axes, tracked):
        axis.plot(piece_frame["window_index"], piece_frame[f"actual::{feature}"], label="actual")
        axis.plot(piece_frame["window_index"], piece_frame[f"pred::{feature}"], label="predicted")
        axis.set_title(f"{piece_id}: {feature}")
        axis.legend()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def train_next_window_model(
    graph_index_csv: str | Path,
    output_dir: str | Path,
    context_length: int = 4,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    seed: int = 42,
) -> dict[str, str | float | int]:
    set_seed(seed)
    graph_index_csv = Path(graph_index_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_index = pd.read_csv(graph_index_csv)
    datasets, standardizer, feature_columns, split_index = build_datasets(graph_index, context_length=context_length)
    train_dataset = datasets["train_in_domain"]
    val_dataset = datasets["val_in_domain"]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWindowGRU(input_size=len(feature_columns), hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    history = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            predictions = model(inputs)
            loss = loss_fn(predictions, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        train_loss = running_loss / max(len(train_dataset), 1)
        val_metrics, _, _, _ = _evaluate_model(model, val_dataset, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["mse"],
                "val_cosine": val_metrics["cosine"],
            }
        )
        if val_metrics["mse"] < best_val_loss:
            best_val_loss = val_metrics["mse"]
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "training_history.csv", index=False)
    _plot_training_history(history_frame, output_dir / "training_curves.png")

    metrics_payload: dict[str, dict[str, float]] = {}
    prediction_tables = []
    for split_name, dataset in datasets.items():
        model_metrics, predictions, targets, metadata = _evaluate_model(model, dataset, device)
        baseline_metrics = _evaluate_persistence_baseline(dataset)
        metrics_payload[split_name] = {
            **{f"model_{key}": value for key, value in model_metrics.items()},
            **{f"baseline_{key}": value for key, value in baseline_metrics.items()},
            "n_samples": float(len(dataset)),
        }

        if len(metadata) > 0:
            predictions_inv = standardizer.inverse_transform(predictions)
            targets_inv = standardizer.inverse_transform(targets)
            for meta, predicted, actual in zip(metadata, predictions_inv, targets_inv):
                row = {
                    "split": split_name,
                    "piece_id": meta["piece_id"],
                    "period": meta["period"],
                    "target_window_index": meta["target_window_index"],
                }
                for feature in feature_columns[:10]:
                    feature_idx = feature_columns.index(feature)
                    row[f"pred::{feature}"] = float(predicted[feature_idx])
                    row[f"actual::{feature}"] = float(actual[feature_idx])
                prediction_tables.append(row)

            _plot_piece_forecast(
                feature_columns=feature_columns,
                standardizer=standardizer,
                prediction_array=predictions,
                target_array=targets,
                metadata=metadata,
                output_path=output_dir / f"forecast_{split_name}.png",
            )

    predictions_frame = pd.DataFrame(prediction_tables)
    predictions_frame.to_csv(output_dir / "predictions_sample.csv", index=False)

    metrics_path = output_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    split_index.to_csv(output_dir / "piece_splits.csv", index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "standardizer_mean": standardizer.mean.tolist(),
            "standardizer_std": standardizer.std.tolist(),
            "context_length": context_length,
            "hidden_size": hidden_size,
        },
        output_dir / "next_window_model.pt",
    )

    return {
        "graph_index_csv": str(graph_index_csv),
        "output_dir": str(output_dir),
        "device": str(device),
        "feature_count": len(feature_columns),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "epochs": epochs,
        "best_val_loss": best_val_loss,
    }


def load_trained_model(model_path: str | Path) -> tuple[NextWindowGRU, Standardizer, list[str], int]:
    checkpoint = torch.load(model_path, map_location="cpu")
    feature_columns = list(checkpoint["feature_columns"])
    standardizer = Standardizer(
        mean=np.array(checkpoint["standardizer_mean"], dtype=float),
        std=np.array(checkpoint["standardizer_std"], dtype=float),
        columns=feature_columns,
    )
    model = NextWindowGRU(
        input_size=len(feature_columns),
        hidden_size=int(checkpoint["hidden_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, standardizer, feature_columns, int(checkpoint["context_length"])


def predict_piece_continuation(
    model_path: str | Path,
    window_features_csv: str | Path,
    output_dir: str | Path,
    horizon: int = 6,
) -> dict[str, str | int]:
    model, standardizer, feature_columns, context_length = load_trained_model(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(window_features_csv).sort_values("window_index").reset_index(drop=True)
    for column in feature_columns:
        if column not in frame.columns:
            frame[column] = 0.0
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].fillna(0.0)
    transformed = standardizer.transform(frame[feature_columns].to_numpy(dtype=float))
    if len(transformed) <= context_length:
        raise ValueError("Piece is too short for the configured context length.")

    context = transformed[:context_length].copy()
    predictions = []
    for _ in range(horizon):
        input_tensor = torch.tensor(context[-context_length:], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            predicted = model(input_tensor).squeeze(0).numpy()
        predictions.append(predicted)
        context = np.vstack([context, predicted])

    predictions_inv = standardizer.inverse_transform(np.vstack(predictions))
    actual_available = frame[feature_columns].to_numpy(dtype=float)[context_length:context_length + horizon]

    tracked = [
        feature for feature in [
            "active_notes",
            "graph_density",
            "family_share::Brass",
            "family_share::Woodwinds",
            "family_share::Percussion",
            "family_share::Strings",
            "family_share::Other",
        ] if feature in feature_columns
    ]

    rows = []
    for step, prediction in enumerate(predictions_inv, start=1):
        row = {"forecast_step": step}
        for feature in tracked:
            idx = feature_columns.index(feature)
            row[f"pred::{feature}"] = float(prediction[idx])
            if step - 1 < len(actual_available):
                row[f"actual::{feature}"] = float(actual_available[step - 1][idx])
        rows.append(row)
    prediction_frame = pd.DataFrame(rows)
    prediction_frame.to_csv(output_dir / "continuation_predictions.csv", index=False)

    figure, axes = plt.subplots(len(tracked), 1, figsize=(10, 3 * len(tracked)), constrained_layout=True)
    if len(tracked) == 1:
        axes = [axes]
    for axis, feature in zip(axes, tracked):
        axis.plot(prediction_frame["forecast_step"], prediction_frame[f"pred::{feature}"], label="predicted")
        actual_col = f"actual::{feature}"
        if actual_col in prediction_frame:
            axis.plot(prediction_frame["forecast_step"], prediction_frame[actual_col], label="actual")
        axis.set_title(feature)
        axis.legend()
    figure.savefig(output_dir / "continuation_forecast.png", dpi=200)
    plt.close(figure)

    return {
        "output_dir": str(output_dir),
        "forecast_horizon": horizon,
        "context_length": context_length,
        "window_features_csv": str(window_features_csv),
    }

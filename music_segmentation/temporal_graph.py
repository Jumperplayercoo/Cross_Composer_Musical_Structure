from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pretty_midi
from scipy.signal import find_peaks

try:  # pragma: no cover - optional dependency
    import ruptures as rpt
except Exception:  # pragma: no cover - optional dependency
    rpt = None


GM_FAMILIES = {
    range(0, 8): "Piano",
    range(8, 16): "Chromatic Percussion",
    range(16, 24): "Organ",
    range(24, 32): "Guitar",
    range(32, 40): "Bass",
    range(40, 48): "Strings",
    range(48, 56): "Ensemble",
    range(56, 64): "Brass",
    range(64, 72): "Reed",
    range(72, 80): "Pipe",
    range(80, 88): "Synth Lead",
    range(88, 96): "Synth Pad",
    range(96, 104): "Synth Effects",
    range(104, 112): "Ethnic",
    range(112, 120): "Percussive",
    range(120, 128): "Sound Effects",
}

ORCHESTRATION_FAMILIES = {
    "Piano": "Other",
    "Chromatic Percussion": "Percussion",
    "Organ": "Other",
    "Guitar": "Other",
    "Bass": "Strings",
    "Strings": "Strings",
    "Ensemble": "Strings",
    "Brass": "Brass",
    "Reed": "Woodwinds",
    "Pipe": "Woodwinds",
    "Synth Lead": "Other",
    "Synth Pad": "Other",
    "Synth Effects": "Other",
    "Ethnic": "Other",
    "Percussive": "Percussion",
    "Sound Effects": "Other",
    "Drums": "Percussion",
}

CANONICAL_FAMILY_ORDER = [
    "Brass",
    "Woodwinds",
    "Percussion",
    "Strings",
    "Other",
]


@dataclass
class NoteEvent:
    note_id: int
    instrument_index: int
    instrument_name: str
    is_drum: bool
    midi_program: int
    gm_family: str
    orchestration_family: str
    pitch: int
    velocity: int
    start: float
    end: float
    duration: float


def _gm_family(program: int, is_drum: bool) -> str:
    if is_drum:
        return "Drums"
    for program_range, family in GM_FAMILIES.items():
        if program in program_range:
            return family
    return "Other"


def _orchestration_family(gm_family: str) -> str:
    return ORCHESTRATION_FAMILIES.get(gm_family, "Other")


def _safe_name(name: str, fallback: str) -> str:
    cleaned = (name or "").strip()
    return cleaned if cleaned else fallback


def load_note_events(midi_path: str | Path) -> list[NoteEvent]:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[NoteEvent] = []
    for instrument_index, instrument in enumerate(midi.instruments):
        instrument_name = _safe_name(
            instrument.name,
            f"program_{instrument.program}" if not instrument.is_drum else "drums",
        )
        gm_family = _gm_family(instrument.program, instrument.is_drum)
        orchestration_family = _orchestration_family(gm_family)
        notes = sorted(
            instrument.notes,
            key=lambda note: (note.start, note.end, note.pitch, note.velocity),
        )
        for note in notes:
            events.append(
                NoteEvent(
                    note_id=-1,
                    instrument_index=instrument_index,
                    instrument_name=instrument_name,
                    is_drum=bool(instrument.is_drum),
                    midi_program=int(instrument.program),
                    gm_family=gm_family,
                    orchestration_family=orchestration_family,
                    pitch=int(note.pitch),
                    velocity=int(note.velocity),
                    start=float(note.start),
                    end=float(note.end),
                    duration=float(note.end - note.start),
                )
            )

    events.sort(
        key=lambda event: (
            event.start,
            event.instrument_index,
            event.pitch,
            event.end,
            event.velocity,
        )
    )
    for note_id, event in enumerate(events):
        event.note_id = note_id
    return events


def _update_edge(graph: nx.Graph, u: int, v: int, edge_type: str) -> None:
    if graph.has_edge(u, v):
        edge_data = graph[u][v]
        edge_types = set(filter(None, edge_data["edge_types"].split("|")))
        edge_types.add(edge_type)
        edge_data["edge_types"] = "|".join(sorted(edge_types))
        edge_data["weight"] = len(edge_types)
    else:
        graph.add_edge(u, v, edge_types=edge_type, weight=1)


def build_temporal_graph(
    events: list[NoteEvent],
    overlap_threshold: float = 0.2,
    near_onset_seconds: float = 0.03,
) -> nx.Graph:
    graph = nx.Graph()

    for event in events:
        graph.add_node(event.note_id, **asdict(event))

    for index, event in enumerate(events):
        successor_added = False
        for next_index in range(index + 1, len(events)):
            next_event = events[next_index]
            if next_event.start - event.end > near_onset_seconds:
                break

            overlap = min(event.end, next_event.end) - max(event.start, next_event.start)
            min_duration = max(min(event.duration, next_event.duration), 1e-9)
            overlap_ratio = overlap / min_duration
            if overlap > 0 and overlap_ratio >= overlap_threshold:
                _update_edge(graph, event.note_id, next_event.note_id, "simultaneity")

            if abs(event.start - next_event.start) <= near_onset_seconds:
                _update_edge(graph, event.note_id, next_event.note_id, "near_onset")

            if (
                not successor_added
                and event.instrument_index == next_event.instrument_index
                and next_event.start >= event.start
            ):
                _update_edge(graph, event.note_id, next_event.note_id, "succession")
                successor_added = True

    instrument_groups: dict[int, list[NoteEvent]] = {}
    for event in events:
        instrument_groups.setdefault(event.instrument_index, []).append(event)

    for group in instrument_groups.values():
        for left, right in zip(group, group[1:]):
            _update_edge(graph, left.note_id, right.note_id, "succession")

    return graph


def _active_events(events: Iterable[NoteEvent], start: float, end: float) -> list[NoteEvent]:
    return [event for event in events if event.start < end and event.end > start]


def _window_family_columns(active_events: list[NoteEvent]) -> dict[str, float]:
    counts: dict[str, float] = {family: 0.0 for family in CANONICAL_FAMILY_ORDER}
    total = max(len(active_events), 1)
    for event in active_events:
        family = event.orchestration_family
        counts[family] = counts.get(family, 0.0) + 1.0
    return {
        f"family_share::{family}": value / total
        for family, value in counts.items()
    }


def compute_window_features(
    graph: nx.Graph,
    events: list[NoteEvent],
    window_seconds: float = 4.0,
    hop_seconds: float = 2.0,
) -> pd.DataFrame:
    if not events:
        return pd.DataFrame()

    end_time = max(event.end for event in events)
    windows = np.arange(0.0, max(end_time - window_seconds, 0.0) + hop_seconds, hop_seconds)
    rows: list[dict[str, float | int | str]] = []
    for window_index, window_start in enumerate(windows):
        window_end = window_start + window_seconds
        active = _active_events(events, window_start, window_end)
        onset_events = [
            event for event in events if window_start <= event.start < window_end
        ]
        node_ids = [event.note_id for event in active]
        subgraph = graph.subgraph(node_ids)

        edge_type_counts = {"simultaneity": 0, "near_onset": 0, "succession": 0}
        for _, _, edge_data in subgraph.edges(data=True):
            edge_types = set(filter(None, edge_data.get("edge_types", "").split("|")))
            for edge_type in edge_type_counts:
                if edge_type in edge_types:
                    edge_type_counts[edge_type] += 1

        families = sorted({event.orchestration_family for event in active})
        instruments = sorted({event.instrument_name for event in active})
        pitches = [event.pitch for event in active]
        durations = [event.duration for event in active]
        velocities = [event.velocity for event in active]

        row: dict[str, float | int | str] = {
            "window_index": int(window_index),
            "start_seconds": float(window_start),
            "end_seconds": float(window_end),
            "active_notes": int(len(active)),
            "note_onsets": int(len(onset_events)),
            "active_instruments": int(len(instruments)),
            "active_families": int(len(families)),
            "mean_pitch": float(np.mean(pitches)) if pitches else 0.0,
            "pitch_range": float(np.max(pitches) - np.min(pitches)) if pitches else 0.0,
            "mean_duration": float(np.mean(durations)) if durations else 0.0,
            "mean_velocity": float(np.mean(velocities)) if velocities else 0.0,
            "graph_density": float(nx.density(subgraph)) if len(active) > 1 else 0.0,
            "average_degree": (
                float(np.mean([degree for _, degree in subgraph.degree()]))
                if len(active) > 0
                else 0.0
            ),
            "simultaneity_edges": int(edge_type_counts["simultaneity"]),
            "near_onset_edges": int(edge_type_counts["near_onset"]),
            "succession_edges": int(edge_type_counts["succession"]),
            "family_labels": "|".join(families),
            "instrument_labels": "|".join(instruments),
        }
        row.update(_window_family_columns(active))
        rows.append(row)

    frame = pd.DataFrame(rows).fillna(0.0)
    return frame


def compute_family_level_features(
    graph: nx.Graph,
    events: list[NoteEvent],
    window_seconds: float = 4.0,
    hop_seconds: float = 2.0,
) -> dict[str, pd.DataFrame]:
    family_frames: dict[str, pd.DataFrame] = {}
    families = sorted({event.orchestration_family for event in events})
    for family in families:
        family_events = [event for event in events if event.orchestration_family == family]
        if not family_events:
            continue
        family_node_ids = [event.note_id for event in family_events]
        family_graph = graph.subgraph(family_node_ids).copy()
        family_frame = compute_window_features(
            graph=family_graph,
            events=family_events,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        ).copy()
        family_frame.insert(0, "family", family)
        family_frames[family] = family_frame
    return family_frames


def _numeric_feature_matrix(window_features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    excluded = {"window_index", "start_seconds", "end_seconds", "family_labels", "instrument_labels"}
    numeric_columns = [
        column
        for column in window_features.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(window_features[column])
    ]
    matrix = window_features[numeric_columns].to_numpy(dtype=float)
    if len(matrix) == 0:
        return matrix, numeric_columns
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    standardized = (matrix - mean) / std
    return standardized, numeric_columns


def novelty_from_features(feature_matrix: np.ndarray) -> np.ndarray:
    if feature_matrix.shape[0] <= 1:
        return np.array([], dtype=float)
    novelty = np.linalg.norm(feature_matrix[1:] - feature_matrix[:-1], axis=1)
    if np.allclose(novelty.max(), novelty.min()):
        return np.zeros_like(novelty)
    return (novelty - novelty.min()) / (novelty.max() - novelty.min())


def detect_boundaries(
    feature_matrix: np.ndarray,
    method: str = "novelty_peaks",
    peak_prominence: float = 0.25,
    peak_distance: int = 2,
) -> dict[str, list[int]]:
    novelty = novelty_from_features(feature_matrix)
    if len(feature_matrix) == 0:
        return {"windows": [], "novelty_peaks": [], "pelt": []}

    peaks = find_peaks(novelty, prominence=peak_prominence, distance=peak_distance)[0]
    novelty_boundaries = sorted(
        {0, *(int(peak) + 1 for peak in peaks), int(len(feature_matrix) - 1)}
    )

    pelt_boundaries: list[int] = []
    if method == "pelt" and rpt is not None and len(feature_matrix) >= 4:
        min_size = max(2, len(feature_matrix) // 10)
        jump = max(1, min_size // 2)
        algo = rpt.Pelt(model="rbf", min_size=min_size, jump=jump).fit(feature_matrix)
        result = algo.predict(pen=2)
        pelt_boundaries = sorted(
            {0, *(max(0, int(boundary) - 1) for boundary in result if boundary > 0)}
        )

    return {
        "windows": [int(index) for index in range(len(feature_matrix))],
        "novelty_peaks": [int(boundary) for boundary in novelty_boundaries],
        "pelt": [int(boundary) for boundary in pelt_boundaries],
    }


def detect_family_boundaries(
    family_frames: dict[str, pd.DataFrame],
    method: str = "novelty_peaks",
) -> dict[str, dict[str, list[int] | list[float] | list[str]]]:
    payload: dict[str, dict[str, list[int] | list[float] | list[str]]] = {}
    for family, frame in family_frames.items():
        feature_matrix, feature_columns = _numeric_feature_matrix(frame)
        novelty = novelty_from_features(feature_matrix)
        boundaries = detect_boundaries(feature_matrix=feature_matrix, method=method)
        payload[family] = {
            "feature_columns": feature_columns,
            "boundaries": boundaries,
            "novelty": novelty.tolist(),
        }
    return payload


def _plot_trends(
    window_features: pd.DataFrame,
    novelty: np.ndarray,
    boundaries: dict[str, list[int]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    times = window_features["start_seconds"].to_numpy()

    axes[0].plot(times, window_features["active_notes"], label="active notes")
    axes[0].plot(times, window_features["active_families"], label="active families")
    axes[0].set_title("Temporal Graph Activity")
    axes[0].legend()

    family_columns = [
        f"family_share::{family}"
        for family in CANONICAL_FAMILY_ORDER
        if f"family_share::{family}" in window_features.columns
    ]
    for column in family_columns:
        axes[1].plot(times, window_features[column], label=column.split("::", 1)[1])
    axes[1].set_title("Orchestration Family Share")
    if family_columns:
        axes[1].legend(ncol=3, fontsize=8)

    novelty_times = times[1:] if len(times) > 1 else np.array([])
    axes[2].plot(novelty_times, novelty, label="novelty")
    for boundary in boundaries.get("novelty_peaks", []):
        if boundary < len(times):
            axes[2].axvline(times[boundary], color="tab:red", alpha=0.4, linestyle="--")
    for boundary in boundaries.get("pelt", []):
        if boundary < len(times):
            axes[2].axvline(times[boundary], color="tab:green", alpha=0.4, linestyle=":")
    axes[2].set_title("Boundary Candidates")
    axes[2].legend()

    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_family_boundaries(
    family_frames: dict[str, pd.DataFrame],
    family_payload: dict[str, dict[str, list[int] | list[float] | list[str]]],
    output_path: Path,
) -> None:
    if not family_frames:
        return

    families = sorted(family_frames)
    figure, axes = plt.subplots(
        len(families),
        1,
        figsize=(12, max(3 * len(families), 4)),
        constrained_layout=True,
    )
    if len(families) == 1:
        axes = [axes]

    for axis, family in zip(axes, families):
        frame = family_frames[family]
        payload = family_payload[family]
        times = frame["start_seconds"].to_numpy(dtype=float)
        novelty = np.array(payload.get("novelty", []), dtype=float)
        novelty_times = times[1:] if len(times) > 1 else np.array([])
        axis.plot(times, frame["active_notes"], label="active_notes")
        if len(novelty_times) == len(novelty) and len(novelty) > 0:
            axis.plot(novelty_times, novelty, label="novelty")
        for boundary in payload.get("boundaries", {}).get("pelt", []):
            if boundary < len(times):
                axis.axvline(times[boundary], color="tab:green", alpha=0.35, linestyle=":")
        for boundary in payload.get("boundaries", {}).get("novelty_peaks", []):
            if boundary < len(times):
                axis.axvline(times[boundary], color="tab:red", alpha=0.3, linestyle="--")
        axis.set_title(f"Family: {family}")
        axis.legend(loc="upper right", fontsize=8)

    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def build_temporal_graph_artifacts(
    midi_path: str | Path,
    output_dir: str | Path,
    overlap_threshold: float = 0.2,
    near_onset_seconds: float = 0.03,
    window_seconds: float = 4.0,
    hop_seconds: float = 2.0,
    segmentation_method: str = "novelty_peaks",
) -> dict[str, str | int | float]:
    midi_path = Path(midi_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    events = load_note_events(midi_path)
    graph = build_temporal_graph(
        events=events,
        overlap_threshold=overlap_threshold,
        near_onset_seconds=near_onset_seconds,
    )
    window_features = compute_window_features(
        graph=graph,
        events=events,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    )
    family_frames = compute_family_level_features(
        graph=graph,
        events=events,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    )
    feature_matrix, feature_columns = _numeric_feature_matrix(window_features)
    novelty = novelty_from_features(feature_matrix)
    boundaries = detect_boundaries(
        feature_matrix=feature_matrix,
        method=segmentation_method,
    )
    family_boundary_payload = detect_family_boundaries(
        family_frames=family_frames,
        method=segmentation_method,
    )

    nodes_path = output_dir / "note_nodes.csv"
    edges_path = output_dir / "note_edges.csv"
    graphml_path = output_dir / "temporal_graph.graphml"
    features_path = output_dir / "window_features.csv"
    family_features_path = output_dir / "family_window_features.csv"
    boundaries_path = output_dir / "segmentation.json"
    family_boundaries_path = output_dir / "boundaries_by_family.json"
    plot_path = output_dir / "temporal_graph_trends.png"
    family_plot_path = output_dir / "family_boundaries.png"
    summary_path = output_dir / "summary.json"

    pd.DataFrame([asdict(event) for event in events]).to_csv(nodes_path, index=False)
    nx.to_pandas_edgelist(graph).to_csv(edges_path, index=False)
    nx.write_graphml(graph, graphml_path)
    window_features.to_csv(features_path, index=False)
    if family_frames:
        pd.concat(family_frames.values(), ignore_index=True).to_csv(family_features_path, index=False)
    else:
        pd.DataFrame(columns=["family"]).to_csv(family_features_path, index=False)
    boundaries_payload = {
        "method": segmentation_method,
        "feature_columns": feature_columns,
        "boundaries": boundaries,
        "novelty": novelty.tolist(),
    }
    boundaries_path.write_text(json.dumps(boundaries_payload, indent=2), encoding="utf-8")
    family_boundaries_path.write_text(
        json.dumps(
            {
                "method": segmentation_method,
                "families": family_boundary_payload,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _plot_trends(window_features, novelty, boundaries, plot_path)
    _plot_family_boundaries(family_frames, family_boundary_payload, family_plot_path)

    summary = {
        "input_midi": str(midi_path),
        "n_notes": len(events),
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "window_count": int(len(window_features)),
        "overlap_threshold": overlap_threshold,
        "near_onset_seconds": near_onset_seconds,
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "segmentation_method": segmentation_method,
        "top_orchestration_families": (
            {
                str(key): int(value)
                for key, value in pd.Series(
                    [event.orchestration_family for event in events]
                ).value_counts().head(8).to_dict().items()
            }
            if events
            else {}
        ),
        "artifacts": {
            "nodes_csv": str(nodes_path),
            "edges_csv": str(edges_path),
            "graphml": str(graphml_path),
            "window_features_csv": str(features_path),
            "family_window_features_csv": str(family_features_path),
            "segmentation_json": str(boundaries_path),
            "boundaries_by_family_json": str(family_boundaries_path),
            "trend_plot": str(plot_path),
            "family_plot": str(family_plot_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

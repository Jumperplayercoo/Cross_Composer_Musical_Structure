from __future__ import annotations

from pathlib import Path
from music21 import corpus


def export_musicxml_sample(
    work_name: str,
    output_path: str | Path,
) -> dict[str, str]:
    """Export a small corpus piece to MusicXML for local testing."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    score = corpus.parse(work_name)
    score.write("musicxml", fp=str(output_path))
    return {
        "work_name": work_name,
        "output": str(output_path),
    }

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _import_pdmx() -> Any:
    root = _project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import PDMX  # type: ignore

    return PDMX


def convert_musicxml_to_midi(
    input_path: str | Path,
    output_path: str | Path,
) -> dict[str, str]:
    """Convert a MusicXML/MXL score into MIDI.

    The function tries to use PDMX's MusicXML reader first, then falls back
    to music21 if that fails.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    last_error = ""
    try:
        pdmx = _import_pdmx()
        music = pdmx.read_musicxml(path=str(input_path))
        music.write(path=str(output_path))
        return {
            "backend": "PDMX.read_musicxml",
            "input": str(input_path),
            "output": str(output_path),
        }
    except Exception as exc:  # pragma: no cover - runtime fallback
        last_error = str(exc)

    from music21 import converter

    score = converter.parse(str(input_path))
    score.write("midi", fp=str(output_path))
    result = {
        "backend": "music21.converter",
        "input": str(input_path),
        "output": str(output_path),
    }
    if last_error:
        result["pdmx_error"] = last_error
    return result

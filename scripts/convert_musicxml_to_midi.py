from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation import convert_musicxml_to_midi


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MusicXML or MXL to MIDI.")
    parser.add_argument("--input", required=True, help="input MusicXML or MXL file")
    parser.add_argument("--output", required=True, help="output MIDI file")
    args = parser.parse_args()

    result = convert_musicxml_to_midi(input_path=args.input, output_path=args.output)
    print(result)


if __name__ == "__main__":
    main()

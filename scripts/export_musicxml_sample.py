from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation import export_musicxml_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a small sample MusicXML file.")
    parser.add_argument(
        "--work",
        default="bach/bwv66.6",
        help="music21 corpus work identifier",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "samples" / "bwv66_6.musicxml"),
        help="where to write the sample MusicXML",
    )
    args = parser.parse_args()

    result = export_musicxml_sample(work_name=args.work, output_path=args.output)
    print(result)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.source_catalog import export_source_catalog


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a project data-source catalog based on the methodology document."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/data_source_catalog",
    )
    args = parser.parse_args()

    result = export_source_catalog(args.output_dir)
    print(result)


if __name__ == "__main__":
    main()

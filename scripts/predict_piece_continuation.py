from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from music_segmentation.next_window_model import predict_piece_continuation


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the next few graph windows for a piece.")
    parser.add_argument("--model-path", default="outputs/next_window_model/next_window_model.pt")
    parser.add_argument("--window-features-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--horizon", type=int, default=6)
    args = parser.parse_args()

    result = predict_piece_continuation(
        model_path=args.model_path,
        window_features_csv=args.window_features_csv,
        output_dir=args.output_dir,
        horizon=args.horizon,
    )
    print(result)


if __name__ == "__main__":
    main()

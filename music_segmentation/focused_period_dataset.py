from __future__ import annotations

from pathlib import Path

import pandas as pd

from .corpus_period_dataset import export_corpus_midis


FOCUSED_PIECES = [
    {
        "piece_id": "corpus__bach__bwv101_7_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\bach\bwv101.7.mxl",
        "source_name": "bach",
        "title": "Bach BWV 101.7",
        "composer_name": "Johann Sebastian Bach",
        "canonical_composer": "Johann Sebastian Bach",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__bach__bwv101_7_mxl.mid",
    },
    {
        "piece_id": "corpus__bach__bwv102_7_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\bach\bwv102.7.mxl",
        "source_name": "bach",
        "title": "Bach BWV 102.7",
        "composer_name": "Johann Sebastian Bach",
        "canonical_composer": "Johann Sebastian Bach",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__bach__bwv102_7_mxl.mid",
    },
    {
        "piece_id": "corpus__bach__bwv10_7_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\bach\bwv10.7.mxl",
        "source_name": "bach",
        "title": "Bach BWV 10.7",
        "composer_name": "Johann Sebastian Bach",
        "canonical_composer": "Johann Sebastian Bach",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__bach__bwv10_7_mxl.mid",
    },
    {
        "piece_id": "corpus__bach__bwv1_6_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\bach\bwv1.6.mxl",
        "source_name": "bach",
        "title": "Bach BWV 1.6",
        "composer_name": "Johann Sebastian Bach",
        "canonical_composer": "Johann Sebastian Bach",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__bach__bwv1_6_mxl.mid",
    },
    {
        "piece_id": "corpus__monteverdi__madrigal_3_10_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\monteverdi\madrigal.3.10.mxl",
        "source_name": "monteverdi",
        "title": "Monteverdi Madrigal 3.10",
        "composer_name": "Claudio Monteverdi",
        "canonical_composer": "Claudio Monteverdi",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__monteverdi__madrigal_3_10_mxl.mid",
    },
    {
        "piece_id": "corpus__monteverdi__madrigal_3_11_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\monteverdi\madrigal.3.11.mxl",
        "source_name": "monteverdi",
        "title": "Monteverdi Madrigal 3.11",
        "composer_name": "Claudio Monteverdi",
        "canonical_composer": "Claudio Monteverdi",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__monteverdi__madrigal_3_11_mxl.mid",
    },
    {
        "piece_id": "corpus__monteverdi__madrigal_3_12_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\monteverdi\madrigal.3.12.mxl",
        "source_name": "monteverdi",
        "title": "Monteverdi Madrigal 3.12",
        "composer_name": "Claudio Monteverdi",
        "canonical_composer": "Claudio Monteverdi",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__monteverdi__madrigal_3_12_mxl.mid",
    },
    {
        "piece_id": "corpus__monteverdi__madrigal_3_1_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\monteverdi\madrigal.3.1.mxl",
        "source_name": "monteverdi",
        "title": "Monteverdi Madrigal 3.1",
        "composer_name": "Claudio Monteverdi",
        "canonical_composer": "Claudio Monteverdi",
        "period": "Baroque",
        "period_role": "train",
        "midi_filename": "corpus__monteverdi__madrigal_3_1_mxl.mid",
    },
    {
        "piece_id": "corpus__schoenberg__opus19__movement2_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\schoenberg\opus19\movement2.mxl",
        "source_name": "schoenberg",
        "title": "Schoenberg Op. 19, Movement 2",
        "composer_name": "Arnold Schoenberg",
        "canonical_composer": "Arnold Schoenberg",
        "period": "TwentiethCentury",
        "period_role": "transfer_test",
        "midi_filename": "corpus__schoenberg__opus19__movement2_mxl.mid",
    },
    {
        "piece_id": "corpus__schoenberg__opus19__movement6_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\schoenberg\opus19\movement6.mxl",
        "source_name": "schoenberg",
        "title": "Schoenberg Op. 19, Movement 6",
        "composer_name": "Arnold Schoenberg",
        "canonical_composer": "Arnold Schoenberg",
        "period": "TwentiethCentury",
        "period_role": "transfer_test",
        "midi_filename": "corpus__schoenberg__opus19__movement6_mxl.mid",
    },
    {
        "piece_id": "corpus__webern__dormi_jesu_op16_no2_mxl",
        "source_path": r"C:\Users\Benjamin_Z\AppData\Roaming\Python\Python312\site-packages\music21\corpus\webern\webern_dormi_jesu_op_16_no_2.mxl",
        "source_name": "webern",
        "title": "Webern Dormi Jesu, Op. 16 No. 2",
        "composer_name": "Anton Webern",
        "canonical_composer": "Anton Webern",
        "period": "TwentiethCentury",
        "period_role": "transfer_test",
        "midi_filename": "corpus__webern__dormi_jesu_op16_no2_mxl.mid",
    },
]


def create_focused_selection(output_csv: str | Path) -> pd.DataFrame:
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(FOCUSED_PIECES)
    frame.to_csv(output_csv, index=False)
    return frame


def export_focused_midis(selection_csv: str | Path, output_dir: str | Path) -> list[str]:
    return export_corpus_midis(selection_csv=selection_csv, output_dir=output_dir)

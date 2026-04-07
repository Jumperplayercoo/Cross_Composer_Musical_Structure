from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SourceEntry:
    name: str
    category: str
    primary_format: str
    scale_note: str
    recommended_role: str
    strengths: str
    caveats: str
    license_profile: str


SOURCE_CATALOG = [
    SourceEntry(
        name="PDMX",
        category="Public-domain symbolic scores",
        primary_format="MusicXML / MXL / MIDI",
        scale_note=">250K public-domain scores",
        recommended_role="Primary copyright-safe training source",
        strengths="Large scale, MusicXML-native structure, good for orchestration and score-aware segmentation",
        caveats="MuseScore licensing metadata needs careful filtering; conversion/QC still required",
        license_profile="Public-domain oriented with metadata checks",
    ),
    SourceEntry(
        name="OpenScore Collections",
        category="Curated public-domain scores",
        primary_format="MusicXML / PDF / MIDI-adjacent",
        scale_note="Large curated collections",
        recommended_role="Clean add-on for classical score expansion",
        strengths="CC0-oriented curation, strong notation quality",
        caveats="Coverage depends on collection and instrumentation mix",
        license_profile="CC0 / permissive collection releases",
    ),
    SourceEntry(
        name="Nottingham Music Dataset",
        category="Folk / symbolic melody corpus",
        primary_format="ABC convertible to MIDI",
        scale_note="Smaller than web-scale corpora",
        recommended_role="Lightweight motif baseline and folk-style comparison set",
        strengths="Easy to process, melody-focused, useful for motif recurrence experiments",
        caveats="Limited orchestration and style diversity",
        license_profile="Varies by distribution; usually easy to reuse academically",
    ),
    SourceEntry(
        name="Lakh MIDI Dataset",
        category="Large MIDI corpus",
        primary_format="MIDI",
        scale_note="176,581 unique MIDI files",
        recommended_role="Research-only add-on for large multi-genre scale",
        strengths="Huge scale, broad style coverage, useful for motif transfer stress tests",
        caveats="Licensing complexity, noisy metadata, variable MIDI quality",
        license_profile="Research-only caution strongly advised",
    ),
    SourceEntry(
        name="GigaMIDI",
        category="Very large MIDI corpus",
        primary_format="MIDI",
        scale_note=">1.4M MIDI files reported",
        recommended_role="Optional extreme-scale expansion source",
        strengths="Very large scale for unsupervised pretraining",
        caveats="High noise and metadata cleanup burden",
        license_profile="Requires careful legal and metadata review",
    ),
    SourceEntry(
        name="MAESTRO",
        category="Paired audio/MIDI piano dataset",
        primary_format="Aligned audio + MIDI",
        scale_note="~200 hours",
        recommended_role="Piano-specific benchmarking and transcription validation",
        strengths="High-quality alignment, expressive performance information",
        caveats="Piano only, weaker for orchestration questions",
        license_profile="Research-friendly benchmark dataset",
    ),
    SourceEntry(
        name="GiantMIDI-Piano",
        category="Piano transcription corpus",
        primary_format="MIDI",
        scale_note="10,855 works by 2,786 composers",
        recommended_role="Composer-period piano add-on",
        strengths="Large composer coverage, strong for period/composer recurrence comparisons",
        caveats="Piano-only transcription source",
        license_profile="Derived transcription corpus; verify redistribution rules",
    ),
    SourceEntry(
        name="Aria-MIDI",
        category="Large piano MIDI corpus",
        primary_format="MIDI",
        scale_note=">1M MIDI files / ~100K hours reported",
        recommended_role="Mass-scale piano pretraining source",
        strengths="Massive scale for representation learning",
        caveats="Solo piano bias and heavy preprocessing demands",
        license_profile="Needs source-level review before broad use",
    ),
    SourceEntry(
        name="POP909",
        category="Pop arrangement dataset",
        primary_format="Aligned MIDI + audio",
        scale_note="909 songs",
        recommended_role="Cross-genre transfer and motif comparison add-on",
        strengths="Annotated pop structure and arrangement context",
        caveats="Not orchestral and not public-domain focused",
        license_profile="Research dataset; not copyright-free training by default",
    ),
    SourceEntry(
        name="MCTL Symphony Dataset",
        category="Symbolic orchestral dataset",
        primary_format="Symbolic score data",
        scale_note="Symphony-level annotated corpus",
        recommended_role="Best add-on for orchestration-focused structure analysis",
        strengths="Symphonic scope, track-wise/bar-wise annotations",
        caveats="Smaller than web-scale corpora and may need custom ingestion",
        license_profile="Check dataset-specific academic use terms",
    ),
    SourceEntry(
        name="SLMS",
        category="Segmentation annotation dataset",
        primary_format="Annotated MIDI subset",
        scale_note="6,134 songs with section annotations",
        recommended_role="Boundary validation and segmentation benchmarking",
        strengths="Human section-level annotations for validating G-PELT outputs",
        caveats="Primarily for evaluation rather than core training",
        license_profile="Evaluation-oriented research dataset",
    ),
    SourceEntry(
        name="Classical Piano MIDI Page",
        category="Direct downloadable MIDI collection",
        primary_format="MIDI",
        scale_note="Practical curated classical piano collection",
        recommended_role="Small direct-download supplement",
        strengths="Easy acquisition and composer-labeled pieces",
        caveats="Piano only and inconsistent metadata depth",
        license_profile="Site-specific terms should be checked manually",
    ),
]


def export_source_catalog(output_dir: str | Path) -> dict[str, str | int]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame([asdict(entry) for entry in SOURCE_CATALOG])
    frame.to_csv(output_dir / "source_catalog.csv", index=False)
    (output_dir / "source_catalog.json").write_text(
        json.dumps([asdict(entry) for entry in SOURCE_CATALOG], indent=2),
        encoding="utf-8",
    )

    recommended_plan = {
        "primary": ["PDMX", "OpenScore Collections"],
        "orchestration_add_on": ["MCTL Symphony Dataset"],
        "validation": ["SLMS"],
        "genre_transfer": ["POP909"],
        "large_scale_research_only": ["Lakh MIDI Dataset", "GigaMIDI"],
        "piano_specific": ["MAESTRO", "GiantMIDI-Piano", "Aria-MIDI", "Classical Piano MIDI Page"],
    }
    (output_dir / "recommended_source_plan.json").write_text(
        json.dumps(recommended_plan, indent=2),
        encoding="utf-8",
    )

    return {
        "output_dir": str(output_dir),
        "source_count": int(len(frame)),
    }

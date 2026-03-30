from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ComposerPeriod:
    canonical_composer: str
    period: str


COMPOSER_PERIOD_MAP: dict[str, ComposerPeriod] = {
    "J. S. Bach": ComposerPeriod("Johann Sebastian Bach", "Baroque"),
    "Johann Sebastian Bach": ComposerPeriod("Johann Sebastian Bach", "Baroque"),
    "W. A. Mozart": ComposerPeriod("Wolfgang Amadeus Mozart", "Classical"),
    "Wolfgang Amadeus Mozart": ComposerPeriod("Wolfgang Amadeus Mozart", "Classical"),
    "Joseph Haydn": ComposerPeriod("Joseph Haydn", "Classical"),
    "Ludwig van Beethoven": ComposerPeriod("Ludwig van Beethoven", "Classical"),
    "Franz Schubert": ComposerPeriod("Franz Schubert", "Romantic"),
    "Frédéric Chopin": ComposerPeriod("Frédéric Chopin", "Romantic"),
    "Franz Liszt": ComposerPeriod("Franz Liszt", "Romantic"),
    "Johannes Brahms": ComposerPeriod("Johannes Brahms", "Romantic"),
    "Claude Debussy": ComposerPeriod("Claude Debussy", "Impressionist"),
    "Maurice Ravel": ComposerPeriod("Maurice Ravel", "Impressionist"),
}


DEFAULT_PERIOD_ROLE_MAP = {
    "Baroque": "train",
    "Classical": "train",
    "Romantic": "transfer_test",
    "Impressionist": "transfer_test",
}


def annotate_period(composer_name: str | None) -> dict[str, str | None]:
    if composer_name is None or not isinstance(composer_name, str):
        return {"canonical_composer": None, "period": None}
    cleaned = composer_name.strip()
    mapped = COMPOSER_PERIOD_MAP.get(cleaned)
    if mapped is None:
        return {"canonical_composer": None, "period": None}
    return {
        "canonical_composer": mapped.canonical_composer,
        "period": mapped.period,
    }


def supported_composers() -> Iterable[str]:
    seen: set[str] = set()
    for info in COMPOSER_PERIOD_MAP.values():
        if info.canonical_composer not in seen:
            seen.add(info.canonical_composer)
            yield info.canonical_composer

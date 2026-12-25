from __future__ import annotations

import pytest

from eval.false_positives import ENSEMBLES, FLAG_AT, FLAG_AVG_AT, _read
from worker.config import WorkerSettings
from worker.detectors.ensemble import DetectorEnsemble


def test_default_english_detectors_are_the_measured_ones() -> None:
    names = WorkerSettings(_env_file=None).enabled_detector_list
    english = [d.name for d in DetectorEnsemble.from_names(names).detectors if "en" in d.languages]
    assert english == ENSEMBLES["new default"]


@pytest.mark.parametrize("split", ["test", "external"])
def test_recorded_scores_flag_few_people(split: str) -> None:
    by_text: dict[str, list[float]] = {}
    for row_split, id_, label, _source, detector, pct in _read():
        if row_split == split and label == "human" and detector in ENSEMBLES["new default"]:
            by_text.setdefault(id_, []).append(pct)
    flagged = [p for p in by_text.values() if max(p) > FLAG_AT or sum(p) / len(p) > FLAG_AVG_AT]
    assert len(by_text) >= 280
    assert len(flagged) / len(by_text) <= 0.05

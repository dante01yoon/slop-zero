"""Measure how often each English detector flags human-written text.

Data: two public sets, downloaded at pinned revisions. Texts are not stored in this repo because
some SlopBench sources allow research use only.

- calibration: SlopBench 2026 human texts, minus the test texts. Thresholds are set here.
- test:        SlopBench 2026, first 20 pairs by id from each of 14 sources (280 human, 280 AI).
- external:    all 700 TextSight 2026 passages, from another publisher (644 human, 56 AI).

Run:    uv run --extra worker python -m eval.false_positives score --split test --detectors vanguard
Report: uv run python -m eval.false_positives report
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

SLOPBENCH = "sloptotal/slopbench", "93c11d6a37be37a3ea2bf02f4feadebdea7e31a7", ["en_paired"]
TEXTSIGHT = (
    "textsightai/ai-text-detection-benchmark-2026",
    "423b1768f0827675295fd6dc3cd255ad2f411183",
    [
        "human_wikipedia_pre2022",
        "human_pmc_ccby_nonanglophone",
        "human_literature_publicdomain",
        "ai_generated_2026-09-29",
    ],
)
SPLITS = ("calibration", "test", "external")
TEST_PER_SOURCE = 20
SCORES = Path(__file__).parent / "results" / "english-detectors.csv"
CACHE = Path.home() / ".cache" / "slop-zero-eval"
FLAG_AT = 35.0
FLAG_AVG_AT = 25.0
ENSEMBLES = {
    "old .env.example default": ["slop_heuristics", "desklib_deberta", "roberta_detector", "fast_detectgpt"],
    "new default": ["slop_heuristics", "vanguard"],
}


def _download(repo: str, revision: str, names: list[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        path = CACHE / revision / f"{name}.jsonl"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{name}.jsonl"
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(url, partial)
            partial.rename(path)
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return rows


def load_split(split: str) -> list[dict[str, Any]]:
    if split == "external":
        return _download(*TEXTSIGHT)
    groups = defaultdict(list)
    for row in sorted(_download(*SLOPBENCH), key=lambda r: r["id"]):
        groups[row["label"], row["source"]].append(row)
    if split == "test":
        return [r for key in sorted(groups) for r in groups[key][:TEST_PER_SOURCE]]
    return [r for key in sorted(groups) if key[0] == "human" for r in groups[key][TEST_PER_SOURCE:]]


def score(split: str, detectors: list[str]) -> None:
    from worker.detectors.ensemble import DetectorEnsemble

    ensemble = DetectorEnsemble.from_names(detectors)
    for det in ensemble.detectors:
        if det.name == "fast_detectgpt":
            det.model_id = "openai-community/gpt2-medium"  # its English backbone before it was dropped
    rows = load_split(split)
    scored = []
    for det in ensemble.detectors:
        for n, r in enumerate(rows):
            pct = det.score(r["text"], lang="en").ai_pct
            scored.append((split, r["id"], r["label"], r["source"], det.name, pct))
            if n % 50 == 0 and det.name != "slop_heuristics":
                # Varying text lengths otherwise make the Apple GPU cache grow without limit
                import torch

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    kept = [s for s in _read() if not (s[0] == split and s[4] in detectors)]
    SCORES.parent.mkdir(exist_ok=True)
    with SCORES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "id", "label", "source", "detector", "ai_pct"])
        writer.writerows(sorted([*kept, *scored], key=lambda s: (s[0], s[4], s[1])))


def _read() -> list[tuple[str, str, str, str, str, float]]:
    if not SCORES.exists():
        return []
    with SCORES.open(newline="", encoding="utf-8") as f:
        return [(*row[:5], float(row[5])) for row in list(csv.reader(f))[1:]]  # type: ignore[misc]


def auroc(human: list[float], ai: list[float]) -> float:
    wins = sum((a > h) + 0.5 * (a == h) for a in ai for h in human)
    return wins / (len(human) * len(ai))


def report() -> None:
    data: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    meta = {}
    for split, id_, label, source, detector, pct in _read():
        data[split][detector][id_] = pct
        meta[id_] = label, source
    for split in SPLITS:
        print(f"\n### {split}\n\n| Detector | AUROC | Human flagged | AI flagged | TOEFL essays flagged |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        by_det = data[split]
        lines = {d: ({i: p >= FLAG_AT for i, p in s.items()}, s) for d, s in sorted(by_det.items())}
        for name, members in ENSEMBLES.items():
            if all(m in by_det for m in members):
                flags = {}
                for i in by_det[members[0]]:
                    pcts = [by_det[m][i] for m in members]
                    flags[i] = sum(pcts) / len(pcts) > FLAG_AVG_AT or max(pcts) > FLAG_AT
                lines[f"**{name}**"] = flags, None
        for name, (flags, scores) in lines.items():
            ids = {lab: [i for i in flags if meta[i][0] == lab] for lab in ("human", "ai")}
            ids["toefl"] = [i for i in ids["human"] if meta[i][1] == "essay-toefl"]

            def rate(key: str, ids: dict = ids, flags: dict = flags) -> str:
                hit, n = sum(flags[i] for i in ids[key]), len(ids[key])
                return f"{hit}/{n} ({hit / n:.1%})" if n else "-"

            auc = (
                f"{auroc([scores[i] for i in ids['human']], [scores[i] for i in ids['ai']]):.3f}"
                if scores and ids["ai"]
                else "-"
            )
            print(f"| {name} | {auc} | {rate('human')} | {rate('ai')} | {rate('toefl')} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("--split", choices=SPLITS, required=True)
    score_cmd.add_argument("--detectors", required=True, help="Comma-separated detector names")
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "score":
        score(args.split, args.detectors.split(","))
    else:
        report()


if __name__ == "__main__":
    main()

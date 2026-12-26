"""Measure rewrites: do detectors flag them less often, and do they keep the meaning?

The protocol (sample, metrics, settings) is fixed in eval/rewrites-protocol.md. Texts and rewrites stay in
~/.cache/slop-zero-eval, because some SlopBench sources allow research use only. Scores go to the repo.

    uv run --extra worker python -m eval.rewrites run --split tune --name baseline
    uv run --extra worker python -m eval.rewrites score --split tune --name baseline
    uv run python -m eval.rewrites report --split tune

`run` needs an Ollama server and holds one detector process next to it. `score` needs no LLM.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.false_positives import CACHE, SLOPBENCH, _download

MODEL = "qwen3.5:4b-q4_K_M"
LOCAL_URL = "http://localhost:11434"
RUNS = CACHE / "rewrites"
SCORES = Path(__file__).parent / "results" / "rewrites.csv"
OTHER_DETECTORS = ("desklib_deberta", "roberta_detector")
GROUPS = ("en_ai", "en_polished", "ko_ai")
# (tune, held-out) texts per group; en_ai counts per source, over 14 sources
SIZES = {"en_ai": (2, 3), "en_polished": (16, 36), "ko_ai": (12, 30)}
MAX_WORDS = 350
FIELDS = [
    "split", "name", "group", "id", "passed_before", "passed_after", "slop_before", "slop_after",
    "vanguard_before", "vanguard_after", "desklib_before", "desklib_after", "roberta_before", "roberta_after",
    "similarity", "kept", "supported", "overlap", "unchanged", "lost", "new_numbers", "iterations", "seconds",
]  # fmt: skip


def load_sample(split: str) -> list[dict[str, Any]]:
    """Order by a hash of the id, so the choice does not depend on any score."""
    repo, revision, _ = SLOPBENCH
    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in _download(repo, revision, ["en_paired", "en_grey_toefl", "multilingual_14"]):
        if r["split_group"] == "en_grey_toefl":
            pools["en_polished", ""].append(r)
        elif r["label"] == "ai" and r["lang"] == "ko":
            pools["ko_ai", ""].append(r)
        elif r["label"] == "ai" and r["split_group"] == "en_paired" and len(r["text"].split()) <= MAX_WORDS:
            pools["en_ai", r["source"]].append(r)
    out = []
    for group, source in sorted(pools):
        rows = sorted(pools[group, source], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        tune, held = SIZES[group]
        out += [{**r, "group": group} for r in (rows[:tune] if split == "tune" else rows[tune : tune + held])]
    return out


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,.]*\d", text)}


def _vanguard(report: dict[str, Any]) -> float | str:
    return report["detectors"].get("vanguard", {}).get("ai_pct", "")


async def run(
    split: str, name: str, limit: int | None, options: dict[str, Any], groups: list[str], model: str, url: str, parallel: int
) -> None:  # fmt: skip
    from worker.config import WorkerSettings
    from worker.core.llm import LLMClient
    from worker.core.meaning import MeaningGuard
    from worker.core.pipeline import HumanizeRequest, HumanizerPipeline
    from worker.core.similarity import SimilarityGuard
    from worker.detectors.ensemble import DetectorEnsemble
    from worker.rewriters.openai_llm import OpenAILLMRewriter

    class SeededClient(LLMClient):
        calls = 0

        async def complete(
            self, system_prompt: str, user_prompt: str, temperature: float = 0.85, top_p: float = 0.92,
            extra: dict[str, Any] | None = None,
        ) -> str:  # fmt: skip
            self.calls += 1
            _free_gpu_cache()  # the detectors and the LLM share this memory
            if url.endswith(".run.app"):
                self.api_key = _identity_token()
            seeded = {**(extra or {}), "seed": self.calls}
            return await super().complete(system_prompt, user_prompt, temperature, top_p, seeded)

    ensemble = DetectorEnsemble.from_names(["slop_heuristics", "vanguard"])
    similarity = SimilarityGuard()
    meaning = MeaningGuard(similarity, WorkerSettings(_env_file=None).meaning_model)

    def build() -> tuple[SeededClient, HumanizerPipeline]:
        llm = SeededClient(f"{url}/v1", model, timeout_seconds=600, context_tokens=4096, keep_alive=keep_alive)
        rewriters = {"high_entropy_llm": OpenAILLMRewriter(llm, high_entropy=True), "llm": OpenAILLMRewriter(llm)}
        return llm, HumanizerPipeline(
            llm=llm, ensemble=ensemble, similarity=similarity, rewriters=rewriters, meaning=meaning
        )

    # A remote model does not share this machine's memory, so it can stay loaded
    keep_alive = "0" if url == LOCAL_URL else "10m"
    path = RUNS / f"{split}-{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
    sample = load_sample(split)
    sample = sample[:: 1 if limit is None else max(1, len(sample) // limit)]
    slots = asyncio.Semaphore(parallel)

    async def one(n: int, r: dict[str, Any]) -> None:
        async with slots:
            llm, pipeline = build()
            start = time.time()
            res = await pipeline.humanize(HumanizeRequest(text=r["text"], **options))
        row = {
            "id": r["id"], "group": r["group"], "text": r["text"], "seconds": round(time.time() - start, 1),
            "llm_calls": llm.calls, "model": model, "result": res.model_dump(exclude={"highlights"}),
        }  # fmt: skip
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        print(n, r["group"], r["id"], row["seconds"], "s", llm.calls, "calls", "passed", res.passed, flush=True)
        _free_gpu_cache()

    with path.open("a", encoding="utf-8") as f:
        await asyncio.gather(*(one(n, r) for n, r in enumerate(sample) if r["id"] not in done and r["group"] in groups))


_token = ("", 0.0)


def _identity_token() -> str:
    """Google identity token for a private Cloud Run service. It lasts an hour."""
    global _token
    if time.time() - _token[1] > 1800:
        out = subprocess.run(["gcloud", "auth", "print-identity-token"], capture_output=True, text=True, check=True)
        _token = (out.stdout.strip(), time.time())
    return _token[0]


def _free_gpu_cache() -> None:
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def score(split: str, name: str) -> None:
    from worker.config import WorkerSettings
    from worker.core.meaning import MeaningGuard
    from worker.core.similarity import SimilarityGuard
    from worker.detectors.ensemble import DetectorEnsemble

    rows = [json.loads(line) for line in (RUNS / f"{split}-{name}.jsonl").read_text().splitlines()]
    extra: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for det_name in OTHER_DETECTORS:
        det = DetectorEnsemble.from_names([det_name]).detectors[0]  # one model in memory at a time
        for r in rows:
            if r["group"] != "ko_ai":
                extra[r["id"]][det_name] = (det.score(r["text"]).ai_pct, det.score(r["result"]["text"]).ai_pct)
        del det
        _free_gpu_cache()
    similarity = SimilarityGuard()
    guard = MeaningGuard(similarity, WorkerSettings(_env_file=None).meaning_model)
    out = []
    for r in rows:
        meaning = guard.check(r["text"], r["result"]["text"], r["result"]["lang"])
        assert meaning, "the meaning model is not installed"
        res, (before, after) = r["result"], (r["result"]["before"], r["result"]["after"])
        d, ro = (extra[r["id"]].get(k, ("", "")) for k in OTHER_DETECTORS)
        out.append([
            split, name, r["group"], r["id"], int(before["passed"]), int(after["passed"]),
            before["detectors"]["slop_heuristics"]["ai_pct"], after["detectors"]["slop_heuristics"]["ai_pct"],
            _vanguard(before), _vanguard(after), *d, *ro, res["semantic_similarity"], meaning.kept, meaning.supported,
            res["lexical_overlap"],
            int(res["text"] == r["text"]), len(res["missing_terms"]),
            len(_numbers(res["text"]) - _numbers(r["text"])), res["iterations_used"], r["seconds"],
        ])  # fmt: skip
    kept = [s for s in _read() if (s["split"], s["name"]) != (split, name)]
    with SCORES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows([[s[k] for k in FIELDS] for s in kept] + out)


def _read() -> list[dict[str, str]]:
    if not SCORES.exists():
        return []
    with SCORES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wilson(hit: int, n: int) -> str:
    """Count, rate, and 95% Wilson interval."""
    if not n:
        return "-"
    p, z = hit / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = ((mid + s * half) / (1 + z * z / n) for s in (-1, 1))
    return f"{hit}/{n} ({p:.0%}, {lo:.0%} to {hi:.0%})"


def clean_pass(r: dict[str, str]) -> bool:
    kept = not int(r["lost"]) and not int(r["new_numbers"]) and float(r["similarity"]) >= 0.75
    return bool(int(r["passed_after"])) and kept


def report(split: str) -> None:
    runs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in _read():
        if r["split"] == split:
            runs[r["group"], r["name"]].append(r)
    for group in GROUPS:
        print(f"\n### {split}: {group}\n")
        print("| Run | Verdict passes | Clean pass | Flagged by `desklib_deberta` | Flagged by `roberta_detector` | Unchanged | Lost a term or number | New number | Fails the meaning check | Median similarity | Iterations | Seconds |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for (g, name), rows in runs.items():
            if g != group:
                continue
            n = len(rows)

            def flagged(key: str, rows: list[dict[str, str]] = rows) -> str:
                return wilson(sum(float(r[key]) >= 35 for r in rows), len(rows)) if rows[0][key] else "-"

            if name == "baseline":
                passed = sum(int(r["passed_before"]) for r in rows)
                print(f"| (source text) | {wilson(passed, n)} | - | {flagged('desklib_before')} | {flagged('roberta_before')} | - | - | - | - | - | - | - |")
            sims = sorted(float(r["similarity"]) for r in rows)
            print(
                f"| {name} | {wilson(sum(int(r['passed_after']) for r in rows), n)} "
                f"| {wilson(sum(map(clean_pass, rows)), n)} | {flagged('desklib_after')} "
                f"| {flagged('roberta_after')} | {sum(int(r['unchanged']) for r in rows)} "
                f"| {sum(int(r['lost']) > 0 for r in rows)} | {sum(int(r['new_numbers']) > 0 for r in rows)} "
                f"| {sum(min(float(r['kept']), float(r['supported'])) < 0.8 for r in rows)} "
                f"| {sims[n // 2]:.2f} | {sum(int(r['iterations']) for r in rows) / n:.1f} "
                f"| {sum(float(r['seconds']) for r in rows) / n:.0f} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["run", "score", "report"])
    parser.add_argument("--split", choices=["tune", "heldout"], required=True)
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--groups", default=",".join(GROUPS), help="Comma-separated, for `run`")
    parser.add_argument("--options", type=json.loads, default={}, help="JSON fields for HumanizeRequest")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--url", default=LOCAL_URL, help="Ollama server, for `run`. A *.run.app URL gets an identity token")
    parser.add_argument("--parallel", type=int, default=1, help="Texts in progress at once. Needs OLLAMA_NUM_PARALLEL")
    args = parser.parse_args()
    if args.command == "run":
        groups = args.groups.split(",")
        asyncio.run(run(args.split, args.name, args.limit, args.options, groups, args.model, args.url, args.parallel))
    elif args.command == "score":
        score(args.split, args.name)
    else:
        report(args.split)


if __name__ == "__main__":
    main()

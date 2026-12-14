from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from proxy.client import WorkerProxyClient


async def run_benchmark(
    samples_path: Path,
    mode_override: str | None,
    intensity: str,
    max_iterations: int,
    eval_only: bool,
) -> None:
    client = WorkerProxyClient()
    lines = [
        json.loads(line)
        for line in samples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    before_by_det: dict[str, list[float]] = defaultdict(list)
    after_by_det: dict[str, list[float]] = defaultdict(list)
    pass_by_det: dict[str, int] = defaultdict(int)
    similarities: list[float] = []
    all_passed = 0

    for item in lines:
        sample_id = item["id"]
        text = item["text"]
        mode = mode_override or item.get("mode", "natural")

        if eval_only:
            res = await client.post_json("/v1/evaluate", {"text": text})
            print(
                f"[{sample_id}] avg={res['avg_ai_pct']:5.1f}%  max={res['max_ai_pct']:5.1f}%  "
                f"passed={res['passed']}"
            )
            for det_name, det_res in res["detectors"].items():
                before_by_det[det_name].append(det_res["ai_pct"])
                if det_res["passed"]:
                    pass_by_det[det_name] += 1
            if res["passed"]:
                all_passed += 1
            continue

        res: dict[str, Any] = await client.post_json(
            "/v1/humanize",
            {
                "text": text,
                "mode": mode,
                "intensity": intensity,
                "max_iterations": max_iterations,
            },
        )
        before = res["before"]
        after = res["after"]
        similarities.append(res["semantic_similarity"])
        if res["passed"]:
            all_passed += 1

        print(
            f"[{sample_id}] before={before['avg_ai_pct']:5.1f}% -> after={after['avg_ai_pct']:5.1f}%  "
            f"max={after['max_ai_pct']:5.1f}%  sim={res['semantic_similarity']:.2f}  "
            f"iters={res['iterations_used']}  passed={res['passed']}"
        )
        for det_name, det_res in before["detectors"].items():
            before_by_det[det_name].append(det_res["ai_pct"])
        for det_name, det_res in after["detectors"].items():
            after_by_det[det_name].append(det_res["ai_pct"])
            if det_res["passed"]:
                pass_by_det[det_name] += 1

    total = max(len(lines), 1)
    print("\n" + "=" * 72)
    print(f"{'Detector':<22} {'Before Avg':>12} {'After Avg':>12} {'Pass Rate':>14}")
    print("-" * 72)
    for det_name, b_vals in before_by_det.items():
        b_avg = sum(b_vals) / len(b_vals)
        a_vals = after_by_det.get(det_name, b_vals)
        a_avg = sum(a_vals) / len(a_vals)
        p_cnt = pass_by_det[det_name]
        print(f"{det_name:<22} {b_avg:>11.1f}% {a_avg:>11.1f}% {p_cnt:>4}/{total:<3} ({p_cnt/total*100:4.0f}%)")
    print("-" * 72)
    sim_avg = (sum(similarities) / len(similarities)) if similarities else 1.0
    print(
        f"ALL-PASS RATE: {all_passed}/{total} ({all_passed/total*100:.1f}%)  |  "
        f"Avg Semantic Similarity: {sim_avg:.3f}"
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark slop-zero multi-detector pass rates.")
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(__file__).parent / "samples.jsonl",
        help="Path to JSONL samples file",
    )
    parser.add_argument("--mode", default=None, help="Override rewrite mode (natural/academic/casual/concise)")
    parser.add_argument("--intensity", default="balanced", help="Rewrite intensity (light/balanced/aggressive)")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate samples without rewriting")
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            samples_path=args.samples,
            mode_override=args.mode,
            intensity=args.intensity,
            max_iterations=args.max_iterations,
            eval_only=args.eval_only,
        )
    )


if __name__ == "__main__":
    main()

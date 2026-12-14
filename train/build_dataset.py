"""Build SFT & DPO fine-tuning datasets for a custom slop-zero Humanizer LoRA.

Given a JSONL file of real human-written English passages (`{"text": "..."}`), this script
asks any OpenAI-compatible LLM to "AI-polish" each passage into formal assistant prose,
producing paired training records:
  - SFT: `prompt` (AI-polished) -> `completion` (real human original)
  - DPO: `prompt` (AI-polished), `chosen` (real human original), `rejected` (AI-polished)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

REVERSE_POLISH_SYSTEM = (
    "Rewrite the following passage in a polished, formal, comprehensive AI assistant tone. "
    "Use clear topic sentences, balanced transitions (e.g., Moreover, Furthermore, In conclusion), "
    "and smooth professional phrasing while keeping the same factual points."
)


async def ai_polish(client: httpx.AsyncClient, base_url: str, model: str, api_key: str, text: str) -> str:
    resp = await client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0.4,
            "messages": [
                {"role": "system", "content": REVERSE_POLISH_SYSTEM},
                {"role": "user", "content": text},
            ],
        },
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


async def build_dataset(
    human_jsonl: Path,
    out_dir: Path,
    base_url: str,
    model: str,
    api_key: str,
    concurrency: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in human_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    sem = asyncio.Semaphore(concurrency)

    sft_records: list[dict] = []
    dpo_records: list[dict] = []

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def _process(idx: int, human_text: str) -> None:
            async with sem:
                ai_draft = await ai_polish(client, base_url, model, api_key, human_text)
                instruction = (
                    "Rewrite this English passage so it reads like natural human writing with varied "
                    "sentence rhythm, plain verbs, and zero AI clichés:\n\n" + ai_draft
                )
                sft_records.append(
                    {
                        "id": idx,
                        "messages": [
                            {"role": "user", "content": instruction},
                            {"role": "assistant", "content": human_text},
                        ],
                    }
                )
                dpo_records.append(
                    {
                        "id": idx,
                        "prompt": instruction,
                        "chosen": human_text,
                        "rejected": ai_draft,
                    }
                )
                print(f"[{idx + 1}/{len(rows)}] paired ({len(human_text.split())} words)")

        await asyncio.gather(*[_process(i, r["text"]) for i, r in enumerate(rows) if r.get("text")])

    (out_dir / "sft.jsonl").write_text("\n".join(json.dumps(r) for r in sft_records) + "\n", encoding="utf-8")
    (out_dir / "dpo.jsonl").write_text("\n".join(json.dumps(r) for r in dpo_records) + "\n", encoding="utf-8")
    print(f"Saved {len(sft_records)} SFT & DPO pairs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Humanizer SFT + DPO dataset from real human texts.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL with {'text': '...'} human passages")
    parser.add_argument("--out-dir", type=Path, default=Path("train/data"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(build_dataset(args.input, args.out_dir, args.base_url, args.model, args.api_key, args.concurrency))


if __name__ == "__main__":
    main()

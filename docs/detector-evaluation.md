# English detector evaluation

Measured on 2026-12-25 on an Apple M4 Max (36 GB, PyTorch on the Apple GPU). The question was how often each detector flags text that a person wrote.

## Result

| Default set | Human texts failed | AI texts failed | Essays by non-native writers failed |
| :--- | :---: | :---: | :---: |
| Before: `slop_heuristics`, `desklib_deberta`, `roberta_detector`, `fast_detectgpt` | 230/280 (82.1%) | 275/280 (98.2%) | 16/20 |
| After: `slop_heuristics`, `vanguard` | @NEWTEST@ |
| After, on a second publisher's data | @NEWEXT@ |

A text fails when any detector scores above 35% or the average is above 25%. A single detector flags a text at 35% or more.

**A fail is not proof that AI wrote the text, and a pass is not proof that a person did.** Two limits matter most:

- **AI-polished human writing is usually flagged.** Of 91 essays that non-native writers wrote and GPT-4 polished, `vanguard` still flagged 78.
- **Newer models get through more often.** On the second set, it caught 6 of 12 Claude Opus 5 texts and 6 of 8 Qwen 3.8 texts, but all 36 from the other three models.

## Data

| Split | Source | Texts | Used for |
| :--- | :--- | :--- | :--- |
| `calibration` | SlopBench 2026 `en_paired`, everything not in `test` | 1,346 human | Setting the threshold |
| `test` | SlopBench 2026 `en_paired`, first 20 pairs by id from each of 14 sources | 280 human, 280 AI | Comparing detectors |
| `external` | TextSight 2026, all of it | 644 human, 56 AI | Checking the final choice |

- [SlopBench 2026](https://huggingface.co/datasets/sloptotal/slopbench) at revision `93c11d6a`. Its human texts predate November 2022. Some of its sources allow research use only, so this repo stores ids and scores, not texts.
- [TextSight 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) at revision `423b1768`. Its human texts are Wikipedia, papers from countries where English is not the main language, and old literature.

Both publishers also make detectors. Neither made the models chosen here.

## Threshold

The Vanguard model outputs one number, a logit. At the uncalibrated 35% mark, it flagged 93 of the 280 human `test` texts. On the `calibration` split, 2% of human texts have a logit above 5.87. `logit_offset = 6.49` moves that point to 35%.

The `test` split chose the model, so its numbers favor Vanguard a little. The `external` split chose nothing. The model's training data may include some of the same human texts, such as Wikipedia or news. No such overlap is possible for AI texts from models released after it.

## All detectors

@TABLES@

`fast_detectgpt` on English uses `gpt2-medium`, the old default. It now runs only for Korean and Spanish, with a different model. `perplexity_gate` was on in `worker/config.py` but not in `.env.example`.

## Reproduce

Per-text scores are in [`eval/results/english-detectors.csv`](../eval/results/english-detectors.csv).

```bash
uv run python -m eval.false_positives report    # tables above, from the saved scores
uv run --extra worker python -m eval.false_positives score --split external --detectors vanguard
```

Run one `score` command at a time. `vanguard` alone peaked at a 2.6 GB memory footprint. On a Mac with other apps open, set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` and `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2` so that a run fails instead of using up memory.

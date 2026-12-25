# English detector evaluation

Measured on 2026-12-25 on an Apple M4 Max (36 GB, PyTorch on the Apple GPU). The question was how often each detector flags text that a person wrote.

## Result

| Default set | Human texts failed | AI texts failed | Essays by non-native writers failed |
| :--- | :---: | :---: | :---: |
| Before: `slop_heuristics`, `desklib_deberta`, `roberta_detector`, `fast_detectgpt` | 230/280 (82.1%) | 275/280 (98.2%) | 16/20 |
| After: `slop_heuristics`, `vanguard` | 2/280 (0.7%) | 254/280 (90.7%) | 0/20 |
| Before, on a second publisher's data | 416/644 (64.6%) | 56/56 (100%) | - |
| After, on a second publisher's data | 3/644 (0.5%) | 48/56 (85.7%) | - |

A text fails when any detector scores above 35% or the average is above 25%. A single detector flags a text at 35% or more.

**A fail is not proof that AI wrote the text, and a pass is not proof that a person did.** Three limits matter most:

- **AI-polished human writing is usually flagged.** Of 91 essays that non-native writers wrote and GPT-4 polished, `vanguard` still flagged 78.
- **Newer models get through more often.** On the second set, it caught 6 of 12 Claude Opus 5 texts and 6 of 8 Qwen 3.8 texts, but all 36 from the other three models.
- **Texts under 60 words were not tested.** Neither data set has any. `vanguard` flagged none of the 104 human texts with 60 to 99 words, but it scores this repo's own 60-word `human_baseline` sample at 98.5%. Nothing records who or what wrote that sample.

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

### Split: calibration

| Detector | AUROC | Human flagged | AI flagged | TOEFL essays flagged |
| :--- | :---: | :---: | :---: | :---: |
| slop_heuristics | - | 2/1346 (0.1%) | - | 0/71 (0.0%) |
| vanguard | - | 27/1346 (2.0%) | - | 3/71 (4.2%) |
| **new default** | - | 29/1346 (2.2%) | - | 3/71 (4.2%) |

### Split: test

| Detector | AUROC | Human flagged | AI flagged | TOEFL essays flagged |
| :--- | :---: | :---: | :---: | :---: |
| desklib_deberta | 0.955 | 52/280 (18.6%) | 250/280 (89.3%) | 8/20 (40.0%) |
| fast_detectgpt | 0.645 | 207/280 (73.9%) | 212/280 (75.7%) | 12/20 (60.0%) |
| perplexity_gate | 0.655 | 243/280 (86.8%) | 261/280 (93.2%) | 18/20 (90.0%) |
| roberta_detector | 0.934 | 79/280 (28.2%) | 259/280 (92.5%) | 12/20 (60.0%) |
| slop_heuristics | 0.772 | 0/280 (0.0%) | 16/280 (5.7%) | 0/20 (0.0%) |
| vanguard | 0.991 | 2/280 (0.7%) | 252/280 (90.0%) | 0/20 (0.0%) |
| **old .env.example default** | - | 230/280 (82.1%) | 275/280 (98.2%) | 16/20 (80.0%) |
| **new default** | - | 2/280 (0.7%) | 254/280 (90.7%) | 0/20 (0.0%) |

### Split: external

| Detector | AUROC | Human flagged | AI flagged | TOEFL essays flagged |
| :--- | :---: | :---: | :---: | :---: |
| desklib_deberta | 0.979 | 77/644 (12.0%) | 54/56 (96.4%) | - |
| fast_detectgpt | 0.532 | 310/644 (48.1%) | 31/56 (55.4%) | - |
| roberta_detector | 0.950 | 227/644 (35.2%) | 54/56 (96.4%) | - |
| slop_heuristics | 0.879 | 2/644 (0.3%) | 2/56 (3.6%) | - |
| vanguard | 0.985 | 1/644 (0.2%) | 48/56 (85.7%) | - |
| **old .env.example default** | - | 416/644 (64.6%) | 56/56 (100.0%) | - |
| **new default** | - | 3/644 (0.5%) | 48/56 (85.7%) | - |

`fast_detectgpt` on English uses `gpt2-medium`, the old default. It now runs only for Korean and Spanish, with a different model. `perplexity_gate` was on in `worker/config.py` but not in `.env.example`.

## Reproduce

Per-text scores are in [`eval/results/english-detectors.csv`](../eval/results/english-detectors.csv).

```bash
uv run python -m eval.false_positives report    # tables above, from the saved scores
uv run --extra worker python -m eval.false_positives score --split external --detectors vanguard
```

Run one `score` command at a time. `vanguard` alone peaked at a 2.6 GB memory footprint. On a Mac with other apps open, set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` and `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2` so that a run fails instead of using up memory.

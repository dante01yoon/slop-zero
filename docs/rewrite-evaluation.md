# Rewrite evaluation

**Short answer:** with a 4B, 12B, or 26B model, rewriting does not reliably get fully AI-written English past the default detectors. It does help essays that a person wrote and an AI polished: on the held-out part, passes rose from 6 to 19 of 36 with the 4B model and to 20 with `gemma4:12b`, more than chance explains (exact McNemar test, p < 0.001). `desklib_deberta` and `roberta_detector` still flag nearly all of those essays. Most changed rewrites still shift some detail, so compare each one with its source.

- [4B, before and after the meaning check](#result)
- [Larger models](#larger-models)

Measured on 2026-12-26 on an Apple M4 Max (36 GB) with `qwen3.5:4b-q4_K_M` in Ollama. Two questions: how often do rewrites pass the default detectors, and do they keep the meaning? The [protocol](../eval/rewrites-protocol.md) was fixed before the rewriting code changed.

## Result

105 held-out AI or AI-polished texts, each version run once. Brackets give 95% Wilson intervals.

| Held-out part | | Source text | Old code | New code |
| :--- | :--- | :---: | :---: | :---: |
| English AI text (39) | Passes the default detectors | 5 | 5 (13%, 6% to 27%) | 7 (18%, 9% to 33%) |
| | Flagged by `desklib_deberta` | 32 | 33 (85%, 70% to 93%) | 33 (85%, 70% to 93%) |
| | Flagged by `roberta_detector` | 35 | 35 (90%, 76% to 96%) | 36 (92%, 80% to 97%) |
| | Returned unchanged | - | 19 | 23 |
| Essays polished by GPT-4 (36) | Passes the default detectors | 6 | 16 (44%, 30% to 60%) | 19 (53%, 37% to 68%) |
| | Flagged by `desklib_deberta` | 36 | 36 (100%, 90% to 100%) | 36 (100%, 90% to 100%) |
| | Flagged by `roberta_detector` | 36 | 34 (94%, 82% to 98%) | 36 (100%, 90% to 100%) |
| | Returned unchanged | - | 10 | 7 |
| Korean AI text (30) | Passes `slop_heuristics` | 22 | 30 (100%, 89% to 100%) | 26 (87%, 70% to 95%) |
| | Returned unchanged | - | 0 | 25 |

No rewrite from either version lost a protected term or a number of two or more digits, or had similarity below 0.75. So the clean pass rate, the protocol's main metric, equals the pass rate.

| Reading, old and new shuffled | Old code | New code |
| :--- | :---: | :---: |
| Texts read | 20 | 20 |
| Changed by the rewriter | 14 | 10 |
| A claim was changed, added, or dropped, read by the author | 13 of 14 | 5 of 10 |
| The same, read by a fresh reader | 13 of 14 | **9 of 10** |
| Of those, serious according to the fresh reader | 8 | **2** |

Both readers are AI agents. The author wrote the change. The fresh reader did not, and it judged the pairs in a new random order without knowing what they were. **The author's count of 5 was lenient.** A serious error leaves the reader with a wrong or missing fact, or garbles the text.

What this shows:

- **A 4B model cannot reliably rewrite English AI text past these detectors.** Of 34 texts that failed at first, the new code got 2 to pass and the old code got none. That difference is within chance. For polished essays the difference is also within chance.
- **`desklib_deberta` and `roberta_detector` flag rewrites as often as the source.** Nothing tried here changed that.
- **Serious errors fell from 8 to 2 in 20 texts, and small ones did not.** Five of the six fewer errors are in Korean, mostly because the new code returns Korean text unchanged. With 20 texts, even this drop could be chance (Fisher's exact test, p = 0.07). A typical remaining error: "my English was not strong" became "I did not know their dialect well". The automatic check approved every one.
- **Korean improved in kind.** The old code rewrote text that already passed. All six old rewrites that were read had errors: one opened a pope's biography with "Cook:", one mixed in Chinese characters, and three put spaces between words and their particles. The new code returned five of the six unchanged. The sixth kept its claims according to the author, while the fresh reader found a small one missing. Its sentence endings changed from plain to formal.

## What got worse

- Fewer Korean texts pass: 26 instead of 30. The new code returns the original when it finds no rewrite that keeps the meaning.
- More English AI texts come back unchanged: 23 instead of 19.
- In a small check with 4 Chinese and 4 Spanish texts, 3 passed instead of 7, and 5 came back unchanged. Old rewrites had changed or dropped facts in the parts that were read.
- The worker loads one more model for the meaning check. It took part in runs that peaked at 5.6 GB for the Python process, up from 3.0 GB.

## What changed, one step at a time

Tuning part: 27 English AI texts, 16 polished essays, 12 Korean texts. "Fails the meaning check" is the automatic check.

| Step | Passes (en AI / polished / ko) | Fails the meaning check | Seconds per text | Kept |
| :--- | :---: | :---: | :---: | :---: |
| Old code | 2 / 7 / 12 | 16 / 9 / 7 | 12 / 6 / 9 | - |
| New English and Korean prompts, hotter sampling with a `min_p` floor, and no forced rewording | 5 / 7 / 11 | 6 / 0 / 0 | 12 / 5 / 2 | Yes |
| Meaning check that rejects a rewrite and names the lost or invented sentences | 4 / 8 / 11 | 0 / 0 / 0 | 13 / 6 / 2 | Yes |
| Choose candidates by raw score, because 100.0% cannot rank two rewrites | 4 / 8 / 11 | 0 / 0 / 0 | 13 / 6 / 2 | Yes |
| Start each attempt from the source | 4 / 8 / 11 | 0 / 0 / 0 | 13 / 6 / 2 | No gain |
| Three candidates for each of two iterations | 5 / 8 / 12 | 0 / 0 / 0 | 24 / 11 / 3 | No |
| Name the sentences that raise the AI score most | 4 / 7 / 11 | 0 / 0 / 0 | 14 / 6 / 2 | No |

- The first step changed several things together, after single-call tests of each prompt.
- The raw-score step is kept under the protocol's rule on one `roberta_detector` flag (24 instead of 25). That is no evidence of a gain.
- By the same rule, three candidates should have been kept. It gained one text in each of two groups and nearly doubled the time, so the default stays at one. Set `candidates` to 3 to use it.

When both versions had to rewrite the 12 Korean tuning texts, both passed 12. The meaning check failed 5 old rewrites and no new ones. One old rewrite said that Benjamin Harrison beat Cleveland in 1892. He lost. The new code took 17 seconds instead of 8.

## Larger models

Measured on 2026-12-26 on one Cloud Run L4. The models, the rule for choosing one, and the budget were [fixed first](../eval/rewrites-protocol.md#larger-models).

**No larger model passed more often than the 4B model.** Clean passes on the tuning part:

| Model | English AI (27) | Polished essays (16) | Korean AI (12) | Total (55) |
| :--- | :---: | :---: | :---: | :---: |
| Source text | 2 | 1 | 11 | 14 |
| `qwen3.5:4b-q4_K_M` | 4 | 8 | 11 | **23** |
| `gemma3:12b` (worker default) | 3 | 5 | 12 | 20 |
| `gemma4:12b` | 3 | 8 | 11 | 22 |
| `gemma4:26b` | 3 | 4 | 11 | 18 |

`gemma4:12b` was the best of the three larger models, so it ran once on the held-out part. Both 4B versions had already run there.

| Held-out part | | Source text | 4B before #8 | 4B | `gemma4:12b` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| English AI text (39) | Passes the default detectors | 5 | 5 (6% to 27%) | 7 (9% to 33%) | 6 (7% to 30%) |
| | Flagged by `desklib_deberta` | 32 | 33 | 33 | 32 |
| | Flagged by `roberta_detector` | 35 | 35 | 36 | 35 |
| | Returned unchanged | - | 19 | 23 | 26 |
| Polished essays (36) | Passes the default detectors | 6 | 16 (30% to 60%) | 19 (37% to 68%) | 20 (40% to 70%) |
| | Flagged by `desklib_deberta` | 36 | 36 | 36 | 36 |
| | Flagged by `roberta_detector` | 36 | 34 | 36 | 36 |
| | Returned unchanged | - | 10 | 7 | 6 |
| Korean AI text (30) | Passes `slop_heuristics` | 22 | 30 (89% to 100%) | 26 (70% to 95%) | 30 (89% to 100%) |
| | Returned unchanged | - | 0 | 25 | 22 |

Every difference between `gemma4:12b` and the 4B model is within chance. Of the 34 English AI texts that failed at first, `gemma4:12b` got 1 to pass. In Korean it passed all 30 and still left 22 unchanged, which is the largest gap from the 4B model and also too small to be sure of.

### Meaning

Two readers judged the same 20 held-out texts independently, 4B against `gemma4:12b`, in shuffled order.

| A claim was changed, added, or dropped | 4B (10 changed) | `gemma4:12b` (12 changed) |
| :--- | :---: | :---: |
| Author of the code, who had read the 4B texts before | 5 | 7 |
| Fresh reader | 9 | 9 |

They disagreed on 6 of the 22 changed texts, 4 of them from the 4B model. Each time the fresh reader was stricter, usually about a dropped hedge or a small omission. For example, only the fresh reader failed "may be the sole driving force" becoming "will probably be the only thing". **Neither reader found the larger model better at keeping the meaning.**

### Targeting more detectors with a larger model

[Pull request #9](https://github.com/dante01yoon/slop-zero/pull/9) adds `target_detectors`, which keeps rewriting until extra detectors pass too. Tuning part, `gemma4:12b`:

| | Option off | Option on |
| :--- | :---: | :---: |
| Passes the default detectors (English AI / polished) | 3 / 8 | 4 / 6 |
| Flagged by `desklib_deberta` | 25 / 16 | 25 / 15 |
| Flagged by `roberta_detector` | 25 / 16 | 26 / 16 |
| Iterations | 2.7 / 2.3 | 2.9 / 3.0 |

It moved nothing, as with the 4B model.

### What follows

- **Keep the worker's default model.** `gemma4:12b` passed 22 of 55 tuning texts and `gemma3:12b` 20, which is within chance. The Apache-2.0 license of Gemma 4 can still be a reason to switch.
- **Do not add `target_detectors`.** It costs time and had no effect with either model.
- **A larger model or direct targeting is not a way to lower the flags of `desklib_deberta` and `roberta_detector`.** Three models from 12B to 26B, a 4B model, several prompts, and direct targeting did not measurably lower the flags of `desklib_deberta` and `roberta_detector`. The largest drop was `gemma3:12b` on `desklib_deberta`: 20 of 27 English tuning texts flagged instead of 24, within chance, while `roberta_detector` rose from 25 to 26. A detector score can still show which draft to edit.

### How far to trust this

- **Mac and cloud scores agree.** The final 4B rewrites (160 texts) were scored again on the L4 with every detector and the meaning model. The largest difference was 0 after rounding (0.01 points for detectors, 0.0001 for similarity), and no verdict changed.
- **Two runs were discarded and repeated.** The GPU ran out of memory in the first `gemma4:26b` and `target_detectors` runs, and the pipeline then went on without the meaning check. The evaluation now stops when that happens, and since then the worker returns an error instead of an unchecked rewrite. The held-out run came before the repeat, but the repeat did not change which model was best.
- **The prompts and sampling were tuned on the 4B model.** A larger model might do better with its own settings.
- 53 of the 55 `gemma3:12b` rewrites ran with the detectors on the Mac, the other two in the cloud. Times are not comparable between models.
- **Cost:** 1 hour 58 minutes of L4 time, about $2.72 at list prices, including failed and repeated runs. That is run time multiplied by list price, not a bill.

## The meaning check

`worker/core/meaning.py` asks an entailment model, [bge-m3-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/bge-m3-zeroshot-v2.0) (MIT), whether the rewrite supports each source sentence and the source supports each rewritten sentence. At least 80% must hold in both directions. It got 14 of 15 planted changes right and accepted all 55 tuning texts compared with themselves.

It is a filter, not proof. It allows up to one sentence in five to fail, and it approved every changed text above. It runs only where the `worker` extra is installed. Local mode without that extra checks similarity, terms, and numbers only.

## Limits

- No hosted model was measured.
- The two English groups have 39 and 36 held-out texts, so differences of a few texts mean little.
- No commercial detector was tested. These rates say nothing about them.
- The Korean verdict here is `slop_heuristics` alone. The worker also runs `fast_detectgpt` for Korean, which did not fit the memory limit.

## Reproduce

Scores are in [`eval/results/rewrites.csv`](../eval/results/rewrites.csv) and the reading in [`eval/results/rewrites-reading.csv`](../eval/results/rewrites-reading.csv). Some SlopBench sources allow research use only, so the repo stores ids and scores, not texts.

The `target-gemma4-12b` rows need the code from pull request #9. For a larger model, start Ollama with `OLLAMA_NUM_PARALLEL=4` and add `--model gemma4:12b --parallel 4` to `run`.

```bash
OLLAMA_CONTEXT_LENGTH=4096 ollama serve
uv run --extra worker python -m eval.rewrites run --split heldout --name final
uv run --extra worker python -m eval.rewrites score --split heldout --name final
uv run python -m eval.rewrites report --split heldout
```

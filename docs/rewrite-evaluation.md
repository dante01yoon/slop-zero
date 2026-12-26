# Rewrite evaluation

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
| A claim was changed, added, or dropped | **13 of 14** | **5 of 10** |

One reader, an AI agent that also wrote the change, did the reading. It judged every pair before it saw which version was which.

What this shows:

- **A 4B model cannot reliably rewrite English AI text past these detectors.** Of 34 texts that failed at first, the new code got 2 to pass and the old code got none. That difference is within chance. For polished essays the difference is also within chance.
- **`desklib_deberta` and `roberta_detector` flag rewrites as often as the source.** Nothing tried here changed that.
- **Meaning improved, and still needs a human check.** Half of the changed texts still had a changed detail, such as "my English was not strong" becoming "I did not know their dialect well". The automatic check approved all five.
- **Korean improved in kind.** The old code rewrote text that already passed. All six old rewrites that were read had errors: one opened a pope's biography with "Cook:", one mixed in Chinese characters, and three put spaces between words and their particles. The new code returned five of the six unchanged. The sixth kept its claims, but its sentence endings changed from plain to formal.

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

## Targeting more detectors

`target_detectors` lets a request try to satisfy `desklib_deberta`, `roberta_detector`, or `vanguard` as well (English only). Their scores come back in `targets`. They never change `passed`, because they flag human text far more often than the default set.

**With this 4B model the option barely moves those detectors.** Tuning part, both extra detectors targeted:

| Version | Passes the default detectors (en AI / polished) | Flagged by `desklib_deberta` | Flagged by `roberta_detector` | Seconds per text |
| :--- | :---: | :---: | :---: | :---: |
| Option off | 4 of 27 / 8 of 16 | 24 / 16 | 24 / 15 | 13 / 6 |
| First design: target feedback in the prompt | 4 / 3 | 23 / 16 | 25 / 16 | 31 / 27 |
| Default verdict ranked first | - / 4 | - / 16 | - / 16 | - / 19 |
| No target feedback in the prompt (shipped) | 4 / 8 | 25 / 15 | 24 / 15 | 24 / 18 |

The first design cost five passes on the default detectors, so target feedback stays out of the prompt. The option now only decides when to stop and which candidate to keep. It was not run on the held-out part, because the tuning part showed no benefit.

These runs loaded one model at a time (`--unload`) to stay under 10 GB, so their times include reloading. With everything in memory, the process passed that limit.

## The meaning check

`worker/core/meaning.py` asks an entailment model, [bge-m3-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/bge-m3-zeroshot-v2.0) (MIT), whether the rewrite supports each source sentence and the source supports each rewritten sentence. At least 80% must hold in both directions. It got 14 of 15 planted changes right and accepted all 55 tuning texts compared with themselves.

It is a filter, not proof. It allows up to one sentence in five to fail, and it approved the five changed texts above. It runs only where the `worker` extra is installed. Local mode without that extra checks similarity, terms, and numbers only.

## Limits

- One 4B model. Nothing here measures the worker's default 12B model or a hosted model.
- The two English groups have 39 and 36 held-out texts, so differences of a few texts mean little.
- No commercial detector was tested. These rates say nothing about them.
- The Korean verdict here is `slop_heuristics` alone. The worker also runs `fast_detectgpt` for Korean, which did not fit the memory limit.

## Reproduce

Scores are in [`eval/results/rewrites.csv`](../eval/results/rewrites.csv) and the reading in [`eval/results/rewrites-reading.csv`](../eval/results/rewrites-reading.csv). Some SlopBench sources allow research use only, so the repo stores ids and scores, not texts.

```bash
OLLAMA_CONTEXT_LENGTH=4096 ollama serve
uv run --extra worker python -m eval.rewrites run --split heldout --name final
uv run --extra worker python -m eval.rewrites score --split heldout --name final
uv run python -m eval.rewrites report --split heldout
```

# Rewrite evaluation protocol

Fixed on 2026-12-25, after a timed pilot of 7 tuning texts and before any change to the rewriting code.

## Sample

SlopBench 2026 at revision `93c11d6a`. Texts are ordered by a SHA-256 hash of their id, so no score decides what is included. Nothing is dropped for passing already.

| Group | Source | Tuning | Held-out |
| :--- | :--- | :---: | :---: |
| `en_ai` | `en_paired`, AI texts of at most 350 words, equal numbers from each of 14 sources | 28 | up to 42 |
| `en_polished` | `en_grey_toefl`, essays by non-native writers that GPT-4 polished | 16 | 36 |
| `ko_ai` | `multilingual_14`, Korean AI texts | 12 | 30 |

`eval/rewrites.py` builds the sample. The held-out part runs once for the old code and once for the final code.

## Settings

- Rewriter: `qwen3.5:4b-q4_K_M` in Ollama, 4,096-token context, `keep_alive` 0. The seed is the call number within each text.
- Request: `HumanizeRequest` defaults, except where a run name says otherwise.
- Verdict: `slop_heuristics` and `vanguard`, average at most 25% and maximum at most 35%. Korean has only `slop_heuristics` here. The worker's Korean `fast_detectgpt` is left out because it passed the 8 GB memory limit on the test machine.
- Similarity: the MiniLM embedding models that the GPU worker uses.

## Metrics

1. **Clean pass (main metric).** The default verdict passes, no term or multi-digit number is lost or added, and similarity is at least 0.75.
2. Share flagged (35% or more) by `desklib_deberta` and by `roberta_detector`. The loop does not see these unless a run targets them.
3. **Meaning by reading.** From the held-out part, 8 `en_ai`, 6 `en_polished`, and 6 `ko_ai` texts, chosen by the same hash, old and final version in shuffled order. A rewrite fails if it changes, adds, or drops a claim.
4. Texts returned unchanged, iterations, and seconds.

Counts come with 95% Wilson intervals.

## Decision rule

- One change at a time on the tuning part, compared with the best version so far.
- Keep a change if clean passes rise, or if they stay level and a cost or a flag rate falls. Drop it if reading shows more changed claims.
- Thresholds, the sample, and these metrics do not change after this commit.

## Added after the baseline

These additions did not change the sample, the thresholds, or the main metric.

- The report has a column for the meaning check in `worker/core/meaning.py`. Every run was scored with the same model, including the baseline. The final code uses this check to reject rewrites, so its own zero there proves nothing. Only the reading does.
- Korean text that already passes is now returned unchanged, so the default runs say little about Korean rewriting. The `ko-forced` runs set `max_lexical_overlap` to 0.98 to make both versions rewrite.

## Larger models

Fixed on 2026-12-26, before any larger model ran.

- **Question:** does a larger model pass more often, keep the meaning better, or lower the flags of `desklib_deberta` and `roberta_detector`?
- **Models:** `gemma3:12b` (the worker's default), `gemma4:12b`, and `gemma4:26b`. Each uses Ollama's default quantization. The third is dropped first if the budget runs short.
- **Code:** `main` at `aa3cdda`, with the same requests, sample, thresholds, and metrics as above.
- **Where:** the LLM runs in Ollama on one Cloud Run L4. The detectors and the meaning check run on the Mac as before. Several texts are in progress at once, so times are not comparable with the 4B runs.
- **Change before any score was seen:** local memory ran short after 53 of 55 `gemma3:12b` rewrites. Everything now runs in one Cloud Run GPU job, detectors included. Before its scores count, the job rescores the final 4B rewrites (tuning and held-out) that already have Mac scores. If any verdict differs, the 4B results are compared on cloud scores.
- **Best model:** the most clean passes over the 55 tuning texts. A tie goes to fewer texts returned unchanged, then to the smaller model.
- **Held-out part:** the best model runs once. Two 4B versions have already run on this part, so it is no longer untouched. No choice was based on it between those runs and this one.
- **`target_detectors`:** the best model on the English tuning texts, code from pull request #9, both extra detectors targeted, compared with the same model without the option.
- **Reading:** the same 20 held-out texts, the best model against the final 4B version, in shuffled order. Two readers judge them independently with the rule above: the agent that wrote the code, which has read the 4B versions before, and a fresh agent that did not. The report gives both counts and the disagreements.
- **Limit:** $5 or 3 GPU hours in total, idle time included. Unfinished runs are reported as unfinished.

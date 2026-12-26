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

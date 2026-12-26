# Roadmap

Written on 2026-12-25 against commit `5f79d7b`. Sources were opened on that date. "Reported" means the authors' own number. "Measured" means a run in this repo, on an Apple M4 Max with 36 GB of memory.

## Where the project stands

slop-zero has four jobs: find stock phrasing, estimate whether text reads as AI-written, rewrite it, and check that the rewrite kept its meaning. Three problems limit who can use it today.

1. **The default English detectors fail most human writing.** On 280 texts written before ChatGPT, the default set in `.env.example` failed 230 (82%). `fast_detectgpt` alone flagged 207 (74%). Of 20 essays by non-native English writers, 16 failed.
2. **Rewriting needs a cloud GPU.** The Python MCP server stops with an error unless GCP, AWS, or a worker URL is configured. The Rust binary scores text offline but cannot rewrite.
3. **The meaning check is weak.** Embedding similarity stays high when a number, a "may", or a "not" changes. Among 207 AI rewrites of texts containing numbers, 29 dropped at least one number (measured on SlopBench `en_hard`).

### Baseline: English, SlopBench 2026, 280 human and 280 AI texts

A text fails when a detector scores 35% or more. The full tables, method, and per-text scores come with item 1.

| Detector | AUROC | Human texts flagged | AI texts flagged |
| :--- | :---: | :---: | :---: |
| `slop_heuristics` | 0.772 | 0% | 6% |
| `desklib_deberta` | 0.955 | 19% | 89% |
| `roberta_detector` | 0.934 | 28% | 93% |
| `fast_detectgpt` (`gpt2-medium`) | 0.645 | 74% | 76% |
| `perplexity_gate` (`gpt2-medium`) | 0.655 | 87% | 93% |
| Default set, pass rule applied | - | 82% | 98% |

Korean, Chinese, and Spanish need the same work. On SlopBench's small sets, `aigc_detector_zh` flagged 20 of 60 human Chinese texts. The README reports 5% on a different set.

## Order of work

| # | Item | User benefit | Effort | Risk | Done when |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | Replace and calibrate the English detectors | A "fail" stops accusing people | S | The new model may know some test texts | At most 5% of human texts fail on two sets that were not used for calibration |
| 2 | Local mode with any OpenAI-compatible LLM | Works in minutes with no cloud account | M | Small models rewrite poorly | A clean `uvx` install scores text in under a minute and rewrites through a local model |
| 3 | Meaning check with a commitment checklist | Fewer silent changes of fact | M | An extra LLM call per rewrite | Catches planted changes in modality, frequency, and precision that similarity misses |
| 4 | Edit-by-edit suggestions | The writer accepts or rejects each change | M | More UI work for clients | More of the original text survives at equal slop scores; blind readers prefer it |
| 5 | Refit `slop_heuristics` | Better advice where most users start | S | Overfitting to one set | Higher recall on held-out texts with human flags still at most 1% |
| 6 | Calibrate Korean, Chinese, Spanish | Same false-positive promise in all four languages | M | Few licensed human texts | At most 5% of held-out human texts fail per language |
| 7 | Report the degree of AI editing | "Lightly edited" instead of yes or no | M | Easy to misread as proof | Separates human, polished, and generated text on SlopBench `en_hard` |
| 8 | CI and pre-commit check with per-line findings | Docs teams catch stock phrases in review | S | Crowded field | Under 1% of paragraphs flagged in five established docs repos |
| 9 | Detector plugins through Python entry points | Third parties add detectors without a fork | S | An API to keep stable | One outside detector installs with `pip` and appears in `/health` |
| 10 | Editor or browser client | Use while writing | L | Upkeep | Start only when users of items 2 and 8 ask |

S is about a day, M is several days, L is weeks.

### Notes on the design

- **Items 1 and 2 ship with this roadmap** as separate pull requests.
- **Adapters.** `BaseDetector`, `BaseRewriter`, and `ComputeProvider` are already the right seams. Local mode is one more `ComputeProvider`, so the tools and HTTP schema do not change. Entry points (item 9) wait until someone wants to add a detector.
- **Item 3.** The checklist asks a judge to compare modality, frequency, and precision one by one. In [Semantic Audit](https://arxiv.org/abs/2611.37726) it cut false approvals by 24 to 76 points. A free first step, rejecting rewrites that drop a multi-digit number, is part of item 2. An entailment check that needs no extra LLM call now rejects rewrites that lose or invent sentences. [It still approved changed details in 9 of 10 rewrites that a fresh reader checked, 2 of them serious](rewrite-evaluation.md), so the checklist remains open.
- **Item 4.** [Human editors](https://arxiv.org/abs/2604.12770) make self-contained edits, while LLMs scatter changes and shift meaning. Repeated whole-text revision is worse: after 16 rounds, readers chose the revision in [8% of comparisons](https://arxiv.org/abs/2612.40127), and model judges chose it in 69% to 100%. So never let an LLM judge alone pick the best rewrite, and test whether `max_iterations=3` should drop to 1.
- **Item 5.** Measured on the baseline set, sentence rhythm carries most of the signal (AUROC 0.739). The phrase list (0.589), em dashes (0.531), and repeated openers (0.543) add little. In [87,201 texts from before ChatGPT](https://dropslop.ai/research/ai-tells-always-human.html), people used em dashes about six times as often as five current chatbots did. The dash rule should stay a style hint and stop counting toward a score.
- **Item 8.** [vale-ai-tells](https://github.com/tbhb/vale-ai-tells) and [prosode-slop](https://github.com/jordan-gibbs/prosode-slop) already cover English. The opening is Korean, Chinese, and Spanish, plus published false-positive rates.

## Models worth testing

No default rewriter or similarity model changes without a comparison.

| Role | Now | Candidate | License, size | Why | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| English detector | `desklib`, `fakespot` RoBERTa, `gpt2-medium` | [Vanguard](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector), 2026-05 | MIT, 396M | Reported AUROC 0.948 on seven unseen sets, against 0.921 for Desklib and 0.932 for Fakespot | Measured best of 5 candidates; item 1 |
| Rewriter on a GPU VM | `gemma3:12b`, 2025-03, Gemma license, 8.2 GB | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it), 2026-05 | Apache-2.0, 7.7 GB in Ollama | Freer license; 35+ languages reported | **Measured, no gain.** 22 of 55 tuning texts passed, against 20 for `gemma3:12b` and 23 for the 4B model. Keep the default unless the license matters |
| Rewriter on a laptop | none | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), 2026-02 | Apache-2.0, 3.3 GB in Ollama (`q4_K_M`) | Runs beside other apps; 201 languages reported for the family | Used as the local default. Measured: 9 of 12 short rewrites passed the local check, 0 of 2 in Korean |
| Similarity | MiniLM-L6 and multilingual MiniLM-L12 | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), 2025-06 | Apache-2.0, 0.6B | One model for all four languages | Test after item 3; a better embedding still misses a changed "not" |
| Degree of editing | none | [EditLens reproduction on Qwen3-0.6B](https://huggingface.co/reneeice/editlens-qwen3-0.6b-repro), 2026-06 | Apache-2.0, 0.6B, English | [EditLens](https://arxiv.org/abs/2510.03154) reports F1 90.4% on human, AI, and mixed text; the reproduction is separate work | Test for item 7 |

## Research log

### Detection

| Source | Date | Languages | Finding | Use here |
| :--- | :--- | :--- | :--- | :--- |
| [Vanguard at PAN 2026](https://pan.webis.de/clef26/pan26-web/generated-content-analysis.html) | 2026 | en | Its team placed second, with ROC-AUC 0.993 and a false-positive rate of 10.8% | Strong ranking, poor default threshold, so calibrate it |
| [CPD](https://arxiv.org/abs/2611.32778), [code without a license file](https://github.com/BUPT-tyf/CPD) | 2026-11-24 | en | Reported AUROC 94.8% with Falcon-7B | Measured with `gpt2-medium`: 0.917, against 0.645 for Fast-DetectGPT on the same model. Rejected below |
| [Two-sided robustness](https://arxiv.org/abs/2610.18151) | 2026-10-13 | en | Gains under attack vanish when human text is altered too, for example by grammar correction | Test edited human text, not only edited AI text |
| [LAPD](https://arxiv.org/abs/2604.16923), NeurIPS 2026 | 2026-04-18 | not checked | Compares an aligned model with its base model | Needs two models in memory; revisit on the L4 |
| [Luminol-AIDetect](https://arxiv.org/abs/2604.25860) | 2026-04-28 | 18 | Perplexity change under shuffling; reported up to 17x fewer false positives | Candidate for item 6; no code link found |
| [DR-Detect and M3GT-Bench](https://arxiv.org/abs/2612.16010), [data](https://huggingface.co/datasets/luo2466/M3GT-Bench) | 2026-12-10 | 4 | Reported +14.3 points in detection at 5% false positives | Apache-2.0 data for item 6 |
| [KoLing](https://arxiv.org/abs/2610.22940) | 2026-10-16 | ko | 50.9k items; earlier Korean tests reward surface shortcuts | The README's Korean numbers use such an earlier set. No data link found |
| [C-HAT-Bench](https://arxiv.org/abs/2609.32770) | 2026-09-26 | zh | AUROC falls 12% on average when people and AI share the writing | Limit to state for Chinese |

### Slop and style

| Source | Date | Finding | Use here |
| :--- | :--- | :--- | :--- |
| [Measuring AI "Slop" in Text](https://arxiv.org/abs/2509.19163) | 2025-09, v3 2026-10 | "Slop" judgments are partly subjective and follow coherence and relevance | Do not present one number as objective quality |
| [SlopBench, ranking models](https://arxiv.org/abs/2609.33905) | 2026-09-27 | Model rankings change with the weights | Report the parts, not only the total |
| [SlopBench, revision](https://arxiv.org/abs/2612.40127) | 2026-12-24 | Model judges prefer over-revised essays; people do not | Item 4 |
| [Which AI tells were always human?](https://dropslop.ai/research/ai-tells-always-human.html) | 2026-12-12 | Em dashes were a human habit | Item 5 |

### Evaluation data

| Data | License | Use here |
| :--- | :--- | :--- |
| [SlopBench 2026](https://huggingface.co/datasets/sloptotal/slopbench), by the makers of a detector | Mixed; some sources allow research use only | Main set, downloaded at a pinned revision and never copied into this repo |
| [TextSight 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026), by the makers of a detector | CC BY-SA 4.0 | Second set, from another publisher |

### Comparable open-source tools

Stars were read on 2026-12-25.

| Tool | Stars | What it offers | What slop-zero can add |
| :--- | ---: | :--- | :--- |
| [blader/humanizer](https://github.com/blader/humanizer) | 84,400 | Agent skill, no scoring model | Measured scores and meaning checks |
| [im-not-ai](https://github.com/epoko77-ai/im-not-ai) | 7,191 | Korean rewriting skill | An engine that works outside agents |
| [humanize-text](https://github.com/lynote-ai/humanize-text) | 3,298 | CLI, LLM and translation rewriting | Published failure rates |
| [SlopMonster](https://github.com/ItsssssJack/SlopMonster) | 1,463 | Lint, rewrite with a second model, lint again | Four languages, number and URL protection |
| [SlopTotal](https://github.com/pablocaeg/sloptotal) | 329 | 23 engines on CPU, about 10 GB of models | A smaller install that also rewrites |
| [vale-ai-tells](https://github.com/tbhb/vale-ai-tells) | 162 | 137 Vale rule files | Languages other than English |

## Rejected

- **CPD as a second detector.** At a threshold that adds no human flags on the test set, it caught 5 more of 280 AI texts there. On the second set it caught none and flagged 4 more people.
- **[TMR](https://huggingface.co/Oxidane/tmr-ai-text-detector), [Tabularis](https://huggingface.co/tabularisai/ai-text-detection), and [tropa-mini](https://huggingface.co/wasitaigeneratedcom/tropa-mini-ai-text-detector).** Measured AUROC 0.781, 0.926, and 0.974, against 0.991 for Vanguard. TMR and Tabularis report 0.99 on RAID, whose AI texts come from models of 2023 and earlier.
- **[Open Pangram](https://huggingface.co/pangram/editlens_Llama-3.2-3B).** The license is CC BY-NC-SA 4.0, access is gated, and slop-zero is MIT.
- **[Redpen](https://huggingface.co/dempfi/redpen-slop-11m).** Fast span detection, but trained for fiction and roleplay, and CC BY-NC 4.0.
- **Keeping `dipper` as a focus.** The 11B model dates from 2023 and handles English only. It stays available; new work goes to LLM backends.
- **Training our own LoRA or detector now.** Public models already beat the defaults, and there is no held-out human preference data to train toward.
- **Optimizing against commercial detectors.** The goal is better writing. A tool that promises to pass AI text off as human in school or hiring would harm people and would not hold up.

- **Fewer detector flags as a goal of rewriting.** Four models from 4B to 26B, and a loop that targets the detectors directly, [did not measurably lower `desklib_deberta` or `roberta_detector` flags](rewrite-evaluation.md#larger-models). Work on rewriting goes to keeping the meaning (item 3) and to edits the writer approves (item 4).

## What this plan does not know yet

- Rewrite quality with a hosted frontier model. Models from 4B to 26B [did not differ measurably](rewrite-evaluation.md#larger-models).
- The GCP path end to end. No worker VM exists in the projects that could be checked.
- Human preference for any rewrite. All rewrite scores so far come from detectors.
- How detectors treat text that a person wrote and an AI polished. Even after calibration, Vanguard flagged 78 of 91 essays that non-native writers wrote and GPT-4 polished.

# slop-zero

English | [한국어](README.ko.md)

slop-zero finds the phrases that make a draft sound like AI boilerplate. For each one it shows the exact text, the reason, and a suggested fix. It reads English, Korean, Chinese, and Spanish, and the checker runs offline on your machine.

![slop-zero marks 16 phrases in a sample paragraph and lists a reason and a fix for three of them](assets/analyze-example.png)

[![CI](https://github.com/dante01yoon/slop-zero/actions/workflows/ci.yml/badge.svg)](https://github.com/dante01yoon/slop-zero/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![slop-zero MCP server](https://glama.ai/mcp/servers/dante01yoon/slop-zero/badges/score.svg)](https://glama.ai/mcp/servers/dante01yoon/slop-zero)

## Try it

Download the binary for macOS on Apple silicon, then check a sentence:

```bash
curl -L https://github.com/dante01yoon/slop-zero/releases/latest/download/slop-zero-aarch64-apple-darwin.tar.gz | tar xz
./slop-zero analyze "In today's fast-paced world, teams delve into caching."
```

The output lists every match. This is the first of the two:

```json
{
  "start": 0,
  "end": 29,
  "text": "In today's fast-paced world, ",
  "kind": "phrase",
  "severity": "high",
  "reason": "AI cliché phrase: in today's ... world",
  "suggestion": "drop this filler opener and lead with the concrete subject"
}
```

Builds for Intel Macs, Linux (x64 and arm64), and Windows are on the [releases page](https://github.com/dante01yoon/slop-zero/releases/latest). If you have Rust, you can install from source instead:

```bash
cargo install --locked --git https://github.com/dante01yoon/slop-zero slop-zero
```

To check a file, run `slop-zero analyze "$(cat draft.md)"`.

## Use it from your coding agent

**As an MCP server.** Put `slop-zero` on your `PATH`, then add it to Claude Code:

```bash
claude mcp add slop-zero -- slop-zero mcp
```

For other MCP clients, use this configuration:

```json
{
  "mcpServers": {
    "slop-zero": { "command": "slop-zero", "args": ["mcp"] }
  }
}
```

Then ask your agent to check a draft with slop-zero. `evaluate_ai_slop` and `ui_highlights` work offline. `humanize_text` needs a [worker](#add-rewriting-and-model-based-detectors), and without one it waits 180 seconds before it returns an error.

**As a skill.** The skill teaches an agent to write and edit English with fewer of these patterns. It needs no binary:

```bash
npx skills add dante01yoon/slop-zero
```

You can also browse slop-zero on [Glama](https://glama.ai/mcp/servers/dante01yoon/slop-zero), which lists its tools and a quality score.

## Read the reasons, not only the score

The offline checker matches a fixed list of phrases and words, plus em dashes. `ai_slop_pct` is the weighted number of matches per word, capped at 100. A single cliché in a short sentence can score 100, and a plain text written by a model can score 0.

The score measures writing habits. It is not evidence of who wrote a text, so do not use it to accuse a student or reject an applicant.

The phrase lists are in [`rust/src/slop.rs`](rust/src/slop.rs) for English and in [`worker/core/locales.json`](worker/core/locales.json) for the other languages. If a rule flags good writing, [open an issue](https://github.com/dante01yoon/slop-zero/issues) with the sentence.

## Add rewriting and model-based detectors

An optional Python worker adds three trained or statistical detectors and an LLM that rewrites flagged text. The documented setups need an NVIDIA GPU.

> [!WARNING]
> The worker's detectors often fail text that a person wrote, and the default English set does this most of the time in our unpublished tests. A fail does not mean that AI wrote the text. Use the marked phrases to edit, and ignore the verdict.

| | Offline checker | With a worker |
| :--- | :---: | :---: |
| Marked phrases, reasons, and fixes | Yes | Yes |
| Before-and-after comparison | Yes | Yes |
| Model-based detectors | No | Yes |
| Rewriting (`humanize_text`, `rewrite_segment`) | No | Yes |
| Needs a GPU | No | Yes |

The worker's `slop_heuristics` score also considers sentence rhythm, so it differs from the offline score for the same text.

| `COMPUTE_PROVIDER` | Where the worker runs | Setup | Start and stop |
| :--- | :--- | :--- | :--- |
| `http` | Your own machine or any host | [`docker/docker-compose.yml`](docker/docker-compose.yml) or [`railway.toml`](railway.toml) | Manual, or with webhooks |
| `gcp` | GCP Spot VM (NVIDIA L4) | [`infra/terraform/`](infra/terraform/) | Automatic |
| `aws` | AWS EC2 GPU instance | [`infra/aws-terraform/`](infra/aws-terraform/) | Automatic |

The worker's HTTP API has been run end to end on an Apple M4 Max. **The GCP and AWS GPU deployments have not been tested end to end.**

<details>
<summary><strong>Set up a worker on GCP</strong></summary>

You need a Google Cloud project with a quota of at least one `NVIDIA_L4_GPUS`, plus [`gcloud`](https://cloud.google.com/sdk/docs/install), [`terraform`](https://developer.hashicorp.com/terraform/install) 1.6 or later, and [`uv`](https://docs.astral.sh/uv/).

These commands create resources that Google bills to you. We estimate $0.25 to $0.35 per hour while the VM runs and $8 to $10 per month for the disk.

1. Copy the example variables. Set `project_id`, `repo_url`, `api_key`, and `allowed_cidrs` in the copy.

   ```bash
   cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
   ```

2. Create the VM.

   ```bash
   make tf-init
   make tf-apply
   ```

3. Create `.env`. Copy `local_env_snippet` from `terraform -chdir=infra/terraform output` into it, and set `SLOP_ZERO_API_KEY` to your `api_key`.

   ```bash
   cp .env.example .env
   make install-proxy
   ```

4. Point your MCP client at the Python proxy, which starts the VM when a tool needs it.

   ```json
   {
     "mcpServers": {
       "slop-zero": {
         "command": "uv",
         "args": ["run", "--directory", "/absolute/path/to/slop-zero", "slop-zero-mcp"]
       }
     }
   }
   ```

The VM turns itself off after `idle_shutdown_minutes`. To delete everything, run `make tf-destroy`.

</details>

<details>
<summary><strong>MCP tools and HTTP endpoints</strong></summary>

| MCP Tool | HTTP Endpoint | Description |
| :--- | :--- | :--- |
| `evaluate_ai_slop` | `POST /v1/evaluate` | Scores text with the detectors for its language and returns each score, pass or fail, and feedback. A fail is not evidence of AI authorship |
| `humanize_text` | `POST /v1/humanize` | Rewrites text, scores it again, and repeats until it passes or runs out of iterations |
| `suggest_deslop_edits` | `POST /v1/suggest-edits` | Returns word and phrase replacements and structural suggestions |
| `rewrite_segment` | `POST /v1/rewrite-segment` | Rewrites one paragraph, using the surrounding text as context |
| `worker_status` | `GET /v1/status` | Reports the worker's state, loaded detectors, and time until shutdown |
| `wake_worker` | — | Starts the VM before a batch of work |
| `stop_worker` | `POST /v1/shutdown` | Stops the VM |

This request rewrites a paragraph:

```bash
curl -X POST "$WORKER_BASE_URL/v1/humanize" \
  -H "Authorization: Bearer $SLOP_ZERO_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text": "AI plays a pivotal role in our workflows.", "mode": "natural", "preserve_terms": ["MCP"]}'
```

Responses include character offsets, so an editor can highlight the text without computing a diff. The values here are illustrative:

```json
"highlights": {
  "slop_spans_before": 4,
  "slop_spans_after": 0,
  "changed_ratio": 0.64,
  "as_is_slop_spans": [
    {
      "start": 0, "end": 37,
      "text": "In today's fast-paced digital world, ",
      "kind": "phrase", "severity": "high",
      "reason": "AI cliché phrase: in today's ... world",
      "suggestion": "drop this filler opener completely and start with the concrete subject"
    }
  ],
  "to_be_slop_spans": [],
  "as_is_diff": [{ "op": "replace", "start": 0, "end": 37, "text": "..." }],
  "to_be_diff": [{ "op": "replace", "start": 0, "end": 18, "text": "Engineering teams " }]
}
```

</details>

<details>
<summary><strong>Detectors, rewriters, and architecture</strong></summary>

| Detector | What it is |
| :--- | :--- |
| `slop_heuristics` | Phrase list, em-dash count, sentence-length variation, and repeated openers |
| `desklib_deberta` | [`desklib/ai-text-detector-v1.01`](https://huggingface.co/desklib/ai-text-detector-v1.01), English |
| `roberta_detector` | [`fakespot-ai/roberta-base-ai-text-detection-v1`](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1), English |
| `aigc_detector_zh` | [`yuchuantian/AIGC_detector_zhv3`](https://huggingface.co/yuchuantian/AIGC_detector_zhv3), Chinese |
| `fast_detectgpt` | Token predictability under `gpt2-medium`, or `Qwen/Qwen2.5-1.5B` for Korean and Spanish |

After each rewrite, the worker checks similarity to the original and confirms that code, URLs, and `preserve_terms` survived. Anything lost appears in `missing_terms` and fails the run.

Set `rewriter` to `high_entropy_llm` (the default), `llm`, `dipper` (English only), or `lora`. No LoRA adapter has been trained yet. The scripts in [`train/`](train/README.md) are experimental.

To add a cloud provider, subclass `ComputeProvider` in [`proxy/providers/base.py`](proxy/providers/base.py) and register it in `proxy/client.py`.

The diagram shows the GCP setup. Its wake times are estimates.

![Diagram of the MCP proxy, the GPU worker, and its detectors](assets/architecture.jpg)

</details>

## How well the worker does

**Rewriting removes clichés. It does not reliably change what trained classifiers say, and those classifiers also fail human writing.** None of the three AI-written English samples passed every detector after a rewrite. A pass needs an average of 25% or less and no detector above 35%.

| Sample | `slop_heuristics` | `desklib_deberta` | `roberta_detector` | `fast_detectgpt` | Similarity | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AI blog post | 79.8 → 21.4 | 100.0 → 98.1 | 100.0 → 6.6 | 3.6 → 0.9 | 0.80 | No |
| AI academic | 73.1 → 8.4 | 100.0 → 99.8 | 100.0 → 99.1 | 10.3 → 1.8 | 0.93 | No |
| AI email | 51.6 → 0.0 | 100.0 → 67.0 | 100.0 → 99.5 | 5.2 → 1.4 | 0.83 | No |
| Human baseline | 18.4 → 23.4 | 7.0 → 5.3 | 11.9 → 7.2 | 4.3 → 0.3 | 0.90 | Yes |

Measured on 2026-12-21 with `gemma3:12b` in one run on an Apple M4 Max. To repeat it with a worker environment and Ollama running, use `uv run slop-zero-eval --samples eval/samples.jsonl`.

- **One human sample is not a false-positive test.** It passed here, but the default English detectors often fail other human-written text.
- **Commercial detectors still flag rewritten text.** Two rewrites of one post both scored 99.8% AI on Solvely, the same as the original ([original](assets/solvely-before.png), [first rewrite](assets/solvely-after.png), [second rewrite](assets/solvely-entropy-test.png)).
- **`fast_detectgpt` did not separate AI from human text** on these English samples, so it pulls the average down.
- **Long documents are only partly scored.** The model-based detectors read the first 512 to 768 tokens.

In Korean, Chinese, and Spanish, the worker also flagged human writing. These are its false-positive rates on 60 human-written texts per language, measured on 2026-12-21 and separate from the texts used to set thresholds:

| Language | Human text wrongly flagged | Source of the texts |
| :--- | :---: | :--- |
| Korean | 13% | [KatFish](https://github.com/Shinwoo-Park/KatFishNet) student essays |
| Chinese | 5% | Chinese part of [M4GT](https://huggingface.co/datasets/Jinyan1/COLING_2025_MGT_multingual) |
| Spanish | 17% | [AuTexTification 2023](https://huggingface.co/datasets/symanto/autextification2023) |

Expect different rates on other genres. We have not measured a false-positive rate for the offline checker.

## Develop

```bash
make install-proxy                                 # Python dependencies without PyTorch
make test                                          # Python tests
uv run ruff check .
cargo test --locked --manifest-path rust/Cargo.toml
```

## License

[MIT](LICENSE)

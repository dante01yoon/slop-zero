<p align="center">
  <img src="assets/hero-banner.jpg" alt="slop-zero — On-Demand Spot GPU AI-Slop Evaluator & Humanizer" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-38BDF8.svg?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Interface-MCP%20%2B%20HTTP%20API-6366F1.svg?style=flat-square" alt="MCP + HTTP API" />
  <img src="https://img.shields.io/badge/Infra-Terraform%20%2B%20GCP%20Spot%20L4-F59E0B.svg?style=flat-square" alt="Terraform + GCP Spot L4" />
</p>

<p align="center">
  <strong>Zero local compute. Zero idle GPU billing. Multi-detector scored.</strong><br />
  An open-source, headless English AI-slop evaluator &amp; humanizer built for AI agents (MCP) and backend services (HTTP API), powered by an auto-waking, auto-sleeping GCP Spot NVIDIA L4 VM.
</p>

---

## Visual Preview

| Real AI Detector Catch (`99.8% AI`) | As-Is Red Slop &amp; To-Be Green Diff |
| :---: | :---: |
| ![Hook](assets/preview-1-hook.jpg) | ![Highlights](assets/preview-2-highlights.jpg) |
| **One 278-word post, detector-guided rewrite** ([full benchmark](#offline-multi-detector-benchmark)) | **One-Command Skill &amp; Open-Source CLI** |
| ![Benchmark](assets/preview-3-benchmark.jpg) | ![CTA](assets/preview-4-cta.jpg) |

> Open [`web/index.html`](web/index.html) locally in any browser to try the interactive 21st.dev-style As-Is / To-Be highlight viewer, or watch the promo clip at [`assets/slop-zero-promo.mp4`](assets/slop-zero-promo.mp4).

---

## Why `slop-zero`?

Most rewriting tools either burn your laptop's RAM/battery, charge per-word SaaS markups, or overfit to a single prompt/detector until the prose falls apart.

`slop-zero` takes an infrastructure-first approach:

- **Zero Local Compute** — Your machine runs only a featherweight MCP proxy (`httpx` + `mcp`). No local PyTorch, HuggingFace weights, or GPU required.
- **Pay-Only-When-Awake Spot GPU** — Models stay cached on an 80 GB persistent SSD attached to a **GCP Spot L4 VM** (`g2-standard-4`). When idle, the VM is `STOPPED` (**$0/hr GPU**). On the next MCP/API call, the proxy wakes it automatically (~60 s cold start, 1–3 s warm), and a host systemd watchdog powers it off after 10 minutes of inactivity.
- **4-Detector Ensemble (Anti-Overfitting)** — Every draft is scored across **four independent English detectors** (two transformer classifiers, one zero-shot token-curvature detector, and a stylometric slop analyzer). Specific failure signals are injected into the next rewrite pass while a semantic similarity guard and code/URL locker protect factual accuracy.
- **Reproducible Open-Source Infra** — Provision the entire GCP stack in one command with `terraform apply` and tear down every resource cleanly with `terraform destroy`.

---

## Architecture

<p align="center">
  <img src="assets/architecture.jpg" alt="slop-zero Architecture" width="100%" />
</p>

### Multi-Detector Ensemble

| Detector | Method | Signal Captured |
| :--- | :--- | :--- |
| **`desklib_deberta`** | `desklib/ai-text-detector-v1.01` (DeBERTa-v3) | High-accuracy English AI phrasing & discourse patterns (RAID top tier) |
| **`roberta_detector`** | `fakespot-ai/roberta-base-ai-text-detection-v1` | Cross-architecture verification against RoBERTa decision boundaries |
| **`fast_detectgpt`** | Zero-shot conditional probability curvature (`gpt2-medium`) | Language-model token predictability without supervised overfitting |
| **`slop_heuristics`** | Deterministic lexicon & stylometry engine | Cliché words/phrases (*delve, tapestry, pivotal, in conclusion*), em-dash overuse, sentence-length burstiness (CV), and opener repetition |

Every rewrite pass is also checked by a **Similarity & Divergence Guard** (`sentence-transformers/all-MiniLM-L6-v2` semantic band `min_similarity..max_similarity` + 3-gram `max_lexical_overlap` cap to push fresher wording) and **Segment Locking** (code blocks, inline code, URLs, and user-specified `preserve_terms` are checked after every rewrite; anything lost is listed in `missing_terms` and fails the run).

---

## Provider-Agnostic Shared Interface (Any Cloud, One Contract)

Regardless of where you host the GPU/CPU worker — **GCP Spot VM, AWS EC2, Railway, Render, Fly.io, RunPod, Azure, or local Docker** — every provider plugs into the **exact same common interface** and exposes the **exact same MCP tools, HTTP API endpoints, and UI Highlight JSON schema** with zero code changes in your agent or frontend:

- **Common Provider Contract**: [`proxy/providers/base.py`](proxy/providers/base.py) (`ComputeProvider`: `describe()`, `start()`, `stop()`) and [`rust/src/cloud.rs`](rust/src/cloud.rs) (`CloudConfig`).
- **Switch providers with one env var (`COMPUTE_PROVIDER`)**:

| Provider | `COMPUTE_PROVIDER` | Deploy Template | Auto-Wake / Stop |
| :--- | :---: | :--- | :--- |
| **GCP Spot GPU (NVIDIA L4)** | `gcp` | [`infra/terraform/`](infra/terraform/) | Automatic via `gcloud` + systemd idle shutdown |
| **AWS EC2 Spot GPU (L4 / A10G)** | `aws` | [`infra/aws-terraform/`](infra/aws-terraform/) | Automatic via `aws ec2` + systemd idle shutdown |
| **Railway / Render / Fly.io / RunPod / Self-Hosted** | `http` | [`railway.toml`](railway.toml) or [`docker/docker-compose.yml`](docker/docker-compose.yml) | Direct `WORKER_BASE_URL` (+ optional start/stop webhooks) |
| **Zero-Cloud Local Rust Engine** | `local` | [`rust/`](rust/) (`cargo build --release`) | Instant `<1ms` local slop analysis &amp; As-Is/To-Be highlights |

Want to plug in Modal, Azure, or Lambda Labs? Subclass `ComputeProvider` (~40 lines) in `proxy/providers/` and register it in `proxy/client.py` — every MCP client, HTTP caller, and UI immediately works unchanged.

### Native Rust Binary (Zero Local Python)

```bash
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/slop-zero analyze "In today's fast-paced world, teams delve into caching."
./rust/target/release/slop-zero mcp   # Native JSON-RPC 2.0 MCP server over stdio
```

---

## Quickstart

### 1. Prerequisites
- A Google Cloud project with `NVIDIA_L4_GPUS` (or `GPUS_ALL_REGIONS`) quota `>= 1`
- [`gcloud`](https://cloud.google.com/sdk/docs/install) authenticated (`gcloud auth login` & `gcloud auth application-default login`)
- [`terraform >= 1.6`](https://developer.hashicorp.com/terraform/install) and [`uv`](https://docs.astral.sh/uv/)

### 2. Provision the GCP Spot GPU Worker (Terraform)

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
# Edit terraform.tfvars: set project_id, repo_url, api_key, and allowed_cidrs (your IP/32)

make tf-init
make tf-apply
```

On first boot, the Spot VM pulls the Docker image, Ollama model (`gemma3:12b` by default), and HuggingFace detector weights onto its persistent disk, then powers itself off after `idle_shutdown_minutes`.

> To remove every provisioned resource cleanly at any time, run `make tf-destroy`.

### 3. Configure the Lightweight Local MCP Proxy

```bash
cp .env.example .env
# Copy the `local_env_snippet` from `terraform -chdir=infra/terraform output` into .env
# and set SLOP_ZERO_API_KEY to match terraform.tfvars

make install-proxy
```

### 4. Connect to Your AI Agent (Claude Code / Cursor / Antigravity)

Add `slop-zero` to your MCP client configuration:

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

Or install the bundled agent skill (`skills/slop-zero/SKILL.md`) for direct low-slop English writing and optional MCP verification:

```bash
npx skills add dante01yoon/slop-zero
```

### 5. Or Call the HTTP API Directly

```bash
curl -X POST "http://<VM_IP>:8765/v1/humanize" \
  -H "Authorization: Bearer $SLOP_ZERO_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "In today'\''s fast-paced digital world, AI plays a pivotal role in transforming workflows...",
    "mode": "natural",
    "intensity": "balanced",
    "preserve_terms": ["MCP", "Terraform"],
    "max_iterations": 3
  }'
```

---

## MCP Tools & HTTP Endpoints

| MCP Tool | HTTP Endpoint | Description |
| :--- | :--- | :--- |
| `evaluate_ai_slop` | `POST /v1/evaluate` | Scores English text across all 4 detectors and returns per-detector `%`, pass/fail, and actionable feedback |
| `humanize_text` | `POST /v1/humanize` | Runs Evaluate → (2-stage Deconstruct/Rebuild) → Score → Similarity/Overlap Guard loop (`min_similarity`, `max_similarity`, `max_lexical_overlap`, `restructure`) |
| `suggest_deslop_edits` | `POST /v1/suggest-edits` | Returns concrete low-slop word/phrase replacements and structural rewrite suggestions |
| `rewrite_segment` | `POST /v1/rewrite-segment` | Rewrites a single flagged paragraph with surrounding context and targeted detector feedback |
| `worker_status` | `GET /v1/status` | Reports GCP Spot VM state, loaded detectors, and seconds remaining before auto-shutdown |
| `wake_worker` | — | Pre-warms the Spot GPU VM before starting a batch of writing tasks |
| `stop_worker` | `POST /v1/shutdown` | Immediately powers off the Spot VM to stop GPU billing |

<details>
<summary><strong>Example JSON Response (<code>humanize_text</code>, illustrative values)</strong></summary>

```json
{
  "text": "Cloud tools change how engineering teams ship software...",
  "passed": true,
  "iterations_used": 2,
  "semantic_similarity": 0.91,
  "missing_terms": [],
  "before": {
    "passed": false,
    "avg_ai_pct": 86.4,
    "max_ai_pct": 94.2,
    "detectors": {
      "slop_heuristics":  { "ai_pct": 78.0, "passed": false },
      "desklib_deberta":  { "ai_pct": 94.2, "passed": false },
      "roberta_detector": { "ai_pct": 89.1, "passed": false },
      "fast_detectgpt":   { "ai_pct": 84.3, "passed": false }
    }
  },
  "after": {
    "passed": true,
    "avg_ai_pct": 17.6,
    "max_ai_pct": 23.4,
    "detectors": {
      "slop_heuristics":  { "ai_pct": 10.5, "passed": true },
      "desklib_deberta":  { "ai_pct": 16.2, "passed": true },
      "roberta_detector": { "ai_pct": 20.3, "passed": true },
      "fast_detectgpt":   { "ai_pct": 23.4, "passed": true }
    }
  }
}
```

</details>

---

## UI/UX Highlight Metadata (As-Is Red Slop & To-Be Diff)

Every `/v1/evaluate`, `/v1/humanize`, and `/v1/rewrite-segment` response includes exact character-offset metadata (`slop_spans` and `highlights`) so any web editor can render side-by-side **As-Is red slop highlights (with hover tooltips)** and **To-Be green replacement highlights** without client-side diffing:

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

---

## Languages

English, Korean, Chinese, and Spanish are supported. The language is detected automatically; pass `lang` (`en`, `ko`, `zh`, `es`) to override it. Text in any other language is treated as English, so its scores mean nothing.

| Language | Detectors used | AUROC | Human text flagged | AI text flagged |
| :--- | :--- | :---: | :---: | :---: |
| Korean | `slop_heuristics`, `fast_detectgpt` (`Qwen/Qwen2.5-1.5B`) | 0.96 | 13% | 95% |
| Chinese | `slop_heuristics`, `aigc_detector_zh` (`yuchuantian/AIGC_detector_zhv3`) | 0.98 | 5% | 93% |
| Spanish | `slop_heuristics`, `fast_detectgpt` (`Qwen/Qwen2.5-1.5B`) | 0.92 | 17% | 88% |

Measured on 2026-12-21 with 60 human and 60 AI texts per language that were not used to set the thresholds: [KatFish](https://github.com/Shinwoo-Park/KatFishNet) student essays, the Chinese part of [M4GT](https://huggingface.co/datasets/Jinyan1/COLING_2025_MGT_multingual), and [AuTexTification 2023](https://huggingface.co/datasets/symanto/autextification2023). Expect different numbers on other genres and newer models.

- **A rewrite can still be flagged.** With `gemma3:12b`, one of the three non-English samples in `eval/samples.jsonl` passed. The Chinese rewrite kept its meaning and lost its clichés, and `aigc_detector_zh` still scored it 99.96%.
- **`dipper` is English only** and is rejected for other languages.
- **First use is slower.** The models for these languages load on the first request that needs them, about 4 GB of downloads in total.
- **Clichés for these languages live in [`worker/core/locales.json`](worker/core/locales.json)**, which the Python worker and the Rust binary share.

---

## Pluggable Rewriter Backends &amp; Custom QLoRA/DPO Fine-Tuning

Users can pick (or extend via [`BaseRewriter`](worker/rewriters/base.py)) how text is rewritten per request (`rewriter` + Best-of-N `candidates`). A fifth detector, `perplexity_gate`, is configured on the worker rather than per request: add it to `ENABLED_DETECTORS`.

| Rewriter Backend | `rewriter` | How It Works | Best For |
| :--- | :---: | :--- | :--- |
| **High-Entropy LLM** | `high_entropy_llm` | Ollama/vLLM with `temp >= 1.15`, `frequency_penalty`, `presence_penalty` + Best-of-N | Default zero-training perplexity perturbation |
| **Standard LLM** | `llm` | Standard Ollama/vLLM chat completion | Fast light polish |
| **DIPPER Paraphraser** | `dipper` | `kalpeshk2011/dipper-paraphraser-xxl` (`lex_diversity`, `order_diversity`) | Strong structural &amp; lexical reordering |
| **Custom Humanizer LoRA** | `lora` | Your own QLoRA + DPO adapter trained via [`train/`](train/README.md) | Experimental: no adapter has been trained or benchmarked yet |

<p align="center">
  <img src="assets/finetune-pipeline.jpg" alt="slop-zero Humanizer QLoRA + DPO Fine-Tuning Pipeline" width="100%" />
</p>

See [`train/README.md`](train/README.md) for the complete 4-step QLoRA + DPO training guide (estimated `~$0.60` on 1× NVIDIA L4 Spot GPU).

---

## Offline Multi-Detector Benchmark

Evaluate prompt or model changes quantitatively across sample documents:

```bash
uv run slop-zero-eval --samples eval/samples.jsonl
```

Measured on 2026-12-21 with the default settings and `gemma3:12b` (one run on an Apple M4 Max, not an L4). Lower is more human-like; a pass needs average ≤ 25% and every detector ≤ 35%.

| Sample | `slop_heuristics` | `desklib_deberta` | `roberta_detector` | `fast_detectgpt` | Similarity | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AI blog post | 79.8 → 21.4 | 100.0 → 98.1 | 100.0 → 6.6 | 3.6 → 0.9 | 0.80 | No |
| AI academic | 73.1 → 8.4 | 100.0 → 99.8 | 100.0 → 99.1 | 10.3 → 1.8 | 0.93 | No |
| AI email | 51.6 → 0.0 | 100.0 → 67.0 | 100.0 → 99.5 | 5.2 → 1.4 | 0.83 | No |
| Human baseline | 18.4 → 23.4 | 7.0 → 5.3 | 11.9 → 7.2 | 4.3 → 0.3 | 0.90 | Yes |

### Known limitations

- **It removes clichés reliably; it does not reliably beat trained classifiers.** None of the three AI samples passed all detectors above.
- **Commercial detectors still flag the output.** Prompt-only rewrites scored 94–99.8% AI on Solvely's detector, even when the local classifiers passed.
- **`fast_detectgpt` with `gpt2-medium` did not separate AI from human text** on these samples (AI 3.6–10.3%, human 4.3%), so it pulls the average down.
- **Long documents are only partly scored.** The transformer detectors read the first 512–768 tokens.
- **The GCP and AWS GPU deployments have not been tested end to end.** Wake-time and cost figures are estimates.

---

## Cost Profile (Approximate)

| State | Resource | Est. Cost |
| :--- | :--- | :--- |
| **Idle (VM Stopped)** | 80 GB `pd-balanced` disk (cached Docker + LLM + detectors) | **~$8–10 / month** ($0/hr GPU) |
| **Active (Awake)** | `g2-standard-4` Spot VM (1× NVIDIA L4 24 GB) | **~$0.25–0.35 / hour** |

---

## Project Layout

```text
slop-zero/
├── assets/                 # README hero banner & architecture diagram
├── worker/                 # Runs on GCP Spot GPU VM (FastAPI + 4 detectors + watchdog)
├── proxy/                  # Lightweight local MCP proxy (auto-wake & GCP VM control)
├── docker/                 # GPU Dockerfile & docker-compose.yml (Ollama + Worker)
├── infra/terraform/        # Reproducible GCP Spot L4 VM + systemd idle-shutdown
├── eval/                   # Multi-detector Before/After % benchmark harness
├── rust/                   # Local CLI & MCP binary
├── train/                  # Experimental QLoRA + DPO scripts
├── tests/                  # Fast, dependency-light pytest suite
└── .github/workflows/      # CI (Ruff, Pytest, Rust tests, Docker build, Terraform validate)
```

---

## Development & Testing

```bash
make install-proxy   # Lightweight local deps (no PyTorch)
make test            # Run pytest suite
uv run ruff check .  # Lint check
```

## License

MIT — see [LICENSE](LICENSE).

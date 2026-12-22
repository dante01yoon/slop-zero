# Custom Humanizer QLoRA + DPO Fine-Tuning Guide

Prompting a frontier RLHF model alone can pass supervised classifiers (`desklib_deberta`, `roberta_detector`), but perplexity-based commercial detectors (ZeroGPT, Turnitin, Solvely) still detect the underlying RLHF token distribution.

Fine-tuning a **7B–12B QLoRA + DPO adapter** on real human writing is meant to shift the model's token probability distribution toward natural human prose — on **1× NVIDIA L4 Spot GPU in an estimated ~1.5 hours for ~$0.60**.

> **Status: experimental.** These scripts have not been run end to end yet, and no adapter has been benchmarked.

![Humanizer QLoRA + DPO Fine-Tuning Pipeline](../assets/finetune-pipeline.jpg)

---

## How It Works (Mermaid)

```mermaid
flowchart LR
    A["Real Human Corpus<br/>(3k-5k Essays / Blogs / HN)"] --> B["Chosen:<br/>Original Human Text"]
    A --> C["LLM Reverse-Polish<br/>(build_dataset.py)"]
    C --> D["Input & Rejected:<br/>Smooth AI-Style Prose"]
    B --> E["Unsloth QLoRA SFT + DPO<br/>(1x L4 Spot · ~1.5h · ~$0.60)"]
    D --> E
    E --> F["Export LoRA / GGUF<br/>(ollama create slop-zero-humanizer)"]
    F --> G["Plug into slop-zero<br/>(rewriter='lora' + LORA_MODEL)"]
```

---

## Step-by-Step

### 1. Collect Real Human English Passages
Prepare `human.jsonl` with 2,000–5,000 genuine human-written passages (150–400 words each — e.g., your own past blog posts, public domain essays, technical postmortems, Hacker News / Substack exports):
```json
{"text": "Our deploy script broke twice on Friday because staging ran out of disk..."}
```

### 2. Generate Paired `(AI-Polished -> Real Human)` SFT & DPO Data
```bash
python train/build_dataset.py \
  --input human.jsonl \
  --out-dir train/data \
  --base-url http://127.0.0.1:11434/v1 \
  --model gemma3:12b
```

### 3. Train QLoRA (SFT + DPO) on 1× NVIDIA L4 Spot GPU (24 GB VRAM)
```bash
pip install unsloth trl datasets accelerate bitsandbytes

python train/train_humanizer_lora.py \
  --base-model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --sft-data train/data/sft.jsonl \
  --dpo-data train/data/dpo.jsonl \
  --out-dir train/out/slop-zero-humanizer \
  --export-gguf
```

### 4. Plug Your Custom Model Directly Into `slop-zero`
```bash
# Load into Ollama on your GPU worker VM
cd train/out/slop-zero-humanizer/gguf
ollama create slop-zero-humanizer -f Modelfile

# Set in .env on your worker
LORA_MODEL=slop-zero-humanizer
```

Then call `humanize_text(..., rewriter="lora", candidates=2)` via MCP or HTTP API!

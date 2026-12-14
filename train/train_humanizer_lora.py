"""Train a custom slop-zero Humanizer QLoRA + DPO adapter on a single 24GB GPU (e.g. GCP/AWS Spot L4).

Requirements on GPU VM:
    pip install unsloth trl datasets accelerate bitsandbytes

Usage:
    python train/train_humanizer_lora.py \
      --base-model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
      --sft-data train/data/sft.jsonl \
      --dpo-data train/data/dpo.jsonl \
      --out-dir train/out/slop-zero-humanizer \
      --export-gguf
"""

from __future__ import annotations

import argparse
from pathlib import Path


def train(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer

    PatchDPOTrainer()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Supervised Fine-Tuning (AI-polished -> Real Human Original)
    if args.sft_data and Path(args.sft_data).exists():
        sft_ds = load_dataset("json", data_files=str(args.sft_data), split="train")

        def _fmt_sft(example: dict) -> dict:
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
            return {"text": text}

        sft_ds = sft_ds.map(_fmt_sft)
        sft_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=sft_ds,
            args=SFTConfig(
                output_dir=str(out_dir / "sft"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                num_train_epochs=args.sft_epochs,
                learning_rate=2e-4,
                bf16=True,
                logging_steps=10,
                save_strategy="epoch",
            ),
        )
        sft_trainer.train()

    # Stage 2: DPO (Chosen = Real Human Prose, Rejected = Smooth AI-Polished Prose)
    if args.dpo_data and Path(args.dpo_data).exists():
        dpo_ds = load_dataset("json", data_files=str(args.dpo_data), split="train")
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            train_dataset=dpo_ds,
            args=DPOConfig(
                output_dir=str(out_dir / "dpo"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                num_train_epochs=args.dpo_epochs,
                learning_rate=5e-5,
                beta=0.1,
                bf16=True,
                logging_steps=10,
            ),
        )
        dpo_trainer.train()

    # Save LoRA adapter
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter -> {adapter_dir}")

    # Optional: export Q4_K_M GGUF for Ollama (`ollama create slop-zero-humanizer -f Modelfile`)
    if args.export_gguf:
        gguf_dir = out_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
        modelfile = gguf_dir / "Modelfile"
        modelfile.write_text(
            "FROM ./unsloth.Q4_K_M.gguf\n"
            "PARAMETER temperature 0.9\n"
            "PARAMETER min_p 0.06\n"
            "PARAMETER repeat_penalty 1.12\n",
            encoding="utf-8",
        )
        print(f"Exported GGUF + Ollama Modelfile -> {gguf_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a custom slop-zero Humanizer LoRA + DPO model.")
    parser.add_argument("--base-model", default="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")
    parser.add_argument("--sft-data", default="train/data/sft.jsonl")
    parser.add_argument("--dpo-data", default="train/data/dpo.jsonl")
    parser.add_argument("--out-dir", default="train/out/slop-zero-humanizer")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    parser.add_argument("--export-gguf", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

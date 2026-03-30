from __future__ import annotations

from pathlib import Path

from nl_news_lora.settings import settings


def run_train(
    *,
    train_path: Path | None = None,
    val_path: Path | None = None,
    output_dir: Path | None = None,
    epochs: float = 1.0,
    batch_size: int = 2,
    learning_rate: float = 2e-4,
) -> None:
    """LoRA SFT on JSONL train/val files. Requires [train] extras."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        raise SystemExit(
            "Training requires optional deps. Install: pip install -e '.[train]'"
        ) from e

    root = settings.project_root
    train_path = train_path or (root / settings.processed_dir / "train.jsonl")
    val_path = val_path or (root / settings.processed_dir / "val.jsonl")
    output_dir = output_dir or (root / settings.adapter_path)
    base = settings.base_model

    if not train_path.is_file():
        raise SystemExit(f"Missing {train_path}. Run: nl-news-lora export (or nl-news-lora seed-jsonl)")

    ds = load_dataset("json", data_files={"train": str(train_path)})
    train_ds = ds["train"]
    val_ds = None
    if val_path.is_file() and val_path.stat().st_size > 5:
        v = load_dataset("json", data_files=str(val_path))
        val_ds = v["train"]

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float32
    if torch.backends.mps.is_available():
        device_map = None
        torch_dtype = torch.float16
    elif torch.cuda.is_available():
        device_map = "auto"
        torch_dtype = torch.float16
    else:
        device_map = None

    model = AutoModelForCausalLM.from_pretrained(
        base,
        trust_remote_code=True,
        dtype=torch_dtype,
        device_map=device_map,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config)

    def format_example(example: dict) -> str:
        messages = [
            {
                "role": "user",
                "content": example["instruction"] + "\n\n" + example["input"],
            },
            {"role": "assistant", "content": example["output"]},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    train_ds = train_ds.map(lambda x: {"text": format_example(x)})
    cols_drop = [c for c in train_ds.column_names if c != "text"]
    if cols_drop:
        train_ds = train_ds.remove_columns(cols_drop)
    if val_ds is not None and len(val_ds) > 0:
        val_ds = val_ds.map(lambda x: {"text": format_example(x)})
        cols_v = [c for c in val_ds.column_names if c != "text"]
        if cols_v:
            val_ds = val_ds.remove_columns(cols_v)
    else:
        val_ds = None

    sft_args = SFTConfig(
        output_dir=str(output_dir.parent / "sft_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds is not None else "no",
        load_best_model_at_end=bool(val_ds),
        report_to="none",
        fp16=False,
        bf16=False,
        dataset_text_field="text",
        max_length=settings.max_seq_length,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter to {output_dir}")

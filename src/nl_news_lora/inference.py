from __future__ import annotations

from pathlib import Path
from typing import Any

from nl_news_lora.schema import INSTRUCTION, build_user_content, normalize_output, parse_json_output
from nl_news_lora.settings import settings


def load_model_for_inference(
    adapter_path: Path | None = None,
    base_model: str | None = None,
):
    """Load base + LoRA adapter. Raises if deps missing or load fails."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise RuntimeError("Install train extras: pip install -e '.[train]'") from e

    adapter_path = adapter_path or (settings.project_root / settings.adapter_path)
    base_model = base_model or settings.base_model

    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No adapter at {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if torch.backends.mps.is_available() or torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        dtype=torch_dtype,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    if torch.backends.mps.is_available():
        model = model.to("mps")
    elif torch.cuda.is_available():
        model = model.to("cuda")

    return model, tokenizer


def generate_json(
    model,
    tokenizer,
    title: str,
    summary: str,
    max_new_tokens: int = 512,
) -> str:
    import torch

    user_text = INSTRUCTION + "\n\n" + build_user_content(title, summary)
    messages = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.backends.mps.is_available():
        inputs = {k: v.to("mps") for k, v in inputs.items()}
    elif torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen, skip_special_tokens=True)
    return normalize_output(text)


def extract_from_text(model, tokenizer, text: str, max_new_tokens: int = 512) -> str:
    """Free-form input (for API): treat as title+summary block."""
    import torch

    user_text = INSTRUCTION + "\n\n" + text.strip()
    messages = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.backends.mps.is_available():
        inputs = {k: v.to("mps") for k, v in inputs.items()}
    elif torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(gen, skip_special_tokens=True)
    return normalize_output(raw)


def try_parse(raw: str) -> dict[str, Any]:
    return parse_json_output(raw)

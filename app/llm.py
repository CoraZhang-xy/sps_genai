import os
import re
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path("data/assignment5/rl")


def question_prompt(question):
    return f"\n\nHuman: Answer Yes or No. {question.strip()}\n\nAssistant:"


def follows_format(answer):
    return bool(re.match(r"^(Yes|No)\b", answer.strip()))


def generate_tokens(model, tokenizer, inputs, max_new_tokens, sample):
    return model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        **({"top_k": 0} if sample else {}),
        pad_token_id=tokenizer.eos_token_id,
    )


@lru_cache(maxsize=1)
def load_rl_model():
    path = Path(os.environ.get("ASSIGNMENT5_MODEL_DIR", MODEL_DIR))
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Assignment 5 checkpoint is missing at {path}")
    return (
        AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval(),
        AutoTokenizer.from_pretrained(path, local_files_only=True, truncation_side="left"),
    )


@torch.inference_mode()
def generate_answer(question, length):
    model, tokenizer = load_rl_model()
    inputs = tokenizer(question_prompt(question), return_tensors="pt",
                       truncation=True, max_length=96)
    tokens = generate_tokens(model, tokenizer, inputs, length, sample=False)
    # I decode the generated tokens so the prompt is excluded from the API response.
    return tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:],
                            skip_special_tokens=True).strip()

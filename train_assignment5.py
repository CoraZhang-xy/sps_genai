import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm import follows_format, generate_tokens, question_prompt

MODEL_ID = "openai-community/gpt2"
TRAIN_QUESTIONS = [
    ("Is Paris the capital of France?", "Yes"),
    ("Is Berlin the capital of France?", "No"),
    ("Do plants need sunlight to grow?", "Yes"),
    ("Do plants grow without any light?", "No"),
    ("Is the Pacific Ocean larger than the Atlantic Ocean?", "Yes"),
    ("Is the Pacific Ocean smaller than the Atlantic Ocean?", "No"),
    ("Does a week have seven days?", "Yes"),
    ("Does a week have ten days?", "No"),
    ("Can water freeze?", "Yes"),
    ("Can every bird fly?", "No"),
    ("Do bees collect pollen?", "Yes"),
    ("Is the Moon larger than Earth?", "No"),
]

TEST_QUESTIONS = [
    ("Is Rome the capital of Italy?", "Yes"),
    ("Can penguins fly?", "No"),
    ("Does the Earth orbit the Sun?", "Yes"),
    ("Is ice hotter than boiling water?", "No"),
    ("Do dogs have four legs?", "Yes"),
    ("Is five an even number?", "No"),
]


def load_rows(path, limit):
    if path:
        from pyarrow.parquet import ParquetFile

        batches = ParquetFile(path).iter_batches(batch_size=limit, columns=["prompt", "answers"])
        return next(batches).to_pylist()

    from datasets import load_dataset

    dataset = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    return list(dataset.take(limit))


def prepare_examples(rows, tokenizer):
    examples = []
    for row in rows:
        prompt = row["prompt"].rstrip()
        answer = min(row["answers"], key=lambda item: item["rank"])["answer"]
        prompt_ids = tokenizer.encode(prompt, verbose=False)[-96:]
        answer_ids = tokenizer.encode(" " + answer.strip(), verbose=False)[:95]
        tokens = prompt_ids + answer_ids + [tokenizer.eos_token_id]
        # I compute cross-entropy on the ranked answer tokens only.
        labels = [-100] * len(prompt_ids) + tokens[len(prompt_ids):]
        examples.append((prompt, tokens, labels))
    return examples


def collate(examples, eos):
    length = max(len(tokens) for _, tokens, _ in examples)
    ids, masks, labels = [], [], []
    for _, tokens, target in examples:
        padding = length - len(tokens)
        ids.append(tokens + [eos] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
        labels.append(target + [-100] * padding)
    return {key: torch.tensor(value) for key, value in
            zip(("input_ids", "attention_mask", "labels"), (ids, masks, labels))}


def supervised_epoch(model, loader, device, optimizer=None):
    losses = []
    model.train(optimizer is not None)
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.set_grad_enabled(optimizer is not None):
            loss = model(**batch, use_cache=False).loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def rollout(model, tokenizer, prompt, device, length, sample):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=96).to(device)
    tokens = generate_tokens(model, tokenizer, inputs, length, sample)
    start = inputs.input_ids.size(1)
    answer = tokenizer.decode(tokens[0, start:], skip_special_tokens=True).strip()
    return tokens, start, answer


def policy_step(model, tokenizer, prompts, device, optimizer):
    # I end the RL episode after the first token because the format only constrains the opening.
    # The same policy scores the sampled token with gradients enabled.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    rewards = []
    for question, expected in prompts:
        prompt = question_prompt(question)
        tokens, start, answer = rollout(model, tokenizer, prompt, device, 1, True)
        reward = float(answer == expected)
        rewards.append(reward)
        if reward == 0:
            continue

        logits = model(tokens, use_cache=False).logits[:, start - 1:-1]
        actions = tokens[:, start:]
        log_probs = -F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), actions.reshape(-1), reduction="sum"
        )
        # I weight the log probability of each generated action by its episode return.
        (-log_probs * reward / len(prompts)).backward()
    optimizer.step()
    return sum(rewards) / len(rewards)


def evaluate(model, tokenizer, device, length):
    model.eval()
    results = []
    for question, expected in TEST_QUESTIONS:
        _, _, answer = rollout(model, tokenizer, question_prompt(question), device, length, False)
        results.append({
            "question": question, "expected": expected, "answer": answer,
            "format_pass": follows_format(answer),
            "correct": answer.split(maxsplit=1)[0].rstrip(".,!?") == expected if answer else False,
        })
    return {
        "format_passes": sum(row["format_pass"] for row in results),
        "correct_answers": sum(row["correct"] for row in results),
        "examples": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=MODEL_ID)
    parser.add_argument("--nectar-parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/assignment5"))
    parser.add_argument("--examples", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rl-steps", type=int, default=24)
    parser.add_argument("--length", type=int, default=1)
    args = parser.parse_args()
    if args.examples < 8 or min(args.batch_size, args.rl_steps, args.length) < 1:
        parser.error("Use at least eight examples and positive training settings.")

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, truncation_side="left")
    rows = load_rows(args.nectar_parquet, args.examples)
    if len(rows) < args.examples:
        raise ValueError(f"Requested {args.examples} Nectar rows and received {len(rows)}")
    examples = prepare_examples(rows, tokenizer)
    split = len(examples) * 9 // 10
    train, test = examples[:split], examples[split:]
    def collate_answers(batch):
        return collate(batch, tokenizer.eos_token_id)

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_answers)
    test_loader = DataLoader(test, batch_size=args.batch_size, collate_fn=collate_answers)
    model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, foreach=False)
    print(f"Module 9 fine-tuning on {device} with {len(train)} training examples", flush=True)
    train_loss = supervised_epoch(model, train_loader, device, optimizer)
    test_loss = supervised_epoch(model, test_loader, device)
    del optimizer

    before = evaluate(model, tokenizer, device, args.length)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-6, foreach=False)
    rewards = []
    print(f"Module 9 train loss: {train_loss:.4f}; held-out loss: {test_loss:.4f}", flush=True)
    for step in range(args.rl_steps):
        indices = torch.randint(len(TRAIN_QUESTIONS), (args.batch_size,)).tolist()
        prompts = [TRAIN_QUESTIONS[index] for index in indices]
        rewards.append(policy_step(model, tokenizer, prompts, device, optimizer))
        print(f"RL batch {step + 1}/{args.rl_steps}: mean reward {rewards[-1]:.3f}", flush=True)

    # I save the learned weights and tokenizer together for local Docker inference.
    del optimizer
    model.to(device="cpu", dtype=torch.float16)
    model.save_pretrained(args.output / "rl")
    tokenizer.save_pretrained(args.output / "rl")
    model.float().to(device)
    after = evaluate(model, tokenizer, device, args.length)
    report = {
        "training_examples": len(train), "held_out_examples": len(test),
        "batch_size": args.batch_size, "max_new_tokens": args.length,
        "module9_train_loss": train_loss, "module9_held_out_loss": test_loss,
        "rl_mean_rewards": rewards, "before_rl": before, "after_rl": after,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

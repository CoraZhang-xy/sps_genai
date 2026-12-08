import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.practical_gpt import SEQ_LEN, VOCAB_SIZE, make_model

URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
MODEL_DIR = Path("app/models")


class TextWindows(Dataset):
    def __init__(self, tokens):
        self.tokens = torch.tensor(tokens, dtype=torch.long)

    def __len__(self):
        return len(self.tokens) - SEQ_LEN

    def __getitem__(self, index):
        window = self.tokens[index:index + SEQ_LEN + 1]
        return window[:-1], window[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus = Path("monte_cristo.txt")
    if not corpus.exists():
        with urlopen(URL, timeout=60) as response:
            corpus.write_bytes(response.read())
    raw = corpus.read_text(encoding="utf-8")
    text = raw[raw.find("Chapter 1"):raw.rfind("Chapter 5")]
    tokens = re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()
    vocabulary = {"<PAD>": 0, "<UNK>": 1}
    vocabulary.update({word: i for i, (word, _) in
                       enumerate(Counter(tokens).most_common(VOCAB_SIZE - 2), 2)})
    ids = [vocabulary.get(word, 1) for word in tokens]
    split = int(0.95 * len(ids))
    # I hold out the final 5% of the corpus and train on shifted 30-word windows.
    train = DataLoader(TextWindows(ids[:split]), batch_size=64, shuffle=True, drop_last=True)
    validation = DataLoader(TextWindows(ids[split:]), batch_size=64)
    batches = iter(train)
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    def loss_on_batch(inputs, targets):
        logits, _ = model(inputs.to(device))
        return loss_fn(logits.flatten(0, 1), targets.to(device).flatten())

    print(f"Training Practical GPT on {device} with {len(ids):,} corpus words", flush=True)
    for step in range(1, args.steps + 1):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(train)
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on_batch(*batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"Step {step}/{args.steps}, loss {loss.item():.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        losses = [loss_on_batch(*batch).item() for i, batch in enumerate(validation) if i < 40]
    held_out_loss = sum(losses) / len(losses)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # I save the base model separately so I can compare it with the RL policy.
    torch.save(model.cpu().state_dict(), MODEL_DIR / "assignment5_base.pth")
    (MODEL_DIR / "assignment5_vocab.json").write_text(json.dumps(vocabulary) + "\n")
    metrics = {"steps": args.steps, "corpus_words": len(ids), "held_out_loss": held_out_loss,
               "held_out_perplexity": math.exp(held_out_loss)}
    Path("results").mkdir(exist_ok=True)
    Path("results/assignment5_base.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()

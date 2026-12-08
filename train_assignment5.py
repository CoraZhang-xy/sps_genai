import argparse
import json
from pathlib import Path

import torch
from torch.distributions import Categorical

from app.llm import MODEL_DIR, PREFIX, encode_prompt, generate, load_checkpoint, next_logits

TRAIN_PROMPTS = (
    "Who is Edmond Dantes?", "Where is the island?", "What did Mercedes say?",
    "Why did the count leave?", "Who opened the door?", "What happened that morning?",
    "Where did the ship go?", "What did the prisoner find?",
)
TEST_PROMPTS = (
    "Where is Marseille?", "What was in the letter?", "Who arrived at the house?",
    "What did the captain decide?", "Why did they wait?", "Who was on the ship?",
)


def policy_step(model, prompt, target, optimizer, batch_size):
    context = prompt.repeat(batch_size, 1)
    log_probs, rewards = [], []
    # I sample each opening word from the policy and reward the correct word at its position.
    for position in range(len(target) + 2):
        distribution = Categorical(logits=next_logits(model, context))
        action = distribution.sample()
        log_probs.append(distribution.log_prob(action))
        if position < len(target):
            reward = (action == target[position]).float()
        elif position == len(target) + 1:
            # I discourage repeating the complete opening in the next two positions.
            repeat = (context[:, -1] == target[0]) & (action == target[1])
            reward = -repeat.float()
        else:
            reward = torch.zeros_like(action, dtype=torch.float32)
        rewards.append(reward)
        context = torch.cat((context, action[:, None]), dim=1)

    reward = torch.stack(rewards, dim=1)
    returns = reward.flip(1).cumsum(1).flip(1)
    # I subtract the batch-average return at each position before the policy-gradient update.
    advantage = returns - returns.mean(dim=0, keepdim=True)
    loss = -(torch.stack(log_probs, dim=1) * advantage).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return reward.sum(dim=1).mean().item(), reward[:, :len(target)].all(dim=1).float().mean().item()


def evaluate(model, vocabulary):
    examples = []
    for prompt in TEST_PROMPTS:
        answer = generate(model, vocabulary, prompt, 12)
        examples.append({"prompt": prompt, "output": answer,
                         "format_pass": tuple(answer.split()[:len(PREFIX)]) == PREFIX})
    return {"format_passes": sum(row["format_pass"] for row in examples), "examples": examples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2:
        parser.error("Use positive steps and a batch size of at least two.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocabulary = load_checkpoint("base", device)
    before = evaluate(model, vocabulary)
    target = torch.tensor([vocabulary[word] for word in PREFIX], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = []
    # I score the opening and the next two words. Later words are generated freely.
    for index in range(args.steps):
        question = TRAIN_PROMPTS[index % len(TRAIN_PROMPTS)]
        prompt = torch.tensor([encode_prompt(question, vocabulary)], device=device)
        reward, pass_rate = policy_step(model, prompt, target, optimizer, args.batch_size)
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == args.steps:
            record = {"step": index + 1, "mean_reward": reward, "batch_format_rate": pass_rate}
            history.append(record)
            print(record, flush=True)

    after = evaluate(model, vocabulary)
    torch.save(model.cpu().state_dict(), MODEL_DIR / "assignment5_rl.pth")
    report = {"prefix": " ".join(PREFIX), "steps": args.steps, "history": history,
              "before_rl": before, "after_rl": after}
    Path("results").mkdir(exist_ok=True)
    Path("results/assignment5_rl.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Held-out format passes: {before['format_passes']}/{len(TEST_PROMPTS)} before, "
          f"{after['format_passes']}/{len(TEST_PROMPTS)} after", flush=True)


if __name__ == "__main__":
    main()

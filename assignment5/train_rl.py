import argparse
import random

import torch

from model import QA_MODEL, RL_MODEL, device_for_training, generate_answer, load_gpt, question_ids
from train_qa import SEED, read_data


def count_bullets(model, tokenizer, questions):
    count = 0
    for question in questions:
        answer = generate_answer(model, tokenizer, question, 16)
        if answer.startswith("- ") and any(char.isalpha() for char in answer[2:]):
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=350)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = random.Random(SEED)
    rows = read_data(args.examples)
    rng.shuffle(rows)
    split = max(1, len(rows) // 10)
    questions = [question for question, _ in rows[:split]]
    model, tokenizer = load_gpt(QA_MODEL, trainable=True)
    model.to(device_for_training()).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    marker = tokenizer.encode(" -")[0]
    print(f"Before RL: {count_bullets(model, tokenizer, questions)}/{len(questions)}", flush=True)

    for step in range(args.steps):
        batch = rng.sample(rows[split:], 4)
        inputs, labels, starts = [], [], []
        for question, answer in batch:
            prefix = question_ids(tokenizer, question)
            body = tokenizer.encode(" " + answer, truncation=True, max_length=24)
            inputs.append(torch.tensor(prefix + [marker] + body))
            labels.append(torch.tensor([-100] * (len(prefix) + 1) + body))
            starts.append(len(prefix) - 1)

        ids = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_token_id)
        targets = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        mask = torch.arange(ids.size(1))[None, :] < torch.tensor([len(x) for x in inputs])[:, None]
        out = model(ids.to(model.device), attention_mask=mask.to(model.device), labels=targets.to(model.device))
        first = out.logits[range(len(batch)), starts].clone()
        # Explore the rare opening token early, then sample from the model itself.
        first[:, marker] += 6 * max(0, 1 - step / (args.steps / 2))
        policy = torch.distributions.Categorical(logits=first)
        actions = policy.sample((12,))
        rewards = (actions == marker).float()
        advantage = rewards - rewards.mean(dim=0)
        policy_loss = -(advantage * policy.log_prob(actions)).mean()
        # Only the answer body gets a language-model loss.
        loss = policy_loss + 0.12 * out.loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"step {step + 1}: opening reward {rewards.mean().item():.3f}", flush=True)

    model.save_pretrained(RL_MODEL)
    print(f"After RL: {count_bullets(model, tokenizer, questions)}/{len(questions)}", flush=True)


if __name__ == "__main__":
    main()

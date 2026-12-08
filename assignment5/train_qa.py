import argparse
import json
import random
from urllib.parse import urlencode
from urllib.request import urlopen

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

from model import QA_MODEL, ROOT, device_for_training, load_gpt, question_ids

DATA_FILE = ROOT / "checkpoints" / "nectar.json"
SEED = 42


def read_data(count):
    if DATA_FILE.exists():
        rows = json.loads(DATA_FILE.read_text())
        if len(rows) >= count:
            return [(q.strip().removeprefix("Human:").removesuffix("Assistant:").strip(), a)
                    for q, a in rows[:count]]

    rows = []
    offset = 0
    while len(rows) < count:
        params = urlencode({
            "dataset": "berkeley-nest/Nectar", "config": "default",
            "split": "train", "offset": offset, "length": 100,
        })
        with urlopen(f"https://datasets-server.huggingface.co/rows?{params}", timeout=60) as response:
            batch = json.load(response)["rows"]
        if not batch:
            raise RuntimeError(f"Found only {len(rows)} usable Nectar examples")
        for item in batch:
            row = item["row"]
            question = row["prompt"].strip().removeprefix("Human:").removesuffix("Assistant:").strip()
            answer = min(row["answers"], key=lambda entry: entry["rank"])["answer"].strip()
            if row["turns"] == 1 and row["good_natured"] and question and answer:
                rows.append((question, answer))
        offset += len(batch)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(rows))
    return rows[:count]


def make_batch(rows, tokenizer):
    sequences = []
    labels = []
    for question, answer in rows:
        start = question_ids(tokenizer, question)
        end = tokenizer.encode(" " + answer, truncation=True, max_length=128)
        room = 128 - len(start)
        end = end + [tokenizer.eos_token_id] if len(end) < room else end[:room]
        sequences.append(torch.tensor(start + end))
        labels.append(torch.tensor([-100] * len(start) + end))
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id)
    targets = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(seq) for seq in sequences])
    mask = torch.arange(ids.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
    return {"input_ids": ids, "attention_mask": mask, "labels": targets}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=350)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    rows = read_data(args.examples)
    if args.data_only:
        return
    random.Random(SEED).shuffle(rows)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = device_for_training()
    model, tokenizer = load_gpt()
    config = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["c_attn"],
        fan_in_fan_out=True,
    )
    model = get_peft_model(model, config).to(device)
    split = max(1, len(rows) // 10)
    train = DataLoader(rows[split:], batch_size=4, shuffle=True, collate_fn=lambda x: make_batch(x, tokenizer))
    test = DataLoader(rows[:split], batch_size=4, collate_fn=lambda x: make_batch(x, tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    print(f"Training on {device}: {len(train.dataset)} train, {len(test.dataset)} test", flush=True)
    for epoch in range(args.epochs):
        model.train()
        for step, batch in enumerate(train, 1):
            optimizer.zero_grad()
            loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
            loss.backward()
            optimizer.step()
            if step % 20 == 0:
                print(f"epoch {epoch + 1}, step {step}: {loss.item():.3f}", flush=True)
        model.eval()
        with torch.no_grad():
            losses = [model(**{k: v.to(device) for k, v in batch.items()}).loss.item() for batch in test]
        print(f"epoch {epoch + 1}, test loss: {sum(losses) / len(losses):.3f}", flush=True)
        model.save_pretrained(QA_MODEL)


if __name__ == "__main__":
    main()

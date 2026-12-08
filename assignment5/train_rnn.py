import re
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from model import ROOT

RNN_FILE = ROOT / "checkpoints" / "rnn.pt"


class WordRNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32)
        self.rnn = nn.GRU(32, 48, batch_first=True)
        self.output = nn.Linear(48, vocab_size)

    def forward(self, words):
        states, _ = self.rnn(self.embedding(words))
        return self.output(states)


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?]", text.lower())


def main():
    from train_qa import SEED, read_data

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows = read_data(350)
    tokens = [word for _, answer in rows for word in words(answer)]
    counts = Counter(tokens)
    vocab = ["<unk>"] + [word for word, _ in counts.most_common(1500)]
    indices = {word: i for i, word in enumerate(vocab)}
    examples = []
    for _, answer in rows:
        ids = [indices.get(word, 0) for word in words(answer)]
        examples.extend(torch.tensor(ids[i:i + 17]) for i in range(0, len(ids) - 16, 16))
    model = WordRNN(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    batches = DataLoader(examples, batch_size=32, shuffle=True)
    for _ in range(4):
        for batch in batches:
            logits = model(batch[:, :-1])
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), batch[:, 1:])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save({"weights": model.state_dict(), "vocab": vocab}, RNN_FILE)


if __name__ == "__main__":
    main()

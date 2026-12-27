import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=32, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model)
        self.conv = nn.Conv1d(d_model, 2 * d_model, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(2 * d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, tokens):
        x = self.pos(self.embedding(tokens))  # no shape: DataLoader
        x = x.permute(0, 2, 1)  # no shape: DataLoader
        x = F.relu(self.bn(self.conv(x)))  # no shape: DataLoader
        pooled = x.max(dim=-1).values  # no shape: DataLoader
        return self.head(pooled)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for tokens, labels in loader:  # no shape: DataLoader
            tokens, labels = tokens.to(device), labels.to(device)  # no shape: DataLoader
            logits = model(tokens)  # no shape: DataLoader
            preds = logits.argmax(dim=1)  # no shape: DataLoader
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = torch.randint(0, 100, (128, 20))
    labels = tokens[:, 0] % 4
    dataset = TensorDataset(tokens, labels)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = SequenceClassifier(vocab_size=100).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for epoch in range(2):
        model.train()
        running = 0.0
        for batch_tokens, batch_labels in loader:  # no shape: DataLoader
            batch_tokens = batch_tokens.to(device)  # no shape: DataLoader
            batch_labels = batch_labels.to(device)  # no shape: DataLoader
            optimizer.zero_grad()
            logits = model(batch_tokens)  # no shape: DataLoader
            loss = criterion(logits, batch_labels)  # no shape: DataLoader
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * batch_tokens.size(0)
        print(epoch, running / len(dataset), evaluate(model, loader, device))

    sample = tokens[:5].to(device)
    probs = torch.softmax(model(sample), dim=-1)
    confidence, prediction = probs.max(dim=-1)
    print(confidence, prediction)


if __name__ == "__main__":
    main()

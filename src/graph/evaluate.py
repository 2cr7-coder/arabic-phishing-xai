"""Evaluate Word-Sequence GAT using the project's unified five-seed manifest.

Run with ``python -m src.graph.evaluate`` after installing graph-requirements.txt
and making the raw dataset available at data/raw/dataset.csv.
"""
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from ..config import RESULTS, SEEDS
from ..splits import load_benchmark
from .model import WordSequenceGAT
from .representation import encode_email, fit_vocabulary

TABLES = RESULTS / "tables"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metrics(y_true, probabilities) -> dict:
    pred = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", pos_label=1, zero_division=0)
    auc = roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else float("nan")
    return dict(acc=accuracy_score(y_true, pred),
                macro_f1=f1_score(y_true, pred, average="macro", zero_division=0),
                phish_p=p, phish_r=r, phish_f1=f, auc=auc,
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def _make_loader(texts, labels, vocabulary, batch_size, shuffle):
    graphs = [encode_email(text, vocabulary, label)
              for text, label in zip(texts, labels)]
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle)


def _train_epoch(model, loader, optimizer, device, pos_weight):
    model.train()
    total_loss, total_graphs = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = F.binary_cross_entropy_with_logits(
            logits, batch.y.view(-1), pos_weight=pos_weight)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * batch.num_graphs
        total_graphs += batch.num_graphs
    return total_loss / max(total_graphs, 1)


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    scores = []
    for batch in loader:
        batch = batch.to(device)
        scores.extend(torch.sigmoid(model(batch)).cpu().numpy().tolist())
    return np.asarray(scores, dtype=float)


def run_benchmark(df: pd.DataFrame | None = None, *, epochs: int = 80,
                  batch_size: int = 32, learning_rate: float = 1e-3,
                  embedding_dim: int = 64, hidden_dim: int = 64,
                  heads: int = 4, dropout: float = 0.25,
                  min_freq: int = 1, device: str | None = None) -> pd.DataFrame:
    """Train one model per seed; every seed uses its existing fold-0 test rows."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if df is None:
        df = load_benchmark()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    for seed in SEEDS:
        fold_column = f"fold_s{seed}"
        if fold_column not in df:
            raise KeyError(f"load_benchmark() has no {fold_column!r} column")
        train = df[df[fold_column] != 0]
        test = df[df[fold_column] == 0]
        if train.empty or test.empty:
            raise ValueError(f"seed {seed} has an empty train or test fold")
        if train["y"].nunique() != 2:
            raise ValueError(f"seed {seed} training fold must contain both classes")

        # Crucially, test text is not passed to fit_vocabulary.
        vocabulary = fit_vocabulary(train["norm"].tolist(), min_freq=min_freq)
        train_loader = _make_loader(train["norm"].tolist(), train["y"].tolist(),
                                    vocabulary, batch_size, shuffle=True)
        test_loader = _make_loader(test["norm"].tolist(), test["y"].tolist(),
                                   vocabulary, batch_size, shuffle=False)

        set_seed(seed)
        model = WordSequenceGAT(len(vocabulary), embedding_dim, hidden_dim,
                                heads, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        positives = float((train["y"] == 1).sum())
        negatives = float((train["y"] == 0).sum())
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32,
                                  device=device)
        for _ in range(epochs):
            _train_epoch(model, train_loader, optimizer, device, pos_weight)

        probabilities = _predict(model, test_loader, device)
        metrics = _metrics(test["y"].to_numpy(), probabilities)
        rows.append({"seed": seed, "model": "WordSequenceGAT",
                     "n_train": len(train), "n_test": len(test),
                     "vocab_size": len(vocabulary), "epochs": epochs, **metrics})
        print(f"seed={seed}: macro_f1={metrics['macro_f1']:.3f}, "
              f"phish_f1={metrics['phish_f1']:.3f}, auc={metrics['auc']:.3f}")

    return pd.DataFrame(rows)


def main() -> None:
    results = run_benchmark()
    TABLES.mkdir(parents=True, exist_ok=True)
    output = TABLES / "graph_gat_results.csv"
    results.to_csv(output, index=False, encoding="utf-8-sig")
    metric_columns = ["acc", "macro_f1", "phish_p", "phish_r", "phish_f1", "auc", "FP", "FN"]
    summary = results[metric_columns].agg(["mean", "std"]).T
    print("\nMean ± SD across unified manifest seeds:")
    print(summary.round(3).to_string())
    print(f"\nPer-seed results saved to {output}")


if __name__ == "__main__":
    main()

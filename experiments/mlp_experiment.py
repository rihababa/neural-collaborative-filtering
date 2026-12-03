import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from data.load_data import prepare_data
from evaluation import build_eval_set, evaluate
from models.mlp import MLP


def sample_training_data(train_df, n_items, n_neg=4, seed=0):
    """Each positive (u, i) gets n_neg random items the user never interacted with.
    Returns users, items, labels (1 = positive, 0 = negative)."""
    rng = np.random.default_rng(seed)
    users = train_df["user"].to_numpy(dtype=np.int64)
    pos = train_df["item"].to_numpy(dtype=np.int64)

    positive_keys = users * n_items + pos            # each (user, item) pair as one integer

    neg_users = np.repeat(users, n_neg)
    neg_items = rng.integers(0, n_items, size=len(neg_users))
    while True:                                      # re-draw any negative that is really a positive
        clash = np.isin(neg_users * n_items + neg_items, positive_keys)
        if not clash.any():
            break
        neg_items[clash] = rng.integers(0, n_items, size=clash.sum())

    all_users = np.concatenate([users, neg_users])
    all_items = np.concatenate([pos, neg_items])
    labels = np.concatenate([np.ones(len(users)), np.zeros(len(neg_users))])
    return all_users, all_items, labels


def train_model(model, train_df, n_items, eval_fn, epochs=10,
                batch_size=1024, lr=1e-3, n_neg=4):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        u, i, y = sample_training_data(train_df, n_items, n_neg, seed=epoch)  # new negatives each epoch
        u = torch.as_tensor(u, dtype=torch.long)
        i = torch.as_tensor(i, dtype=torch.long)
        y = torch.as_tensor(y, dtype=torch.float32)
        perm = torch.randperm(len(u))
        total = 0.0
        for s in range(0, len(u), batch_size):
            idx = perm[s:s + batch_size]
            logits = model(u[idx], i[idx]).view(-1)      # (B,1) -> (B,) to match the labels
            loss = loss_fn(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        r, n = eval_fn(model)
        print(f"epoch {epoch + 1:02d}  loss={total / len(u):.4f}  Recall@10={r:.4f}  NDCG@10={n:.4f}")
    return model


if __name__ == "__main__":
    train, val, test, n_users, n_items = prepare_data()
    users, cands = build_eval_set(val, [train], n_items)
    model = MLP(n_users, n_items, embed_dim=32, layers=(64, 32, 16))
    train_model(model, train, n_items,
                eval_fn=lambda m: evaluate(m, users, cands, k=10), epochs=3)
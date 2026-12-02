import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from data.preprocessing import prepare_data
from evaluation import build_eval_set, evaluate
from models.mlp import MLP


# TEMPORARY: replace with `from negative_sampling import sample_training_data`
def sample_training_data(train_df, n_items, n_neg=4, seed=0):
    rng = np.random.default_rng(seed)
    seen = train_df.groupby("user")["item"].apply(set).to_dict()
    users, items, labels = [], [], []
    for u, i in zip(train_df["user"], train_df["item"]):
        users.append(u); items.append(i); labels.append(1)
        for _ in range(n_neg):
            j = int(rng.integers(n_items))
            while j in seen[u]:
                j = int(rng.integers(n_items))
            users.append(u); items.append(j); labels.append(0)
    return np.array(users), np.array(items), np.array(labels)


def train_model(model, train_df, n_items, eval_fn, epochs=10,
                batch_size=1024, lr=1e-3, n_neg=4):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        u, i, y = sample_training_data(train_df, n_items, n_neg, seed=epoch)
        u = torch.as_tensor(u, dtype=torch.long)
        i = torch.as_tensor(i, dtype=torch.long)
        y = torch.as_tensor(y, dtype=torch.float32)
        perm = torch.randperm(len(u))
        total = 0.0
        for s in range(0, len(u), batch_size):
            idx = perm[s:s + batch_size]
            loss = loss_fn(model(u[idx], i[idx]), y[idx])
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
    model = MLP(n_users, n_items, emb_dim=32, layers=(64, 32, 16))
    train_model(model, train, n_items,
                eval_fn=lambda m: evaluate(m, users, cands, k=10), epochs=3)
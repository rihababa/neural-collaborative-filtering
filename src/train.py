"""Generic training loop for GMF/MLP/NeuMF (BCE on positives + sampled negatives)."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_bce_loader(df, batch_size=1024, num_neg=4, n_items=None,
                    user_positives=None, seed=42):
    """
    Build a DataLoader yielding (users, pos, neg, pos_target=1, neg_target=0).
    Negatives are sampled on the fly via a simple uniform sampler.
    """
    import numpy as np
    users = df["user_idx"].to_numpy()
    items = df["item_idx"].to_numpy()
    rng = np.random.default_rng(seed)

    negs = np.empty((len(users), num_neg), dtype=np.int64)
    for i, u in enumerate(users):
        poss = user_positives[u]
        chosen = []
        while len(chosen) < num_neg:
            c = rng.integers(0, n_items)
            if c not in poss and c not in chosen:
                chosen.append(c)
        negs[i] = chosen

    ds = TensorDataset(
        torch.as_tensor(users), torch.as_tensor(items),
        torch.as_tensor(negs),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def train_epoch(model, loader, optimizer, device, num_neg=4):
    model.train()
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    for users, pos, neg in loader:
        users = users.to(device)
        pos = pos.to(device)
        neg = neg.to(device)

        pos_logits = model(users, pos)          # (B,)
        neg_logits = model(users, neg)          # (B, N)

        pos_loss = bce(pos_logits, torch.ones_like(pos_logits))
        neg_loss = bce(neg_logits, torch.zeros_like(neg_logits))
        loss = pos_loss + neg_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * users.size(0)
    return total_loss / len(loader.dataset)
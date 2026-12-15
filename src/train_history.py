"""Same training as src/train.py and src/bpr.py, but keeps a per-epoch history for plots."""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.bpr import bpr_loss
from src.data.negative_sampling import NegativeSampler
from src.evaluation.evaluation import evaluate_model
from src.train import train_epoch


def train_with_history(model, train_df, val_df, n_items, user_positives, device,
                       loss_type="bce", epochs=100, patience=10, batch_size=1024,
                       lr=1e-3, weight_decay=0.0, k=10, seed=0):
    """Train with "bce" (GMF, MLP, NeuMF) or "bpr" (BPR-MF).

    Early stopping uses validation Recall@k. Returns (best_model, history, best_epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    num_neg = 4 if loss_type == "bce" else 1
    sampler = NegativeSampler(n_items, user_positives, num_neg=num_neg, seed=seed)

    # Fixed negatives for the validation loss (separate random generator)
    known = {u: set(items) for u, items in user_positives.items()}
    for u, i in zip(val_df["user_idx"], val_df["item_idx"]):
        known.setdefault(u, set()).add(i)
    val_sampler = NegativeSampler(n_items, known, num_neg=num_neg, seed=seed + 1000)
    val_u, val_pos, val_neg = [t.to(device) for t in val_sampler.sample(
        val_df["user_idx"].to_numpy(), val_df["item_idx"].to_numpy())]

    history, best_state, best_recall, best_epoch, bad = [], None, -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        if loss_type == "bce":
            train_loss = train_epoch(model, train_df, sampler, optimizer, device, batch_size)
        else:
            train_loss = _bpr_epoch(model, train_df, sampler, optimizer, device, batch_size)

        model.eval()
        with torch.no_grad():
            if loss_type == "bce":
                logits = torch.cat([model(val_u, val_pos).reshape(len(val_u), 1),
                                    model(val_u, val_neg)], dim=1)
                labels = torch.zeros_like(logits)
                labels[:, 0] = 1.0
                val_loss = F.binary_cross_entropy_with_logits(logits, labels).item()
            else:
                val_loss = bpr_loss(model(val_u, val_pos),
                                    model(val_u, val_neg.squeeze(1))).item()

        m = evaluate_model(model, val_df, train_df, n_items, k_list=(k,), device=device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **m})
        print(f"Epoch {epoch:03d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"Recall@{k} {m[f'Recall@{k}']:.4f} | NDCG@{k} {m[f'NDCG@{k}']:.4f}")

        if m[f"Recall@{k}"] > best_recall:
            best_recall, best_epoch, bad = m[f"Recall@{k}"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping (best epoch = {best_epoch})")
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch


def _bpr_epoch(model, train_df, sampler, optimizer, device, batch_size):
    """One BPR epoch, identical to the loop in src/bpr.py."""
    model.train()
    u, i, j = sampler.sample(train_df["user_idx"].to_numpy(), train_df["item_idx"].to_numpy())
    j = j.squeeze(1)
    perm = torch.randperm(len(u))
    total = 0.0
    for start in range(0, len(u), batch_size):
        idx = perm[start:start + batch_size]
        bu, bi, bj = u[idx].to(device), i[idx].to(device), j[idx].to(device)
        loss = bpr_loss(model(bu, bi), model(bu, bj))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    return total / len(u)

"""Generic training and validation loop for GMF, MLP, and NeuMF."""
import copy
import numpy as np
import torch
import torch.nn as nn

from src.data.negative_sampling import NegativeSampler
from src.evaluation import evaluate_model


def train_epoch(model, train_df, sampler, optimizer, device, batch_size=1024):
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss, total_samples = 0.0, 0

    users_arr = train_df["user_idx"].to_numpy()
    items_arr = train_df["item_idx"].to_numpy()
    indices = np.random.permutation(len(users_arr))

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        users_t, pos_t, neg_t = sampler.sample(users_arr[batch_idx], items_arr[batch_idx])
        users_t, pos_t, neg_t = users_t.to(device), pos_t.to(device), neg_t.to(device)

        pos_logits = model(users_t, pos_t)      # (B,1)
        neg_logits = model(users_t, neg_t)      # (B,num_neg)
        logits = torch.cat([pos_logits, neg_logits], dim=1)
        labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=1)
        loss = criterion(logits, labels) 


        loss = criterion(pos_logits, torch.ones_like(pos_logits)) + \
               criterion(neg_logits, torch.zeros_like(neg_logits))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * users_t.size(0)
        total_samples += users_t.size(0)

    return total_loss / total_samples


def train_and_validate(model, train_df, val_df, n_items, user_positives,
                       device, epochs=20, batch_size=1024, num_neg=4, lr=1e-3,
                       weight_decay=0.0, patience=5, k=10, return_metrics=False,seed=42):
    """Train with BCE + negative sampling (Adam); keep the epoch with the best
    validation Recall@k, stop early if it does not improve for `patience` epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sampler = NegativeSampler(n_items, user_positives, num_neg=num_neg ,seed=seed)

    best_state, best_metrics, best_recall = None, None, -1.0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_df, sampler, optimizer, device, batch_size)
        val = evaluate_model(model, val_df, train_df, n_items, k_list=(k,), device=device)

        print(f"Epoch {epoch:02d} | Loss: {train_loss:.4f} | "
              f"Val Recall@{k}: {val[f'Recall@{k}']:.4f} | Val NDCG@{k}: {val[f'NDCG@{k}']:.4f}")

        if val[f"Recall@{k}"] > best_recall:
            best_recall = val[f"Recall@{k}"]
            best_metrics = {**val, "best_epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: no improvement for {patience} epochs "
                      f"(best epoch = {best_metrics['best_epoch']})")
                break

    model.load_state_dict(best_state)
    return (model, best_metrics) if return_metrics else model
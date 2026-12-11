"""BPR-MF baseline: matrix factorization trained with the BPR pairwise loss."""
import copy
import numpy as np
import torch
import torch.nn as nn

from src.data.negative_sampling import NegativeSampler
from src.evaluation import evaluate_model


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def forward(self, user_ids, item_ids):
        return (self.user_emb(user_ids) * self.item_emb(item_ids)).sum(dim=-1)

    def predict_proba(self, user_ids, item_ids):
        return torch.sigmoid(self.forward(user_ids, item_ids))


def bpr_loss(pos_scores, neg_scores):
    return -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()


def train_bpr(model, train_df, val_df, n_items, user_positives, device="cpu",
              epochs=20, batch_size=1024, lr=1e-3, weight_decay=0.0, k=10, seed=0):
    """Train BPR-MF and keep the epoch with the best validation Recall@k."""
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sampler = NegativeSampler(n_items, user_positives, num_neg=1, seed=seed)
    users_arr = train_df["user_idx"].to_numpy()
    items_arr = train_df["item_idx"].to_numpy()
    best_state, best_recall = None, -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        # fresh negatives every epoch: one unseen item j per (u, i)
        u, i, j = sampler.sample(users_arr, items_arr)
        j = j.squeeze(1)
        perm = torch.randperm(len(u))
        total = 0.0
        for start in range(0, len(u), batch_size):
            idx = perm[start:start + batch_size]
            bu, bi, bj = u[idx].to(device), i[idx].to(device), j[idx].to(device)
            loss = bpr_loss(model(bu, bi), model(bu, bj))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        val = evaluate_model(model, val_df, train_df, n_items, k_list=(k,), device=device)
        print(f"Epoch {epoch:02d} | Loss: {total / len(u):.4f} | "
              f"Val Recall@{k}: {val[f'Recall@{k}']:.4f} | Val NDCG@{k}: {val[f'NDCG@{k}']:.4f}")
        if val[f"Recall@{k}"] > best_recall:
            best_recall = val[f"Recall@{k}"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model
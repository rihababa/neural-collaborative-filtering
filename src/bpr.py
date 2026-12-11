"""BPR-MF baseline: matrix factorization trained with the BPR pairwise loss."""
import copy
import numpy as np
import torch
import torch.nn as nn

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
        # sigmoid keeps the ranking order, so evaluation is identical to NCF models
        return torch.sigmoid(self.forward(user_ids, item_ids))


def bpr_loss(pos_scores, neg_scores):
    return -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()


def sample_triplets(train_df, n_items, user_positives, rng):
    """For every (u, i) in train: one item j the user never interacted with."""
    users = train_df["user_idx"].to_numpy().copy()
    pos = train_df["item_idx"].to_numpy().copy()
    neg = rng.integers(0, n_items, size=len(users))
    for idx in range(len(users)):
        while neg[idx] in user_positives[users[idx]]:
            neg[idx] = rng.integers(0, n_items)
    return users, pos, neg


def train_bpr(model, train_df, val_df, n_items, user_positives, device="cpu",
              epochs=20, batch_size=1024, lr=1e-3, weight_decay=1e-5, k=10, seed=0):
    """Train BPR-MF and keep the epoch with the best validation Recall@k."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best_state, best_recall = None, -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        u, i, j = sample_triplets(train_df, n_items, user_positives, rng)  # new negatives each epoch
        u, i, j = (torch.as_tensor(x, dtype=torch.long) for x in (u, i, j))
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
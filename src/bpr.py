import numpy as np
import torch
import torch.nn as nn


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def forward(self, user_ids, item_ids):
        # score = dot product; same interface as GMF and MLP
        return (self.user_emb(user_ids) * self.item_emb(item_ids)).sum(dim=-1)


def bpr_loss(pos_scores, neg_scores):
    return -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()


def sample_triplets(train_df, n_items, seed=0):
    """For every training interaction (u, i): sample one item j the user never interacted with."""
    rng = np.random.default_rng(seed)
    seen = train_df.groupby("user")["item"].apply(set).to_dict()
    users = train_df["user"].to_numpy()
    pos = train_df["item"].to_numpy()
    neg = rng.integers(0, n_items, size=len(users))
    for idx in range(len(users)):
        while neg[idx] in seen[users[idx]]:
            neg[idx] = rng.integers(0, n_items)
    return users, pos, neg


def train_bpr(model, train_df, n_items, epochs=20, batch_size=1024,
              lr=1e-3, weight_decay=1e-5, device="cpu", eval_fn=None):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for epoch in range(epochs):
        model.train()
        # new negatives every epoch
        u, i, j = sample_triplets(train_df, n_items, seed=epoch)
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
        msg = f"epoch {epoch + 1:02d}  loss={total / len(u):.4f}"
        if eval_fn is not None:
            r, n = eval_fn(model)
            msg += f"  Recall@10={r:.4f}  NDCG@10={n:.4f}"
        print(msg)
    return model


if __name__ == "__main__":
    from data.preprocessing import prepare_data
    from data.load_data import prepare_data
    from evaluation import build_eval_set, evaluate

    train, val, test, n_users, n_items = prepare_data()
    users, cands = build_eval_set(val, [train], n_items)
    model = BPRMF(n_users, n_items)
    train_bpr(model, train, n_items, epochs=10,
              eval_fn=lambda m: evaluate(m, users, cands, k=10))
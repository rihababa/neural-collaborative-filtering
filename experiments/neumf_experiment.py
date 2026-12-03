#neumf.py
import torch
import torch.nn as nn

from models.gmf import GMF
from models.mlp import MLP


class NeuMF(nn.Module):
    """Neural Matrix Factorization: fuse GMF and MLP towers with a final linear layer."""
    def __init__(self, n_users, n_items, gmf_dim=32, mlp_dim=32,
                 mlp_layers=(64, 32, 16, 8)):
        super().__init__()
        self.gmf = GMF(n_users, n_items, gmf_dim)
        self.mlp = MLP(n_users, n_items, mlp_dim, mlp_layers)
        self.final = nn.Linear(gmf_dim + mlp_layers[-1], 1)

    def forward(self, users, items):
        if users.dim() == 1:
            users = users.unsqueeze(1)
        if items.dim() == 1:
            items = items.unsqueeze(1)

        # Reuse GMF's element-wise part without its final linear
        u_g = self.gmf.user_embed(users)
        i_g = self.gmf.item_embed(items)
        gmf_out = u_g * i_g                            # (B, N, gmf_dim)

        u_m = self.mlp.user_embed(users)
        i_m = self.mlp.item_embed(items)
        mlp_out = self.mlp.mlp(torch.cat([u_m, i_m], dim=-1))  # (B, N, last)

        x = torch.cat([gmf_out, mlp_out], dim=-1)
        return self.final(x).squeeze(-1)
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data.load_data import prepare_data
from evaluation import build_eval_set, evaluate
from neumf import NeuMF
from mlp_experiment import train_model      # same BCE + negative sampling loop as the MLP

if __name__ == "__main__":
    train, val, test, n_users, n_items = prepare_data()

    # validation candidates are used while training; test candidates only once, at the end
    v_users, v_cands = build_eval_set(val, [train], n_items)
    t_users, t_cands = build_eval_set(test, [train, val], n_items)

    model = NeuMF(n_users, n_items, gmf_dim=32, mlp_dim=32, mlp_layers=(64, 32, 16))
    train_model(model, train, n_items,
                eval_fn=lambda m: evaluate(m, v_users, v_cands, k=10), epochs=3)

    r, n = evaluate(model, t_users, t_cands, k=10)
    print(f"TEST  Recall@10={r:.4f}  NDCG@10={n:.4f}")

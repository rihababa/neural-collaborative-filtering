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
        gmf_out = u_g * i_g                                    # (B, N, gmf_dim)

        u_m = self.mlp.user_embed(users)
        i_m = self.mlp.item_embed(items)
        mlp_out = self.mlp.mlp(torch.cat([u_m, i_m], dim=-1))  # (B, N, last layer)

        x = torch.cat([gmf_out, mlp_out], dim=-1)
        return self.final(x).squeeze(-1)                       # raw logits

    def predict_proba(self, users, items):
        return torch.sigmoid(self.forward(users, items))
    
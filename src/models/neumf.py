import torch
import torch.nn as nn

from src.models.gmf import GMF
from src.models.mlp import MLP

class NeuMF(nn.Module):
    def __init__(
        self,
        n_users,
        n_items,
        gmf_dim=32,
        mlp_dim=32,
        mlp_layers=(64, 32, 16, 8)
    ):
        super().__init__()

        if not mlp_layers:
            raise ValueError("mlp_layers cannot be empty")

        self.gmf = GMF(n_users, n_items, gmf_dim)
        self.mlp = MLP(n_users, n_items, mlp_dim, mlp_layers)

        self.final = nn.Linear(gmf_dim + mlp_layers[-1], 1)

        nn.init.xavier_uniform_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, users, items):
        if users.dim() not in (1, 2) or items.dim() not in (1, 2):
            raise ValueError("Inputs must have shape [B] or [B, N]")

        if users.dtype != torch.long or items.dtype != torch.long:
            raise TypeError("User and item IDs must be torch.long")

        if users.dim() == 1:
            users = users.unsqueeze(1)
            
        if items.dim() == 2:
            users = users.expand(-1, items.size(1))
        elif items.dim() == 1:
            items = items.unsqueeze(1)

        # GMF branch
        u_g = self.gmf.user_embed(users)
        i_g = self.gmf.item_embed(items)
        gmf_out = u_g * i_g

        # MLP branch
        u_m = self.mlp.user_embed(users)
        i_m = self.mlp.item_embed(items)
        mlp_input = torch.cat([u_m, i_m], dim=-1)
        mlp_out = self.mlp.mlp(mlp_input)

        # Fusion
        combined = torch.cat([gmf_out, mlp_out], dim=-1)
        logits = self.final(combined).squeeze(-1)

        return logits

    def predict_proba(self, users, items):
        return torch.sigmoid(self.forward(users, items))

    def load_pretrained(self, gmf, mlp, alpha=0.5):
        """Initialise from trained GMF and MLP."""
        self.gmf.user_embed.load_state_dict(gmf.user_embed.state_dict())
        self.gmf.item_embed.load_state_dict(gmf.item_embed.state_dict())
        self.mlp.load_state_dict(mlp.state_dict())
        with torch.no_grad():
            w = torch.cat([alpha * gmf.output.weight, (1 - alpha) * mlp.output.weight], dim=1)
            self.final.weight.copy_(w)
            self.final.bias.copy_(alpha * gmf.output.bias + (1 - alpha) * mlp.output.bias)
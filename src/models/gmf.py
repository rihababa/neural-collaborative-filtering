import torch
import torch.nn as nn


class GMF(nn.Module):
    """Generalized Matrix Factorization: element-wise product of user/item embeddings."""

    def __init__(self, n_users: int, n_items: int, embed_dim: int = 32):
        super().__init__()
        self.user_embed = nn.Embedding(n_users, embed_dim)
        self.item_embed = nn.Embedding(n_items, embed_dim)
        self.output = nn.Linear(embed_dim, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.item_embed.weight, std=0.01)

    def forward(self, users, items):
        # users/items: (B,) or (B, N) — supports single or multiple candidates
        if users.dim() == 1:
            users = users.unsqueeze(1)
        if items.dim() == 1:
            items = items.unsqueeze(1)

        u = self.user_embed(users)                    # (B, N, D)
        i = self.item_embed(items)                    # (B, N, D)
        x = u * i                                     # (B, N, D)
        return self.output(x).squeeze(-1)             # (B, N) raw logits

    def predict_proba(self, users, items):
        """Probability that the user interacts with the item."""
        return torch.sigmoid(self.forward(users, items))

    def train_model(self, loader, optimizer, device):
        """
        Unified training entry point — delegates to the shared train_epoch
        so GMF, MLP, and NeuMF are trained identically.
        """
        from train import train_epoch
        return train_epoch(self, loader, optimizer, device)
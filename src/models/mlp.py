import torch
import torch.nn as nn


class MLP(nn.Module):
    """Concatenate user/item embeddings, pass through MLP, output a logit."""
    def __init__(self, n_users, n_items, embed_dim=32, layers=(64, 32, 16, 8)):
        super().__init__()
        self.user_embed = nn.Embedding(n_users, embed_dim)
        self.item_embed = nn.Embedding(n_items, embed_dim)

        mlp_layers = []
        in_dim = embed_dim * 2
        for out_dim in layers:
            mlp_layers += [nn.Linear(in_dim, out_dim), nn.ReLU()]
            in_dim = out_dim
        self.mlp = nn.Sequential(*mlp_layers)
        self.output = nn.Linear(in_dim, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.item_embed.weight, std=0.01)

    def forward(self, users, items):
        # Fix: handle 1D or 2D items
        if users.dim() == 1:
            users = users.unsqueeze(1)
            
        if items.dim() == 2:
            # users is (B, 1), items is (B, num_neg)
            # We must expand users to match items: (B, num_neg)
            users = users.expand(-1, items.size(1))
        elif items.dim() == 1:
            items = items.unsqueeze(1)

        u = self.user_embed(users)                    # (B, N, D)
        i = self.item_embed(items)                    # (B, N, D)
        x = torch.cat([u, i], dim=-1)                 # (B, N, 2D)
        
        return self.output(self.mlp(x)).squeeze(-1)   # (B, N)
    
    
    def predict_proba(self, users, items):
        """Probability that the user interacts with the item."""
        return torch.sigmoid(self.forward(users, items))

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

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, users, items):
        if users.dim() == 1:
            users = users.unsqueeze(1)

        if items.dim() == 2:
            users = users.expand(-1, items.size(1))
        elif items.dim() == 1:
            items = items.unsqueeze(1)

        u = self.user_embed(users)
        i = self.item_embed(items)

        x = torch.cat([u, i], dim=-1)

        return self.output(self.mlp(x)).squeeze(-1)

    def predict_proba(self, users, items):
        """Probability that the user interacts with the item."""
        return torch.sigmoid(self.forward(users, items))

# test_neumf.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # adds src/ to the path

import torch
import torch.nn as nn
from src.neumf import NeuMF

model = NeuMF(
    n_users=100,
    n_items=200,
    gmf_dim=32,
    mlp_dim=32,
    mlp_layers=(64, 32, 16, 8)
)

print(model)

users = torch.tensor([0, 1, 2, 3])
items = torch.tensor([10, 20, 30, 40])

logits = model(users, items)

print("Logits:", logits)
print("Shape:", logits.shape)      # torch.Size([4, 1])

probabilities = model.predict_proba(users, items)

print("Probabilities:", probabilities)

assert torch.all(probabilities >= 0)
assert torch.all(probabilities <= 1)

labels = torch.tensor([1., 0., 1., 0.])

criterion = nn.BCEWithLogitsLoss()

loss = criterion(logits.view(-1), labels)     # (4,1) -> (4,) to match the labels

loss.backward()

print("Loss:", loss.item())

print("GMF gradient:", model.gmf.user_embed.weight.grad is not None)
print("MLP gradient:", model.mlp.user_embed.weight.grad is not None)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

optimizer.zero_grad()

logits = model(users, items)

loss = criterion(logits.view(-1), labels)

loss.backward()

optimizer.step()

print("Training step successful!")
print("Loss:", loss.item())
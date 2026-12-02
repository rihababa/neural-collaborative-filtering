# test_gmf.py
import torch
from src.models.gmf import GMF

model = GMF(n_users=100, n_items=200, embed_dim=32)
model.eval()

users = torch.tensor([0, 1, 2, 3])
items = torch.tensor([10, 20, 30, 40])

with torch.no_grad():
    logits = model(users, items)
    probabilities = model.predict_proba(users, items)

print("Logits:", logits)
print("Logits shape:", logits.shape)  # torch.Size([4, 1])
print("Probabilities:", probabilities)
"""Tests for the NeuMF model. Run from the project root:
       python -m src.test.test_neumf
"""
import torch
import torch.nn as nn
from src.models.neumf import NeuMF

torch.manual_seed(0)
model = NeuMF(n_users=100, n_items=200, gmf_dim=32, mlp_dim=32,
              mlp_layers=(64, 32, 16, 8))

users = torch.tensor([0, 1, 2, 3])
items = torch.tensor([10, 20, 30, 40])

# TEST 1: output shapes
logits = model(users, items)
print("Logits shape (1 item per user):", logits.shape)
assert logits.shape == (4, 1)

neg_items = torch.randint(0, 200, (4, 4))
neg_logits = model(users, neg_items)
print("Logits shape (4 negatives per user):", neg_logits.shape)
assert neg_logits.shape == (4, 4)
print("TEST 1 passed: shapes are correct")

# TEST 2: probabilities are between 0 and 1
probs = model.predict_proba(users, items)
assert torch.all(probs >= 0) and torch.all(probs <= 1)
print("TEST 2 passed: probabilities in [0, 1]")

# TEST 3: gradients reach BOTH branches (GMF and MLP)
labels = torch.tensor([[1.], [0.], [1.], [0.]])
criterion = nn.BCEWithLogitsLoss()
loss = criterion(model(users, items), labels)
loss.backward()
assert model.gmf.user_embed.weight.grad is not None
assert model.mlp.user_embed.weight.grad is not None
print("TEST 3 passed: gradients flow to the GMF and MLP branches")

# TEST 4: the model can learn (loss goes down on a tiny example)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
first_loss = None
for step in range(200):
    optimizer.zero_grad()
    loss = criterion(model(users, items), labels)
    loss.backward()
    optimizer.step()
    if first_loss is None:
        first_loss = loss.item()
print(f"Loss: {first_loss:.4f} -> {loss.item():.4f}")
assert loss.item() < first_loss / 2
print("TEST 4 passed: the model learns")

print("\nNeuMF TESTS PASSED")
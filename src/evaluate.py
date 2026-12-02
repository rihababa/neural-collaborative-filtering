"""Thin wrapper that adapts a PyTorch model to evaluate_ranking."""
import numpy as np
import torch

from src.metrics import evaluate_ranking


def make_score_fn(model, device="cpu"):
    model.eval()

    @torch.no_grad()
    def score_fn(users: np.ndarray, items: np.ndarray):
        u = torch.as_tensor(np.repeat(users, len(items)), dtype=torch.long).to(device)
        i = torch.as_tensor(np.tile(items, len(users)), dtype=torch.long).to(device)
        logits = model(u, i).cpu().numpy()
        return logits.reshape(len(users), len(items))[0]

    return score_fn


def evaluate_model(model, test_df, train_df, n_items, k=10, device="cpu"):
    return evaluate_ranking(
        make_score_fn(model, device), test_df, train_df, n_items, k=k,
    )
"""Adapter to connect PyTorch models to the evaluation metrics."""
import numpy as np
import torch

from src.metrics import evaluate_ranking


def make_score_fn(model, device="cpu"):
    """Wraps a PyTorch model into a scoring function for evaluate_ranking."""
    model.eval()

    @torch.no_grad()
    def score_fn(users: np.ndarray, items: np.ndarray):
        U, I = len(users), len(items)
        
        # Pair every user with every item
        u_flat = np.repeat(users, I)   # [u0, u0, ..., u1, u1, ...]
        i_flat = np.tile(items, U)     # [i0, i1, ..., i0, i1, ...]

        # Convert to tensor
        u_t = torch.as_tensor(u_flat, dtype=torch.long, device=device)
        i_t = torch.as_tensor(i_flat, dtype=torch.long, device=device)
        
        # Predict probabilities
        scores = model.predict_proba(u_t, i_t).cpu().numpy()
        
        # Reshape to (num_users, num_items)
        return scores.reshape(U, I)

    return score_fn


def evaluate_model(model, test_df, train_df, n_items, k_list=(5, 10, 20), device="cpu"):
    """Evaluate a model using the shared ranking evaluation logic."""
    return evaluate_ranking(
        make_score_fn(model, device),
        test_df,
        train_df,
        n_items,
        k_list=k_list,
    )
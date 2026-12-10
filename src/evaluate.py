"""Thin wrapper that adapts a PyTorch model to evaluate_ranking."""

import numpy as np
import torch

from src.metrics import evaluate_ranking


def make_score_fn(model, device="cpu", batch_size=4096):
    """
    Return a score_fn(users, items) -> np.ndarray of shape (len(users), len(items))
    that scores every (user, item) pair using model.predict_proba.

    Handles arbitrary numbers of users and items, batching internally
    to avoid OOM when len(users) * len(items) is large.
    """
    model.eval()

    @torch.no_grad()
    def score_fn(users: np.ndarray, items: np.ndarray):
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)

        U, I = len(users), len(items)
        if U == 0 or I == 0:
            return np.empty((U, I), dtype=np.float32)

        # Build the full (U * I,) pairing once
        u_flat = np.repeat(users, I)          # [u0,u0,...,u1,u1,...]
        i_flat = np.tile(items, U)            # [i0,i1,...,i0,i1,...]

        scores = np.empty(U * I, dtype=np.float32)

        for start in range(0, U * I, batch_size):
            end = start + batch_size
            u_b = torch.as_tensor(u_flat[start:end], dtype=torch.long, device=device)
            i_b = torch.as_tensor(i_flat[start:end], dtype=torch.long, device=device)
            # predict_proba returns (B,) — keep it consistent across models
            scores[start:end] = model.predict_proba(u_b, i_b).cpu().numpy()

        return scores.reshape(U, I)

    return score_fn


def evaluate_model(model, test_df, train_df, n_items, k=10, device="cpu"):
    return evaluate_ranking(
        make_score_fn(model, device),
        test_df,
        train_df,
        n_items,
        k=k,
    )
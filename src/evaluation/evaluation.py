"""Adapter to connect PyTorch models to the evaluation metrics."""
import numpy as np
import torch

from src.evaluation.metrics import evaluate_ranking


def make_score_fn(model, device="cpu", chunk=200_000):
    """Wrap a model into score_fn(users, items) -> (len(users), len(items)) array.
    Uses raw logits (monotonic with the probability, but no sigmoid saturation ties)."""
    model.eval()

    @torch.no_grad()
    def score_fn(users: np.ndarray, items: np.ndarray):
        U, I = len(users), len(items)
        u_flat = np.repeat(users, I)   # [u0, u0, ..., u1, u1, ...]
        i_flat = np.tile(items, U)     # [i0, i1, ..., i0, i1, ...]
        out = np.empty(U * I, dtype=np.float32)
        for s in range(0, U * I, chunk):
            u_t = torch.as_tensor(u_flat[s:s + chunk], dtype=torch.long, device=device)
            i_t = torch.as_tensor(i_flat[s:s + chunk], dtype=torch.long, device=device)
            out[s:s + chunk] = model(u_t, i_t).reshape(-1).cpu().numpy()
        return out.reshape(U, I)

    return score_fn


def evaluate_model(model, test_df, train_df, n_items, k_list=(5, 10, 20),
                   device="cpu", exclude_df=None):
    """Evaluate a model with Recall@K and nDCG@K.
    When evaluating on the TEST set, pass exclude_df=val_df so the validation
    item is not counted as a candidate."""
    return evaluate_ranking(make_score_fn(model, device), test_df, train_df,
                            n_items, k_list=k_list, exclude_df=exclude_df)
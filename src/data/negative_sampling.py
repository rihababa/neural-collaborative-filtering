"""Per-epoch negative sampling for implicit-feedback training."""
import numpy as np
import torch


class NegativeSampler:
    def __init__(self, n_items: int, user_positives: dict, num_neg: int = 4, seed: int = 42):
        self.n_items = n_items
        self.user_positives = user_positives  # {user_idx: set(item_idx)}
        self.num_neg = num_neg
        self.rng = np.random.default_rng(seed)

    def sample(self, users: np.ndarray, pos_items: np.ndarray):
        """
        Returns (users, pos_items, neg_items) tensors.
        neg_items shape: (batch, num_neg)
        """
        negs = np.empty((len(users), self.num_neg), dtype=np.int64)
        for i, u in enumerate(users):
            positives = self.user_positives[u]
            chosen = []
            while len(chosen) < self.num_neg:
                cand = self.rng.integers(0, self.n_items)
                if cand not in positives and cand not in chosen:
                    chosen.append(cand)
            negs[i] = chosen
        return (
            torch.as_tensor(users, dtype=torch.long),
            torch.as_tensor(pos_items, dtype=torch.long),
            torch.as_tensor(negs, dtype=torch.long),
        )
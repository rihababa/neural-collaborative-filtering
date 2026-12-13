"""Per-epoch negative sampling for implicit-feedback training (vectorized)."""
import numpy as np
import torch


class NegativeSampler:
    def __init__(self, n_items: int, user_positives: dict, num_neg: int = 4, seed: int = 42):
        self.n_items = n_items
        self.num_neg = num_neg
        self.rng = np.random.default_rng(seed)

        # is_pos[u, i] = True if user u interacted with item i
        n_users = max(user_positives) + 1
        self.is_pos = np.zeros((n_users, n_items), dtype=bool)
        for u, items in user_positives.items():
            self.is_pos[u, list(items)] = True

    def sample(self, users: np.ndarray, pos_items: np.ndarray):
        """Returns (users, pos_items, neg_items) tensors; neg_items shape: (batch, num_neg)."""
        negs = self.rng.integers(0, self.n_items, size=(len(users), self.num_neg))
        bad = self.is_pos[users[:, None], negs]          # sampled a positive by mistake?
        while bad.any():                                 # redraw only those
            negs[bad] = self.rng.integers(0, self.n_items, size=bad.sum())
            bad = self.is_pos[users[:, None], negs]
        return (
            torch.as_tensor(users, dtype=torch.long),
            torch.as_tensor(pos_items, dtype=torch.long),
            torch.as_tensor(negs, dtype=torch.long),
        )
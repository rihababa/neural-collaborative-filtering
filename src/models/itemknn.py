"""Item-based KNN baseline (cosine similarity on the binary train matrix)."""
import numpy as np
import scipy.sparse as sp


class ItemKNN:
    """score(u, i) = sum over items j the user liked of sim(i, j), keeping only
    the k most similar neighbours of each item. `shrink` damps rare items."""

    def __init__(self, n_users, n_items, k=100, shrink=0.0):
        self.n_users, self.n_items, self.k, self.shrink = n_users, n_items, k, shrink

    def fit(self, train_df):
        u = train_df["user_idx"].to_numpy(); i = train_df["item_idx"].to_numpy()
        self.R = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)),
                               shape=(self.n_users, self.n_items))
        co = (self.R.T @ self.R).toarray()                     # co-occurrence counts
        norm = np.sqrt(np.diag(co))
        S = co / (norm[:, None] * norm[None, :] + self.shrink + 1e-9)
        np.fill_diagonal(S, 0.0)
        if self.k < self.n_items:                              # keep top-k per item
            idx = np.argpartition(-S, self.k, axis=0)[self.k:]
            np.put_along_axis(S, idx, 0.0, axis=0)
        self.S = S.astype(np.float32)
        return self

    def score_fn(self):
        def f(users, items):
            return np.asarray(self.R[users] @ self.S[:, items])
        return f
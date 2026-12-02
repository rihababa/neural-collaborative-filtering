"""Ranking metrics: HR@K and NDCG@K."""
import numpy as np


def hit_rate_at_k(ranked_items, relevant, k):
    top_k = set(ranked_items[:k])
    return 1.0 if top_k & relevant else 0.0


def ndcg_at_k(ranked_items, relevant, k):
    top_k = ranked_items[:k]
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(top_k) if it in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_ranking(score_fn, test_df, train_df, n_items, k=10):
    """
    score_fn: callable(user_ids, item_ids) -> np.ndarray of scores
    Returns dict with 'HR@k' and 'NDCG@k'.
    """
    relevant_by_user = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    train_by_user = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    hrs, ndcgs = [], []
    for user, rel in relevant_by_user.items():
        # Filter items the user already interacted with in train
        seen = train_by_user.get(user, set())
        candidates = np.array([i for i in range(n_items) if i not in seen])
        scores = score_fn(np.array([user]), candidates)
        ranked = candidates[np.argsort(-scores)]
        hrs.append(hit_rate_at_k(ranked, rel, k))
        ndcgs.append(ndcg_at_k(ranked, rel, k))
    return {"HR@%d" % k: float(np.mean(hrs)), "NDCG@%d" % k: float(np.mean(ndcgs))}
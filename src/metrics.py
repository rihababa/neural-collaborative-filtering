# """Ranking metrics: Recall@K (Hit Ratio) and NDCG@K."""
# import numpy as np

# def recall_at_k(ranked_items, target_item, k):
#     """1 if target is in top-K, else 0. (Also known as Hit Ratio)."""
#     return 1.0 if target_item in ranked_items[:k] else 0.0

# def ndcg_at_k(ranked_items, target_item, k):
#     if target_item not in ranked_items[:k]:
#         return 0.0
#     rank = np.where(ranked_items[:k] == target_item)[0][0]
#     dcg = 1.0 / np.log2(rank + 2)
#     return dcg / 1.0

# def evaluate_ranking(score_fn, test_df, train_df, n_items, k_list=(5, 10, 20), batch_size=256):
#     # CHANGE: Use 'Recall' instead of 'HR'
#     results = {f"Recall@{k}": [] for k in k_list}
#     results.update({f"NDCG@{k}": [] for k in k_list})

#     train_positives = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
#     all_items = np.arange(n_items)
#     test_users = test_df["user_idx"].tolist()
#     test_items = test_df["item_idx"].tolist()

#     for start in range(0, len(test_users), batch_size):
#         end = start + batch_size
#         batch_users = test_users[start:end]
#         batch_targets = test_items[start:end]
#         valid_indices = []
        
#         for i, u in enumerate(batch_users):
#             target_item = batch_targets[i]
#             seen = train_positives.get(u, set())
#             mask = np.ones(n_items, dtype=bool)
#             if seen: mask[list(seen)] = False
#             candidates = all_items[mask]
#             if target_item in candidates:
#                 valid_indices.append(i)
        
#         if not valid_indices: continue

#         scores_matrix = score_fn(np.array(batch_users), all_items)
        
#         for i in valid_indices:
#             u = batch_users[i]
#             target_item = batch_targets[i]
#             seen = train_positives.get(u, set())
#             mask = np.ones(n_items, dtype=bool)
#             if seen: mask[list(seen)] = False
#             candidates = all_items[mask]
#             scores = scores_matrix[i][mask]
            
#             ranked_indices = np.argsort(-scores)
#             ranked_items = candidates[ranked_indices]

#             for k in k_list:
#                 results[f"Recall@{k}"].append(recall_at_k(ranked_items, target_item, k))
#                 results[f"NDCG@{k}"].append(ndcg_at_k(ranked_items, target_item, k))

#     return {metric: float(np.mean(vals)) if vals else 0.0 for metric, vals in results.items()}
"""Ranking metrics: Recall@K and nDCG@K (top-K evaluation over all unseen items)."""
import numpy as np
import pandas as pd


def recall_at_k(ranked_items, relevant_items, k):
    """
    Recall@K = (# relevant items in the top-K) / (# relevant items).
    With leave-one-out (1 relevant item per user) this equals Hit Ratio@K.
    """
    if len(relevant_items) == 0:
        return 0.0
    hits = len(set(ranked_items[:k]) & relevant_items)
    return hits / len(relevant_items)


def ndcg_at_k(ranked_items, relevant_items, k):
    """
    nDCG@K with binary relevance.
    DCG  = sum over hits in top-K of 1 / log2(rank + 2)   (rank starts at 0)
    IDCG = best possible DCG = all relevant items at the top.
    """
    if len(relevant_items) == 0:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 2)
              for r, item in enumerate(ranked_items[:k]) if item in relevant_items)
    n_ideal = min(len(relevant_items), k)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(n_ideal))
    return dcg / idcg


def evaluate_ranking(score_fn, test_df, train_df, n_items, k_list=(5, 10, 20),
                     batch_size=256, exclude_df=None):
    """
    For each user in test_df: score ALL items, hide the items the user already
    has in train_df (and in exclude_df, e.g. the validation item when testing),
    take the top-K and compute Recall@K and nDCG@K.
    """
    results = {f"Recall@{k}": [] for k in k_list}
    results.update({f"NDCG@{k}": [] for k in k_list})
    max_k = max(k_list)

    # Items to hide from the ranking (already known to the user)
    known = train_df if exclude_df is None else pd.concat([train_df, exclude_df])
    seen = known.groupby("user_idx")["item_idx"].apply(list).to_dict()

    # Ground truth: user -> set of held-out items
    relevant = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    users = np.array(sorted(relevant.keys()))
    all_items = np.arange(n_items)

    for start in range(0, len(users), batch_size):
        batch_users = users[start:start + batch_size]
        scores = np.asarray(score_fn(batch_users, all_items), dtype=np.float64)

        for row, u in enumerate(batch_users):
            s = scores[row]
            s[seen.get(int(u), [])] = -np.inf          # never recommend known items

            # top-K without sorting all items
            top = np.argpartition(-s, max_k)[:max_k]
            top = top[np.argsort(-s[top])]

            rel = relevant[u]
            for k in k_list:
                results[f"Recall@{k}"].append(recall_at_k(top, rel, k))
                results[f"NDCG@{k}"].append(ndcg_at_k(top, rel, k))

    return {m: float(np.mean(v)) if v else 0.0 for m, v in results.items()}
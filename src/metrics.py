"""Ranking metrics: Hit Ratio (HR@K) and NDCG@K."""
import numpy as np


def hit_ratio_at_k(ranked_items, target_item, k):
    """1 if target is in top-K, else 0."""
    return 1.0 if target_item in ranked_items[:k] else 0.0


def ndcg_at_k(ranked_items, target_item, k):
    """Normalized Discounted Cumulative Gain at K for a single target."""
    if target_item not in ranked_items[:k]:
        return 0.0
    
    rank = np.where(ranked_items[:k] == target_item)[0][0]
    dcg = 1.0 / np.log2(rank + 2)
    return dcg / 1.0  # IDCG is 1.0 for a single relevant item


def evaluate_ranking(score_fn, test_df, train_df, n_items, k_list=(5, 10, 20), batch_size=256):
    """
    Leave-one-out evaluation.
    For each user in test_df, rank ALL items (except those in train_df) 
    using score_fn, and compute HR@K and NDCG@K.
    """
    results = {f"HR@{k}": [] for k in k_list}
    results.update({f"NDCG@{k}": [] for k in k_list})

    # Create a dictionary of user -> set of items seen in training
    train_positives = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    all_items = np.arange(n_items)

    # Convert test_df to lists for faster iteration
    test_users = test_df["user_idx"].tolist()
    test_items = test_df["item_idx"].tolist()

    # Process users in batches to speed up PyTorch forward passes
    for start in range(0, len(test_users), batch_size):
        end = start + batch_size
        
        batch_users = test_users[start:end]
        batch_targets = test_items[start:end]
        
        batch_candidates = []
        valid_indices = []
        
        # 1. Build candidates for this batch of users
        for i, u in enumerate(batch_users):
            target_item = batch_targets[i]
            
            seen = train_positives.get(u, set())
            mask = np.ones(n_items, dtype=bool)
            if seen:
                mask[list(seen)] = False
            candidates = all_items[mask]
            
            if target_item in candidates:
                batch_candidates.append(candidates)
                valid_indices.append(i)
        
        if not batch_candidates:
            continue

        # 2. We must score all users in the batch against the same item pool.
        # To keep it simple, we score against ALL items (the full `all_items` array).
        # `score_fn` handles the pairing internally.
        # Shape returned: (len(batch_users), n_items)
        scores_matrix = score_fn(np.array(batch_users), all_items)
        
        # 3. Compute metrics for each valid user
        for i in valid_indices:
            u = batch_users[i]
            target_item = batch_targets[i]
            
            seen = train_positives.get(u, set())
            mask = np.ones(n_items, dtype=bool)
            if seen:
                mask[list(seen)] = False
            candidates = all_items[mask]
            
            # Get scores for this user, but only for valid candidates
            scores = scores_matrix[i][mask]
            
            # Rank and compute
            ranked_indices = np.argsort(-scores)
            ranked_items = candidates[ranked_indices]

            for k in k_list:
                results[f"HR@{k}"].append(hit_ratio_at_k(ranked_items, target_item, k))
                results[f"NDCG@{k}"].append(ndcg_at_k(ranked_items, target_item, k))

    return {metric: float(np.mean(vals)) if vals else 0.0 
            for metric, vals in results.items()}
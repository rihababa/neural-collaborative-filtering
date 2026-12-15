
"""
Tests for Recall@K and nDCG@K.

Run from the project root:
    python -m pytest -q

Or run directly:
    python -m src.test.test_metrics
"""

import pytest
import numpy as np
import pandas as pd

from src.evaluation.metrics import recall_at_k, ndcg_at_k, evaluate_ranking
from src.data.load_data import prepare_data


def close(a, b):
    return abs(a - b) < 1e-6


# Fixture: load the MovieLens data once for each test that needs it.
@pytest.fixture(scope="module")
def dataset():
    return prepare_data(threshold=4)


# TEST 1: small examples computed by hand
def test_hand_examples():
    ranked = np.array([5, 3, 9, 1, 7])  # positions: 0, 1, 2, 3, 4

    assert close(recall_at_k(ranked, {3}, 10), 1.0)
    assert close(ndcg_at_k(ranked, {3}, 10), 1 / np.log2(3))
    assert close(recall_at_k(ranked, {9}, 2), 0.0)
    assert close(ndcg_at_k(ranked, {9}, 2), 0.0)
    assert close(recall_at_k(ranked, {3, 7, 42}, 5), 2 / 3)
    assert close(ndcg_at_k(ranked, {5, 3}, 2), 1.0)
    assert close(recall_at_k(ranked, {100}, 5), 0.0)

    print("TEST 1 passed: hand examples are correct")


# TEST 2: fake models on the real MovieLens data
def test_fake_models(dataset):
    train, val, test, n_users, n_items = dataset

    target = dict(zip(test.user_idx, test.item_idx))

    def perfect(users, items):
        scores = np.random.rand(len(users), len(items))
        for r, u in enumerate(users):
            scores[r, target[u]] = 100
        return scores

    def worst(users, items):
        scores = np.random.rand(len(users), len(items))
        for r, u in enumerate(users):
            scores[r, target[u]] = -100
        return scores

    def random_model(users, items):
        return np.random.rand(len(users), len(items))

    m = evaluate_ranking(
        perfect, test, train, n_items,
        k_list=(10,), exclude_df=val
    )
    print("perfect:", m)
    assert close(m["Recall@10"], 1.0)
    assert close(m["NDCG@10"], 1.0)

    m = evaluate_ranking(
        worst, test, train, n_items,
        k_list=(10,), exclude_df=val
    )
    print("worst:  ", m)
    assert close(m["Recall@10"], 0.0)

    np.random.seed(0)
    m = evaluate_ranking(
        random_model, test, train, n_items,
        k_list=(10,), exclude_df=val
    )

    expected = 10 / n_items
    print(f"random: {m}   expected about {expected:.4f}")

    assert 0.5 * expected < m["Recall@10"] < 2 * expected

    print("TEST 2 passed: perfect=1, worst=0, random is about K/n_items")


# TEST 3: with 1 test item per user, Recall@K must equal HR@K
def test_recall_equals_hr(dataset):
    train, val, test, n_users, n_items = dataset

    def random_model(users, items):
        return np.random.rand(len(users), len(items))

    np.random.seed(1)
    m = evaluate_ranking(
        random_model, test, train, n_items,
        k_list=(10,), exclude_df=val
    )

    # Compute HR@10 by hand, using the same random scores.
    np.random.seed(1)

    seen = (
        pd.concat([train, val])
        .groupby("user_idx")["item_idx"]
        .apply(list)
        .to_dict()
    )

    users = np.array(sorted(test.user_idx.unique()))
    target = dict(zip(test.user_idx, test.item_idx))

    hits = []

    for start in range(0, len(users), 256):
        batch = users[start:start + 256]
        scores = random_model(batch, np.arange(n_items))

        for r, u in enumerate(batch):
            s = scores[r]
            s[seen.get(int(u), [])] = -np.inf

            top10 = np.argsort(-s)[:10]
            hits.append(1.0 if target[u] in top10 else 0.0)

    hr = np.mean(hits)

    print(f"Recall@10 = {m['Recall@10']:.4f}   HR@10 = {hr:.4f}")

    assert close(m["Recall@10"], hr)

    print("TEST 3 passed: Recall@10 == HR@10 (leave-one-out)")


if __name__ == "__main__":
    # Run the same tests manually when executing this file directly.
    test_hand_examples()

    data = prepare_data(threshold=4)

    test_fake_models(data)
    test_recall_equals_hr(data)

    print("\nALL TESTS PASSED")

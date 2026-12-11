"""Run:  pytest -q src/test/test_sampler_split.py"""
import os
import numpy as np
import pytest

from src.data.negative_sampling import NegativeSampler
from src.data import load_data


def test_negatives_are_never_positives():
    rng = np.random.default_rng(0)
    n_users, n_items = 50, 100
    pos = {u: set(rng.choice(n_items, 30, replace=False).tolist()) for u in range(n_users)}
    sampler = NegativeSampler(n_items, pos, num_neg=4, seed=0)
    users = np.repeat(np.arange(n_users), 5)
    items = np.array([next(iter(pos[u])) for u in users])
    _, _, negs = sampler.sample(users, items)
    assert negs.shape == (len(users), 4)
    for u, row in zip(users, negs.numpy()):
        assert not (set(row.tolist()) & pos[u])


@pytest.mark.skipif(not os.path.exists(os.path.join(load_data.DATA_DIR, "ratings.dat")),
                    reason="MovieLens-1M not downloaded")
def test_split_has_no_leakage():
    train, val, test, n_users, n_items = load_data.prepare_data()
    for u, g in test.groupby("user_idx"):
        assert len(g) == 1
    tr = set(zip(train.user_idx, train.item_idx))
    assert not (tr & set(zip(val.user_idx, val.item_idx)))
    assert not (tr & set(zip(test.user_idx, test.item_idx)))
    # time order: train < val < test per user
    last_tr = train.groupby("user_idx").timestamp.max()
    assert (val.set_index("user_idx").timestamp >= last_tr).all()
    assert (test.set_index("user_idx").timestamp >= val.set_index("user_idx").timestamp).all()
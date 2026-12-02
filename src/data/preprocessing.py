"""Filter ratings, remap ids to contiguous indices, split train/test."""
import numpy as np
import pandas as pd


def filter_positive(ratings: pd.DataFrame, threshold: int = 4) -> pd.DataFrame:
    """Keep only interactions with rating >= threshold as implicit positives."""
    return ratings[ratings["rating"] >= threshold].copy()


def remap_ids(df: pd.DataFrame):
    """Map raw user/item ids to contiguous [0, N) integers."""
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())
    u2i = {u: i for i, u in enumerate(user_ids)}
    i2i = {m: i for i, m in enumerate(item_ids)}
    df = df.assign(
        user_idx=df["user_id"].map(u2i),
        item_idx=df["item_id"].map(i2i),
    )
    return df, u2i, i2i


def leave_one_out_split(df: pd.DataFrame, seed: int = 42):
    """
    For each user: last interaction -> test, second-last -> val, rest -> train.
    Users with < 3 interactions are dropped.
    """
    rng = np.random.default_rng(seed)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    train, val, test = [], [], []
    for _, group in df.groupby("user_id"):
        if len(group) < 3:
            continue
        idx = rng.permutation(len(group))  # optional shuffle within user
        g = group.iloc[idx]
        test.append(g.iloc[:1])
        val.append(g.iloc[1:2])
        train.append(g.iloc[2:])

    train = pd.concat(train, ignore_index=True)
    val = pd.concat(val, ignore_index=True)
    test = pd.concat(test, ignore_index=True)
    return train, val, test
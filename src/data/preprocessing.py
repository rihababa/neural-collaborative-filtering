"""Filter ratings, remap ids to contiguous indices, split train/val/test."""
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
    Chronological leave-one-out, per user:
      latest interaction -> test, second latest -> validation, the rest -> train.
    Users with < 3 interactions are dropped. (`seed` is kept only so old calls still work.)
    """
    df = df.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)

    train, val, test = [], [], []
    for _, group in df.groupby("user_id"):
        if len(group) < 3:
            continue
        test.append(group.iloc[-1:])
        val.append(group.iloc[-2:-1])
        train.append(group.iloc[:-2])

    train = pd.concat(train, ignore_index=True)
    val = pd.concat(val, ignore_index=True)
    test = pd.concat(test, ignore_index=True)
    return train, val, test
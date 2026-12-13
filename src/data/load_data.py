"""Load MovieLens-1M .dat files into pandas DataFrames."""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ml-1m")


def load_ratings(path: str = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "ratings.dat")
    return pd.read_csv(
        path, sep="::", engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )


def load_movies(path: str = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "movies.dat")
    return pd.read_csv(
        path, sep="::", engine="python", encoding="latin-1",
        names=["item_id", "title", "genres"],
    )


def load_users(path: str = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "users.dat")
    return pd.read_csv(
        path, sep="::", engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"],
    )


def prepare_data(path: str = None, threshold: int = 4):
    """Implicit feedback + ID remap + time-based leave-one-out split.
    Returns train, val, test (columns: user_idx, item_idx, timestamp), n_users, n_items."""
    df = load_ratings(path)
    df = df[df["rating"] >= threshold]                       # rating >= 4 = positive
    df = df[["user_id", "item_id", "timestamp"]].copy()

    counts = df["user_id"].value_counts()                    # users need >= 3 positives
    df = df[df["user_id"].isin(counts[counts >= 3].index)].copy()

    # raw ids -> contiguous indices 0..N-1
    user_map = {u: i for i, u in enumerate(sorted(df["user_id"].unique()))}
    item_map = {m: i for i, m in enumerate(sorted(df["item_id"].unique()))}
    df["user_idx"] = df["user_id"].map(user_map)
    df["item_idx"] = df["item_id"].map(item_map)
    df = df[["user_idx", "item_idx", "timestamp"]]

    # per user: latest -> test, second latest -> val, the rest -> train
    df = df.sort_values(["user_idx", "timestamp"], kind="stable")
    order = df.groupby("user_idx").cumcount(ascending=False)     # 0 = latest
    train, val, test = df[order >= 2], df[order == 1], df[order == 0]
    return train, val, test, len(user_map), len(item_map)


def load_dataset(threshold: int = 4):
    """Everything an experiment needs, in one call.
    user_positives is built from TRAIN only (no information from val/test)."""
    train, val, test, n_users, n_items = prepare_data(threshold=threshold)
    user_positives = train.groupby("user_idx")["item_idx"].apply(set).to_dict()
    print(f"Loaded {len(train)} train, {len(val)} val, {len(test)} test interactions.")
    print(f"Users: {n_users}, Items: {n_items}")
    return train, val, test, n_users, n_items, user_positives
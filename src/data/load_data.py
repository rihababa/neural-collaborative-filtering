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
    Returns train, val, test (columns: user, item, timestamp), n_users, n_items."""
    df = load_ratings(path)
    df = df[df["rating"] >= threshold]                       # rating >= 4 = positive
    df = df.rename(columns={"user_id": "user", "item_id": "item"})[["user", "item", "timestamp"]]

    counts = df["user"].value_counts()                       # users need >= 3 positives
    df = df[df["user"].isin(counts[counts >= 3].index)].copy()

    user_map = {u: i for i, u in enumerate(sorted(df["user"].unique()))}
    item_map = {m: i for i, m in enumerate(sorted(df["item"].unique()))}
    df["user"] = df["user"].map(user_map)
    df["item"] = df["item"].map(item_map)

    df = df.sort_values(["user", "timestamp"], kind="stable")
    order = df.groupby("user").cumcount(ascending=False)     # 0 = latest
    return df[order >= 2], df[order == 1], df[order == 0], len(user_map), len(item_map)
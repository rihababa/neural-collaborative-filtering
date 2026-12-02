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
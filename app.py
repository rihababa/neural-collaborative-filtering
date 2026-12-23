"""CineMatch: a dashboard for the NCF project. Put this file in the project root."""
import subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "05_DATASETS" / "data" / "ml-1m"
RESULTS = ROOT / "01_REPORT" / "results"
CODE = ROOT / "03_CODE"

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


@st.cache_data
def read_dat(name, cols):
    return pd.read_csv(DATA / name, sep="::", engine="python", names=cols, encoding="latin-1")


@st.cache_resource(show_spinner="Preparing the recommender...")
def build_knn(k=20, shrink=10):
    ratings = read_dat("ratings.dat", ["user", "movie", "rating", "time"])
    movies = read_dat("movies.dat", ["movie", "title", "genres"]).set_index("movie")
    liked = ratings[ratings.rating >= 4]
    counts = liked.user.value_counts()
    liked = liked[liked.user.isin(counts[counts >= 3].index)]
    u, users = pd.factorize(liked.user, sort=True)
    i, items = pd.factorize(liked.movie, sort=True)
    R = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(len(users), len(items)))
    S = (R.T @ R).toarray()
    norm = np.sqrt(S.diagonal().copy())
    S /= np.outer(norm, norm) + shrink
    np.fill_diagonal(S, 0)
    np.put_along_axis(S, np.argpartition(-S, k, axis=0)[k:], 0, axis=0)
    return ratings, movies, liked, items, S


def top_movies(liked_ids, hidden_ids, n):
    _, movies, _, items, S = build_knn()
    scores = np.isin(items, liked_ids).astype(np.float32) @ S
    scores[np.isin(items, hidden_ids)] = 0
    order = [j for j in np.argsort(-scores)[:n] if scores[j] > 0]
    out = movies.loc[items[order], ["title", "genres"]].reset_index(drop=True)
    out["genres"] = out.genres.str.replace("|", ", ")
    out["match"] = scores[order] / scores[order].max() if order else []
    return out


def show_list(df):
    if df.empty:
        st.info("No similar movies found. Try adding another title.")
        return
    df.index = range(1, len(df) + 1)
    st.dataframe(df, use_container_width=True, column_config={
        "title": "Movie", "genres": "Genres",
        "match": st.column_config.ProgressColumn("Relative score", min_value=0, max_value=1, format="%.2f")})


def need_data():
    if (DATA / "ratings.dat").exists():
        return
    st.warning("The MovieLens-1M files are not here yet.")
    if st.button("Download the dataset", type="primary"):
        with st.spinner("Downloading..."):
            r = subprocess.run([sys.executable, str(ROOT / "05_DATASETS" / "download_data.py")],
                               capture_output=True, text=True)
        if r.returncode == 0:
            st.rerun()
        st.error(r.stderr[-1500:])
    st.stop()


def overview():
    st.title("Which movie should you watch next?")
    st.write("Neural Collaborative Filtering on MovieLens-1M: six recommenders learn from "
             "the movies people liked, and we compare how well they find the next one.")
    a, b, c = st.columns(3)
    a.metric("Users", "6,035")
    b.metric("Movies", "3,533")
    c.metric("Training likes", "563,206")
    st.subheader("How it works")
    st.graphviz_chart('''digraph { rankdir=LR; node [shape=box style="rounded,filled"
        fillcolor="#1F3A68" fontcolor=white]; edge [color="#0F8B8D"]
        "Ratings" -> "Keep 4 and 5" -> "Split by time" -> "Train models" -> "Test" -> "Top 10" }''')
    st.subheader("The models")
    st.table(pd.DataFrame([
        ["MostPop", "Recommends the most liked movies to everyone"],
        ["Item-kNN", "Finds movies similar to the ones you liked"],
        ["BPR-MF", "Ranks liked movies above random ones"],
        ["GMF", "Multiplies user and movie embeddings"],
        ["MLP", "Learns the interaction with neural layers"],
        ["NeuMF", "Joins GMF and MLP"]], columns=["Model", "Idea"]).set_index("Model"))
    st.caption("Abaoui Rihab and Marghem Aroua Alaa, Ferhat Abbas University, Sétif 1")


def recommend():
    st.title("Get recommendations")
    need_data()
    ratings, movies, liked, items, _ = build_knn()
    st.caption("This live demo uses Item-kNN (test Recall@10: 0.0754). It needs no training.")
    n = st.slider("Number of movies", 5, 20, 10)
    new, old = st.tabs(["I am a new user", "Existing user"])
    with new:
        picks = st.multiselect("Movies you like", list(items),
                               format_func=lambda m: movies.title[m], placeholder="Type a title")
        if picks:
            show_list(top_movies(picks, picks, n))
        else:
            st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
    with old:
        user = st.selectbox("User ID", sorted(liked.user.unique()))
        mine = liked[liked.user == user].sort_values("time", ascending=False)
        with st.expander(f"Movies this user liked ({len(mine)})"):
            st.dataframe(movies.loc[mine.movie, ["title", "genres"]], hide_index=True)
        show_list(top_movies(mine.movie, ratings[ratings.user == user].movie, n))


def results():
    st.title("Results")
    if not (RESULTS / "comparison.csv").exists():
        st.info("No results yet. Run the model comparison on the Run page.")
        return
    df = pd.read_csv(RESULTS / "comparison.csv").set_index("model")
    metric = st.segmented_control("Metric", ["Recall", "NDCG"], default="Recall") or "Recall"
    k = st.segmented_control("Top K", [5, 10, 20], default=10) or 10
    col = f"{metric}@{k}_mean"
    st.bar_chart(df[col].rename(f"{metric}@{k}"), horizontal=True, color="#0F8B8D")
    st.write(f"Highest {metric}@{k}: **{df[col].idxmax()}** ({df[col].max():.4f}). "
             "Small gaps over 3 seeds are not a proven win.")
    st.dataframe(df.filter(like="_mean").rename(columns=lambda c: c[:-5]).style.format("{:.4f}"),
                 use_container_width=True)
    st.subheader("Ablation studies (validation)")
    for column, (file, x) in zip(st.columns(2), [("ablation_depth.csv", "depth"),
                                                ("ablation_embedding.csv", "embed_dim")]):
        if (RESULTS / file).exists():
            a = pd.read_csv(RESULTS / file)
            column.line_chart(a, x=x, y="Recall@10_mean", color="#E07A1F")


def run():
    st.title("Run the project")
    st.write("Each button runs one of your notebooks on this computer. Keep this page open until it finishes.")
    jobs = {
        "Check the project": ("check_project.ipynb", "Runs the tests. About a minute."),
        "Compare the models": ("experiments/compare.ipynb", "Skips saved runs. A full run from zero takes a long time."),
        "Run the ablations": ("experiments/ablation.ipynb", "Skips saved runs. Slow from zero."),
        "Recommend with NeuMF": ("recommend_neumf.ipynb", "Trains NeuMF first. Can take a long time."),
    }
    name = st.radio("Task", list(jobs), captions=[j[1] for j in jobs.values()])
    if st.button("Run task", type="primary"):
        need_data()
        nb = CODE / "notebooks" / jobs[name][0]
        out = ROOT / "run_logs"
        out.mkdir(exist_ok=True)
        with st.spinner(f"Running: {name}"):
            r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                                "--ExecutePreprocessor.timeout=-1", "--output-dir", str(out), str(nb)],
                               cwd=nb.parent, capture_output=True, text=True, errors="replace")
        if r.returncode:
            st.error("The notebook stopped with an error. Read the last lines below.")
            st.code(r.stderr[-3000:])
        else:
            st.success(f"Finished. The notebook with its output is in run_logs/{nb.name}")
            st.download_button("Download output notebook", (out / nb.name).read_bytes(), nb.name)


st.navigation([st.Page(overview, title="Overview", default=True),
               st.Page(recommend, title="Recommend"),
               st.Page(results, title="Results"),
               st.Page(run, title="Run")]).run()

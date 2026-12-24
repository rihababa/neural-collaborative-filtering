
# """CineMatch: unified dashboard for the NCF project. Put this file in the project root."""
# import ast
# import json
# import subprocess, sys
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import scipy.sparse as sp
# import streamlit as st
# import torch

# ROOT = Path(__file__).resolve().parent
# DATA = ROOT / "05_DATASETS" / "data" / "ml-1m"
# RESULTS = ROOT / "01_REPORT" / "results"
# CODE = ROOT / "03_CODE"
# SRC = CODE / "src"
# WEIGHTS = ROOT / "07_EXTRA" / "models"
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# NOTEBOOKS = ["data/load_data", "data/negative_sampling", "evaluation/metrics",
#              "evaluation/evaluation", "models/gmf", "models/mlp",
#              "models/neumf", "models/bpr", "train"]

# st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


# # --------------------------------------------------------------------------- #
# # Shared helpers
# # --------------------------------------------------------------------------- #
# @st.cache_data
# def read_dat(name, cols):
#     return pd.read_csv(DATA / name, sep="::", engine="python", names=cols, encoding="latin-1")


# def need_data():
#     if (DATA / "ratings.dat").exists():
#         return
#     st.warning("The MovieLens-1M files are not here yet.")
#     if st.button("Download the dataset", type="primary"):
#         with st.spinner("Downloading..."):
#             r = subprocess.run([sys.executable, str(ROOT / "05_DATASETS" / "download_data.py")],
#                                capture_output=True, text=True)
#         if r.returncode == 0:
#             st.rerun()
#         st.error(r.stderr[-1500:])
#     st.stop()


# def show_list(df):
#     if df.empty:
#         st.info("No similar movies found. Try adding another title.")
#         return
#     df.index = range(1, len(df) + 1)
#     st.dataframe(df, use_container_width=True, column_config={
#         "title": "Movie", "genres": "Genres",
#         "match": st.column_config.ProgressColumn("Relative score", min_value=0, max_value=1, format="%.2f")})


# # --------------------------------------------------------------------------- #
# # Item-kNN (used by the "Recommend" page — the lightweight path)
# # --------------------------------------------------------------------------- #
# @st.cache_resource(show_spinner="Preparing the recommender...")
# def build_knn(k=20, shrink=10):
#     ratings = read_dat("ratings.dat", ["user", "movie", "rating", "time"])
#     movies = read_dat("movies.dat", ["movie", "title", "genres"]).set_index("movie")
#     liked = ratings[ratings.rating >= 4]
#     counts = liked.user.value_counts()
#     liked = liked[liked.user.isin(counts[counts >= 3].index)]
#     u, users = pd.factorize(liked.user, sort=True)
#     i, items = pd.factorize(liked.movie, sort=True)
#     R = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(len(users), len(items)))
#     S = (R.T @ R).toarray()
#     norm = np.sqrt(S.diagonal().copy())
#     S /= np.outer(norm, norm) + shrink
#     np.fill_diagonal(S, 0)
#     np.put_along_axis(S, np.argpartition(-S, k, axis=0)[k:], 0, axis=0)
#     return ratings, movies, liked, items, S


# def top_movies_knn(liked_ids, hidden_ids, n):
#     _, movies, _, items, S = build_knn()
#     scores = np.isin(items, liked_ids).astype(np.float32) @ S
#     scores[np.isin(items, hidden_ids)] = 0
#     order = [j for j in np.argsort(-scores)[:n] if scores[j] > 0]
#     out = movies.loc[items[order], ["title", "genres"]].reset_index(drop=True)
#     out["genres"] = out.genres.str.replace("|", ", ")
#     out["match"] = scores[order] / scores[order].max() if order else []
#     return out


# # --------------------------------------------------------------------------- #
# # Project code loader (for the three neural demos)
# # --------------------------------------------------------------------------- #
# @st.cache_resource
# def project_code():
#     """Load the imports, functions and classes of the project notebooks."""
#     ns = {"__name__": "project", "DATA_DIR": str(DATA)}
#     keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
#     for name in NOTEBOOKS:
#         cells = json.loads((SRC / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]
#         for cell in cells:
#             if cell["cell_type"] != "code":
#                 continue
#             text = "".join(line for line in "".join(cell["source"]).splitlines(True)
#                            if not line.lstrip().startswith(("%", "!")))
#             body = [node for node in ast.parse(text).body if isinstance(node, keep)]
#             exec(compile(ast.Module(body=body, type_ignores=[]), name, "exec"), ns)
#     return ns


# @st.cache_resource(show_spinner="Loading MovieLens...")
# def data():
#     """Prepared split plus the tables that link model indices to real IDs."""
#     p = project_code()
#     train, val, test, n_users, n_items, positives = p["load_dataset"]()
#     ratings, movies = p["load_ratings"](), p["load_movies"]()
#     liked = ratings[ratings.rating >= 4]
#     counts = liked.user_id.value_counts()
#     liked = liked[liked.user_id.isin(counts[counts >= 3].index)]
#     return {"train": train, "val": val, "n_users": n_users, "n_items": n_items,
#             "positives": positives, "ratings": ratings,
#             "movies": movies.set_index("item_id"),
#             "users": sorted(liked.user_id.unique().tolist()),
#             "items": sorted(liked.item_id.unique().tolist())}


# @st.cache_resource(show_spinner="Training the model. The first time takes a while...")
# def model(name):
#     """Return a trained model, using saved weights when they exist."""
#     p, d = project_code(), data()
#     torch.manual_seed(0)
#     np.random.seed(0)
#     if name == "neumf":
#         net = p["NeuMF"](d["n_users"], d["n_items"], 64, 64, (32, 16, 8))
#     else:
#         net = p["BPRMF"](d["n_users"], d["n_items"], 64)
#     net.to(DEVICE)
#     path = WEIGHTS / f"{name}.pt"
#     if path.exists():
#         net.load_state_dict(torch.load(path, map_location=DEVICE))
#     else:
#         args = (net, d["train"], d["val"], d["n_items"], d["positives"])
#         if name == "neumf":
#             net = p["train_and_validate"](*args, DEVICE, epochs=100, patience=10, seed=0)
#         else:
#             net = p["train_bpr"](*args, device=DEVICE, epochs=100, patience=10,
#                                  lr=1e-3, weight_decay=1e-6, seed=0)
#         WEIGHTS.mkdir(parents=True, exist_ok=True)
#         torch.save(net.state_dict(), path)
#     return net.eval()


# def top_movies(scores, hidden_ids, n):
#     """Return the n best movies, hiding the ones in hidden_ids."""
#     d = data()
#     scores = np.array(scores, dtype=float)
#     scores[np.isin(d["items"], list(hidden_ids))] = -np.inf
#     order = np.argsort(-scores)[:n]
#     out = d["movies"].loc[[d["items"][j] for j in order], ["title", "genres"]].reset_index(drop=True)
#     out["genres"] = out.genres.str.replace("|", ", ", regex=False)
#     low = scores[np.isfinite(scores)].min()
#     out["match"] = (scores[order] - low) / (scores[order][0] - low)
#     return out


# # --------------------------------------------------------------------------- #
# # Pages
# # --------------------------------------------------------------------------- #
# def overview():
#     st.title("Which movie should you watch next?")
#     st.write("Neural Collaborative Filtering on MovieLens-1M: six recommenders learn from "
#              "the movies people liked, and we compare how well they find the next one.")
#     a, b, c = st.columns(3)
#     a.metric("Users", "6,035")
#     b.metric("Movies", "3,533")
#     c.metric("Training likes", "563,206")
#     st.subheader("How it works")
#     st.graphviz_chart('''digraph { rankdir=LR; node [shape=box style="rounded,filled"
#         fillcolor="#1F3A68" fontcolor=white]; edge [color="#0F8B8D"]
#         "Ratings" -> "Keep 4 and 5" -> "Split by time" -> "Train models" -> "Test" -> "Top 10" }''')
#     st.subheader("The models")
#     st.table(pd.DataFrame([
#         ["MostPop", "Recommends the most liked movies to everyone"],
#         ["Item-kNN", "Finds movies similar to the ones you liked"],
#         ["BPR-MF", "Ranks liked movies above random ones"],
#         ["GMF", "Multiplies user and movie embeddings"],
#         ["MLP", "Learns the interaction with neural layers"],
#         ["NeuMF", "Joins GMF and MLP"]], columns=["Model", "Idea"]).set_index("Model"))
#     st.caption("Abaoui Rihab and Marghem Aroua Alaa, Ferhat Abbas University, Sétif 1")


# def recommend_knn():
#     """Lightweight recommendation page using Item-kNN."""
#     st.title("Get recommendations (Item-kNN)")
#     need_data()
#     ratings, movies, liked, items, _ = build_knn()
#     st.caption("This live demo uses Item-kNN (test Recall@10: 0.0754). It needs no training.")
#     n = st.slider("Number of movies", 5, 20, 10)
#     new, old = st.tabs(["I am a new user", "Existing user"])
#     with new:
#         picks = st.multiselect("Movies you like", list(items),
#                                format_func=lambda m: movies.title[m], placeholder="Type a title")
#         if picks:
#             show_list(top_movies_knn(picks, picks, n))
#         else:
#             st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
#     with old:
#         user = st.selectbox("User ID", sorted(liked.user.unique()))
#         mine = liked[liked.user == user].sort_values("time", ascending=False)
#         with st.expander(f"Movies this user liked ({len(mine)})"):
#             st.dataframe(movies.loc[mine.movie, ["title", "genres"]], hide_index=True)
#         show_list(top_movies_knn(mine.movie, ratings[ratings.user == user].movie, n))


# def existing_user(name, label, default):
#     """Recommendations for a user who is in the training data (neural model)."""
#     st.title(f"Existing user with {label}")
#     need_data()
#     d = data()
#     n = st.slider("Number of movies", 5, 20, 10)
#     user = st.selectbox("User ID", d["users"], index=d["users"].index(default))
#     rated = d["ratings"][d["ratings"].user_id == user]
#     mine = rated[rated.rating >= 4].sort_values("timestamp", ascending=False)
#     with st.expander(f"Movies this user liked ({len(mine)})"):
#         st.dataframe(d["movies"].loc[mine.item_id, ["title", "genres"]], hide_index=True)
#     net = model(name)
#     users = torch.full((d["n_items"],), d["users"].index(user), device=DEVICE)
#     items = torch.arange(d["n_items"], device=DEVICE)
#     with torch.no_grad():
#         scores = net(users, items).flatten().cpu().numpy()
#     show_list(top_movies(scores, rated.item_id, n))


# def neumf_demo():
#     existing_user("neumf", "NeuMF", 13)


# def bpr_demo():
#     existing_user("bpr", "BPR-MF", 1)


# def new_user_demo():
#     """Learn one vector for a new user while the movie embeddings stay fixed."""
#     st.title("New user with BPR-MF")
#     need_data()
#     d = data()
#     n = st.slider("Number of movies", 5, 20, 10)
#     picks = st.multiselect("Movies you like", d["items"],
#                            format_func=lambda m: d["movies"].title[m], placeholder="Type a title")
#     if not picks:
#         st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
#         return
#     movie_vectors = model("bpr").item_emb.weight.detach()
#     torch.manual_seed(0)
#     liked = [d["items"].index(m) for m in picks]
#     pos = torch.tensor(liked, device=DEVICE).repeat(20)
#     pool = torch.tensor([i for i in range(d["n_items"]) if i not in set(liked)], device=DEVICE)
#     vector = torch.zeros(movie_vectors.shape[1], device=DEVICE, requires_grad=True)
#     optimizer = torch.optim.Adam([vector], lr=0.05)
#     for _ in range(200):
#         neg = pool[torch.randint(len(pool), (len(pos),), device=DEVICE)]
#         difference = (movie_vectors[pos] - movie_vectors[neg]) @ vector
#         loss = -torch.nn.functional.logsigmoid(difference).mean() + 0.05 * vector.pow(2).sum()
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#     show_list(top_movies((movie_vectors @ vector.detach()).cpu().numpy(), picks, n))


# def results():
#     st.title("Results")
#     if not (RESULTS / "comparison.csv").exists():
#         st.info("No results yet. Run the model comparison on the Run page.")
#         return
#     df = pd.read_csv(RESULTS / "comparison.csv").set_index("model")
#     metric = st.segmented_control("Metric", ["Recall", "NDCG"], default="Recall") or "Recall"
#     k = st.segmented_control("Top K", [5, 10, 20], default=10) or 10
#     col = f"{metric}@{k}_mean"
#     st.bar_chart(df[col].rename(f"{metric}@{k}"), horizontal=True, color="#0F8B8D")
#     st.write(f"Highest {metric}@{k}: **{df[col].idxmax()}** ({df[col].max():.4f}). "
#              "Small gaps over 3 seeds are not a proven win.")
#     st.dataframe(df.filter(like="_mean").rename(columns=lambda c: c[:-5]).style.format("{:.4f}"),
#                  use_container_width=True)
#     st.subheader("Ablation studies (validation)")
#     for column, (file, x) in zip(st.columns(2), [("ablation_depth.csv", "depth"),
#                                                 ("ablation_embedding.csv", "embed_dim")]):
#         if (RESULTS / file).exists():
#             a = pd.read_csv(RESULTS / file)
#             column.line_chart(a, x=x, y="Recall@10_mean", color="#E07A1F")


# def run():
#     st.title("Run the project")
#     st.write("Each button runs one of your notebooks on this computer. Keep this page open until it finishes.")
#     jobs = {
#         "Check the project": ("check_project.ipynb", "Runs the tests. About a minute."),
#         "Compare the models": ("experiments/compare.ipynb", "Skips saved runs. A full run from zero takes a long time."),
#         "Run the ablations": ("experiments/ablation.ipynb", "Skips saved runs. Slow from zero."),
#         "Recommend with NeuMF": ("recommend_neumf.ipynb", "Trains NeuMF first. Can take a long time."),
#     }
#     name = st.radio("Task", list(jobs), captions=[j[1] for j in jobs.values()])
#     if st.button("Run task", type="primary"):
#         need_data()
#         nb = CODE / "notebooks" / jobs[name][0]
#         out = ROOT / "run_logs"
#         out.mkdir(exist_ok=True)
#         with st.spinner(f"Running: {name}"):
#             r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
#                                 "--ExecutePreprocessor.timeout=-1", "--output-dir", str(out), str(nb)],
#                                cwd=nb.parent, capture_output=True, text=True, errors="replace")
#         if r.returncode:
#             st.error("The notebook stopped with an error. Read the last lines below.")
#             st.code(r.stderr[-3000:])
#         else:
#             st.success(f"Finished. The notebook with its output is in run_logs/{nb.name}")
#             st.download_button("Download output notebook", (out / nb.name).read_bytes(), nb.name)


# # --------------------------------------------------------------------------- #
# # Navigation
# # --------------------------------------------------------------------------- #
# st.navigation([
#     st.Page(overview, title="Overview", default=True),
#     st.Page(recommend_knn, title="Recommend (Item-kNN)"),
#     st.Page(neumf_demo, title="Existing user (NeuMF)"),
#     st.Page(bpr_demo, title="Existing user (BPR-MF)"),
#     st.Page(new_user_demo, title="New user (BPR-MF)"),
#     st.Page(results, title="Results"),
#     st.Page(run, title="Run"),
# ]).run()
"""CineMatch: unified dashboard for the NCF project. Put this file in the project root."""
import ast
import json
import subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "05_DATASETS" / "data" / "ml-1m"
RESULTS = ROOT / "01_REPORT" / "results"
CODE = ROOT / "03_CODE"
SRC = CODE / "src"
WEIGHTS = ROOT / "07_EXTRA" / "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOTEBOOKS = ["data/load_data", "data/negative_sampling", "evaluation/metrics",
             "evaluation/evaluation", "models/gmf", "models/mlp",
             "models/neumf", "models/bpr", "train"]

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
@st.cache_data
def read_dat(name, cols):
    return pd.read_csv(DATA / name, sep="::", engine="python", names=cols, encoding="latin-1")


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


def show_list(df):
    if df.empty:
        st.info("No similar movies found. Try adding another title.")
        return
    df.index = range(1, len(df) + 1)
    st.dataframe(df, use_container_width=True, column_config={
        "title": "Movie", "genres": "Genres",
        "match": st.column_config.ProgressColumn("Relative score", min_value=0, max_value=1, format="%.2f")})


# --------------------------------------------------------------------------- #
# Item-kNN (used by the "Recommend" page — the lightweight path)
# --------------------------------------------------------------------------- #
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


def top_movies_knn(liked_ids, hidden_ids, n):
    _, movies, _, items, S = build_knn()
    scores = np.isin(items, liked_ids).astype(np.float32) @ S
    scores[np.isin(items, hidden_ids)] = 0
    order = [j for j in np.argsort(-scores)[:n] if scores[j] > 0]
    out = movies.loc[items[order], ["title", "genres"]].reset_index(drop=True)
    out["genres"] = out.genres.str.replace("|", ", ")
    out["match"] = scores[order] / scores[order].max() if order else []
    return out


# --------------------------------------------------------------------------- #
# Project code loader (for the three neural demos)
# --------------------------------------------------------------------------- #
@st.cache_resource
def project_code():
    """Load the imports, functions and classes of the project notebooks."""
    ns = {"__name__": "project", "DATA_DIR": str(DATA)}
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
    for name in NOTEBOOKS:
        cells = json.loads((SRC / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            text = "".join(line for line in "".join(cell["source"]).splitlines(True)
                           if not line.lstrip().startswith(("%", "!")))
            body = [node for node in ast.parse(text).body if isinstance(node, keep)]
            exec(compile(ast.Module(body=body, type_ignores=[]), name, "exec"), ns)
    return ns


@st.cache_resource(show_spinner="Loading MovieLens...")
def data():
    """Prepared split plus the tables that link model indices to real IDs."""
    p = project_code()
    train, val, test, n_users, n_items, positives = p["load_dataset"]()
    ratings, movies = p["load_ratings"](), p["load_movies"]()
    liked = ratings[ratings.rating >= 4]
    counts = liked.user_id.value_counts()
    liked = liked[liked.user_id.isin(counts[counts >= 3].index)]
    return {"train": train, "val": val, "n_users": n_users, "n_items": n_items,
            "positives": positives, "ratings": ratings,
            "movies": movies.set_index("item_id"),
            "users": sorted(liked.user_id.unique().tolist()),
            "items": sorted(liked.item_id.unique().tolist())}


@st.cache_resource(show_spinner="Training the model. The first time takes a while...")
def model(name):
    """Return a trained model, using saved weights when they exist."""
    p, d = project_code(), data()
    torch.manual_seed(0)
    np.random.seed(0)
    if name == "neumf":
        net = p["NeuMF"](d["n_users"], d["n_items"], 64, 64, (32, 16, 8))
    else:
        net = p["BPRMF"](d["n_users"], d["n_items"], 64)
    net.to(DEVICE)
    path = WEIGHTS / f"{name}.pt"
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=DEVICE))
    else:
        args = (net, d["train"], d["val"], d["n_items"], d["positives"])
        if name == "neumf":
            net = p["train_and_validate"](*args, DEVICE, epochs=100, patience=10, seed=0)
        else:
            net = p["train_bpr"](*args, device=DEVICE, epochs=100, patience=10,
                                 lr=1e-3, weight_decay=1e-6, seed=0)
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), path)
    return net.eval()


def top_movies(scores, hidden_ids, n):
    """Return the n best movies, hiding the ones in hidden_ids."""
    d = data()
    scores = np.array(scores, dtype=float)
    scores[np.isin(d["items"], list(hidden_ids))] = -np.inf
    order = np.argsort(-scores)[:n]
    out = d["movies"].loc[[d["items"][j] for j in order], ["title", "genres"]].reset_index(drop=True)
    out["genres"] = out.genres.str.replace("|", ", ", regex=False)
    low = scores[np.isfinite(scores)].min()
    out["match"] = (scores[order] - low) / (scores[order][0] - low)
    return out


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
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


def recommend_knn():
    """Lightweight recommendation page using Item-kNN."""
    st.title("Get recommendations (Item-kNN)")
    need_data()
    ratings, movies, liked, items, _ = build_knn()
    st.caption("This live demo uses Item-kNN (test Recall@10: 0.0754). It needs no training.")
    n = st.slider("Number of movies", 5, 20, 10)
    new, old = st.tabs(["I am a new user", "Existing user"])
    with new:
        picks = st.multiselect("Movies you like", list(items),
                               format_func=lambda m: movies.title[m], placeholder="Type a title")
        if picks:
            show_list(top_movies_knn(picks, picks, n))
        else:
            st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
    with old:
        user = st.selectbox("User ID", sorted(liked.user.unique()))
        mine = liked[liked.user == user].sort_values("time", ascending=False)
        with st.expander(f"Movies this user liked ({len(mine)})"):
            st.dataframe(movies.loc[mine.movie, ["title", "genres"]], hide_index=True)
        show_list(top_movies_knn(mine.movie, ratings[ratings.user == user].movie, n))


def existing_user(name, label, default):
    """Recommendations for a user who is in the training data (neural model)."""
    st.title(f"Existing user with {label}")
    need_data()
    d = data()
    n = st.slider("Number of movies", 5, 20, 10)
    user = st.selectbox("User ID", d["users"], index=d["users"].index(default))
    rated = d["ratings"][d["ratings"].user_id == user]
    mine = rated[rated.rating >= 4].sort_values("timestamp", ascending=False)
    with st.expander(f"Movies this user liked ({len(mine)})"):
        st.dataframe(d["movies"].loc[mine.item_id, ["title", "genres"]], hide_index=True)
    net = model(name)
    users = torch.full((d["n_items"],), d["users"].index(user), device=DEVICE)
    items = torch.arange(d["n_items"], device=DEVICE)
    with torch.no_grad():
        scores = net(users, items).flatten().cpu().numpy()
    show_list(top_movies(scores, rated.item_id, n))


def neumf_demo():
    existing_user("neumf", "NeuMF", 13)


def bpr_demo():
    existing_user("bpr", "BPR-MF", 1)


def new_user_demo():
    """Learn one vector for a new user while the movie embeddings stay fixed."""
    st.title("New user with BPR-MF")
    need_data()
    d = data()
    n = st.slider("Number of movies", 5, 20, 10)
    picks = st.multiselect("Movies you like", d["items"],
                           format_func=lambda m: d["movies"].title[m], placeholder="Type a title")
    if not picks:
        st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
        return
    movie_vectors = model("bpr").item_emb.weight.detach()
    torch.manual_seed(0)
    liked = [d["items"].index(m) for m in picks]
    pos = torch.tensor(liked, device=DEVICE).repeat(20)
    pool = torch.tensor([i for i in range(d["n_items"]) if i not in set(liked)], device=DEVICE)
    vector = torch.zeros(movie_vectors.shape[1], device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([vector], lr=0.05)
    for _ in range(200):
        neg = pool[torch.randint(len(pool), (len(pos),), device=DEVICE)]
        difference = (movie_vectors[pos] - movie_vectors[neg]) @ vector
        loss = -torch.nn.functional.logsigmoid(difference).mean() + 0.05 * vector.pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    show_list(top_movies((movie_vectors @ vector.detach()).cpu().numpy(), picks, n))


def neumf_new_user_scores(net, liked, n_items, device, steps=200):
    """Learn the two vectors of a new user (GMF and MLP). The trained model stays frozen."""
    torch.manual_seed(0)
    g0 = net.gmf.user_embed.weight.detach().mean(0)   # start from the average user
    m0 = net.mlp.user_embed.weight.detach().mean(0)
    g, m = g0.clone().requires_grad_(), m0.clone().requires_grad_()
    gmf_items = net.gmf.item_embed.weight.detach()
    mlp_items = net.mlp.item_embed.weight.detach()

    def logits(ids):
        gmf_out = g * gmf_items[ids]
        mlp_out = net.mlp.mlp(torch.cat([m.expand(len(ids), -1), mlp_items[ids]], dim=-1))
        return net.final(torch.cat([gmf_out, mlp_out], dim=-1)).squeeze(-1)

    pos = torch.tensor(liked, device=device).repeat(20)
    pool = torch.tensor([i for i in range(n_items) if i not in set(liked)], device=device)
    labels = torch.cat([torch.ones(len(pos)), torch.zeros(4 * len(pos))]).to(device)
    optimizer = torch.optim.Adam([g, m], lr=0.01)
    for _ in range(steps):
        neg = pool[torch.randint(len(pool), (4 * len(pos),), device=device)]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits(torch.cat([pos, neg])), labels)
        loss = loss + 0.005 * ((g - g0).pow(2).sum() + (m - m0).pow(2).sum())
        g.grad, m.grad = torch.autograd.grad(loss, [g, m])
        optimizer.step()
    with torch.no_grad():
        return logits(torch.arange(n_items, device=device))


def neumf_new_user_demo():
    """Recommendations from NeuMF for a user who is not in the training data."""
    st.title("New user with NeuMF")
    need_data()
    d = data()
    n = st.slider("Number of movies", 5, 20, 10)
    picks = st.multiselect("Movies you like", d["items"],
                           format_func=lambda m: d["movies"].title[m], placeholder="Type a title")
    if not picks:
        st.info("Choose at least one movie. Three or more gives a better picture of your taste.")
        return
    net = model("neumf")
    chosen = [d["items"].index(m) for m in picks]
    scores = neumf_new_user_scores(net, chosen, d["n_items"], DEVICE)
    show_list(top_movies(scores.cpu().numpy(), picks, n))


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


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
st.navigation([
    st.Page(overview, title="Overview", default=True),
    st.Page(recommend_knn, title="Recommend (Item-kNN)"),
    st.Page(neumf_demo, title="Existing user (NeuMF)"),
    st.Page(bpr_demo, title="Existing user (BPR-MF)"),
    st.Page(new_user_demo, title="New user (BPR-MF)"),
    st.Page(neumf_new_user_demo, title="New user (NeuMF)"),
    st.Page(results, title="Results"),
    st.Page(run, title="Run"),
]).run()
"""Compare MostPop / GMF / MLP / NeuMF / BPR-MF on the TEST set (3 seeds).
Resumable. Run from the project root:  python -m experiments.compare"""
import os
import numpy as np
import pandas as pd
import torch

from src.data.load_data import load_dataset
from src.models.gmf import GMF
from src.models.mlp import MLP
from src.models.neumf import NeuMF
from src.models.bpr import BPRMF, train_bpr
from src.models.itemknn import ItemKNN
from src.train import train_and_validate
from src.evaluation.evaluation import evaluate_model
from src.evaluation.metrics import evaluate_ranking

# ---- set from YOUR validation results ----
DIM = 64                    # best in the embedding ablation
LAYERS = (32, 16, 8)        # depth made no significant difference; keep it fixed
BPR_LR, BPR_WD = 3e-3, 1e-6
ITEMKNN_K, ITEMKNN_SHRINK = 20, 10   # from experiments/tune_itemknn.py (validation)
EPOCHS = 100
PATIENCE = 10
SEEDS = [0, 1, 2]
K_LIST = (5, 10, 20)
RESULTS_DIR = os.environ.get("NCF_RESULTS_DIR",
                             os.path.join(os.path.dirname(__file__), "..", "results"))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {dev}")
    tr, va, te, nu, ni, pos = load_dataset()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    raw_path = os.path.join(RESULTS_DIR, "comparison_raw.csv")
    rows = pd.read_csv(raw_path).to_dict("records") if os.path.exists(raw_path) else []
    done = {(r["model"], r["seed"]) for r in rows}

    def save(name, seed, m):
        rows.append({"model": name, "seed": seed, **m})
        pd.DataFrame(rows).to_csv(raw_path, index=False)

    # MostPopular sanity baseline (deterministic -> a single run)
    if ("MostPop", 0) not in done:
        popularity = np.bincount(tr["item_idx"].to_numpy(), minlength=ni).astype(float)
        score_fn = lambda users, items: np.tile(popularity[items], (len(users), 1))
        m = evaluate_ranking(score_fn, te, tr, ni, k_list=K_LIST, exclude_df=va)
        save("MostPop", 0, m)
        print("MostPop:", m)

    # Item-kNN baseline (deterministic -> a single run)
    if ("ItemKNN", 0) not in done:
        knn = ItemKNN(nu, ni, ITEMKNN_K, ITEMKNN_SHRINK).fit(tr)
        m = evaluate_ranking(knn.score_fn(), te, tr, ni, k_list=K_LIST, exclude_df=va)
        save("ItemKNN", 0, m)
        print("ItemKNN:", m)

    builders = {
        "GMF":   lambda: GMF(nu, ni, DIM),
        "MLP":   lambda: MLP(nu, ni, DIM, LAYERS),
        "NeuMF": lambda: NeuMF(nu, ni, DIM, DIM, LAYERS),
    }

    for seed in SEEDS:
        for name, build in builders.items():
            if (name, seed) in done:
                print(f"Skipping {name} seed {seed}"); continue
            print(f"\n=== {name} | seed {seed} ===")
            torch.manual_seed(seed)
            model = train_and_validate(build().to(dev), tr, va, ni, pos, dev,
                                       epochs=EPOCHS, patience=PATIENCE, seed=seed)
            m = evaluate_model(model, te, tr, ni, k_list=K_LIST, device=dev, exclude_df=va)
            save(name, seed, m)

        if ("BPR-MF", seed) in done:
            print(f"Skipping BPR-MF seed {seed}"); continue
        print(f"\n=== BPR-MF | seed {seed} ===")
        torch.manual_seed(seed)
        bpr = train_bpr(BPRMF(nu, ni, DIM), tr, va, ni, pos, device=dev,
                        epochs=EPOCHS, lr=BPR_LR, weight_decay=BPR_WD,
                        patience=PATIENCE, seed=seed)
        m = evaluate_model(bpr, te, tr, ni, k_list=K_LIST, device=dev, exclude_df=va)
        save("BPR-MF", seed, m)

    raw = pd.DataFrame(rows)
    metrics = [c for c in raw.columns if c not in ("model", "seed")]
    summary = raw.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)
    print("\n=== TEST RESULTS (mean over seeds) ===")
    print(raw.groupby("model")[metrics].mean().round(4).to_string())


if __name__ == "__main__":
    main()
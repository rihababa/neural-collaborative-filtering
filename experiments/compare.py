"""Compare GMF / MLP / NeuMF / BPR-MF on the TEST set (3 seeds, mean +- std).
Run from the project root:  python -m experiments.compare"""
import os
import pandas as pd
import torch

from src.data.load_data import load_dataset
from src.models.gmf import GMF
from src.models.mlp import MLP
from src.models.neumf import NeuMF
from src.bpr import BPRMF, train_bpr
from src.train import train_and_validate
from src.evaluation import evaluate_model

# >>> set these from YOUR ablation results (results/ablation_*.csv) <<<
DIM = 32
LAYERS = (32, 16, 8)
EPOCHS = 30
SEEDS = [0, 1, 2]
K_LIST = (5, 10, 20)
RESULTS_DIR = os.environ.get("NCF_RESULTS_DIR",
                             os.path.join(os.path.dirname(__file__), "..", "results"))

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {dev}")
    tr, va, te, nu, ni, pos = load_dataset()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    builders = {
        "GMF":   lambda: GMF(nu, ni, DIM),
        "MLP":   lambda: MLP(nu, ni, DIM, LAYERS),
        "NeuMF": lambda: NeuMF(nu, ni, DIM, DIM, LAYERS),
    }

    rows = []
    for seed in SEEDS:
        for name, build in builders.items():
            print(f"\n=== {name} | seed {seed} ===")
            torch.manual_seed(seed)
            model = train_and_validate(build().to(dev), tr, va, ni, pos, dev,
                                       epochs=EPOCHS, seed=seed)
            m = evaluate_model(model, te, tr, ni, k_list=K_LIST, device=dev, exclude_df=va)
            rows.append({"model": name, "seed": seed, **m})

        print(f"\n=== BPR-MF | seed {seed} ===")
        torch.manual_seed(seed)
        bpr = train_bpr(BPRMF(nu, ni, DIM), tr, va, ni, pos, device=dev,
                        epochs=EPOCHS, weight_decay=0.0, seed=seed)
        m = evaluate_model(bpr, te, tr, ni, k_list=K_LIST, device=dev, exclude_df=va)
        rows.append({"model": "BPR-MF", "seed": seed, **m})

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS_DIR, "comparison_raw.csv"), index=False)

    metrics = [c for c in raw.columns if c not in ("model", "seed")]
    summary = raw.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)

    print("\n=== TEST RESULTS (mean over seeds) ===")
    print(raw.groupby("model")[metrics].mean().round(4).to_string())


if __name__ == "__main__":
    main()
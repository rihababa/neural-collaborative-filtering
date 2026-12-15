"""Small validation-only grid for BPR-MF. Run: python -m experiments.tune_bpr"""
import os
import pandas as pd
import torch
from src.data.load_data import load_dataset
from src.models.bpr import BPRMF, train_bpr

DIM = 64
RESULTS_DIR = os.environ.get("NCF_RESULTS_DIR",
                             os.path.join(os.path.dirname(__file__), "..", "results"))

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tr, va, te, nu, ni, pos = load_dataset()
    path = os.path.join(RESULTS_DIR, "bpr_tuning.csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["lr"], r["weight_decay"]) for r in rows}

    for lr in (1e-3, 3e-3, 1e-2):
        for wd in (0.0, 1e-6, 1e-5):
            if (lr, wd) in done:
                continue
            print(f"\n=== BPR lr={lr} wd={wd} ===")
            _, m = train_bpr(BPRMF(nu, ni, DIM), tr, va, ni, pos, device=dev,
                             epochs=100, lr=lr, weight_decay=wd, patience=10,
                             return_metrics=True)
            rows.append({"lr": lr, "weight_decay": wd, **m})
            pd.DataFrame(rows).to_csv(path, index=False)

    df = pd.DataFrame(rows).sort_values("Recall@10", ascending=False)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
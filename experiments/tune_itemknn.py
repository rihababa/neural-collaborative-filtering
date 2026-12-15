"""Validation-only grid for Item-kNN. Run: python -m experiments.tune_itemknn"""
import os
import pandas as pd
from src.data.load_data import load_dataset
from src.models.itemknn import ItemKNN
from src.evaluation.metrics import evaluate_ranking

RESULTS_DIR = os.environ.get("NCF_RESULTS_DIR",
                             os.path.join(os.path.dirname(__file__), "..", "results"))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tr, va, te, nu, ni, pos = load_dataset()
    rows = []
    for k in (10, 20, 50, 100, 200):
        for shrink in (0, 10, 50):
            model = ItemKNN(nu, ni, k=k, shrink=shrink).fit(tr)
            m = evaluate_ranking(model.score_fn(), va, tr, ni, k_list=(10,))
            rows.append({"k": k, "shrink": shrink, **m})
            print(rows[-1])
    df = pd.DataFrame(rows).sort_values("Recall@10", ascending=False)
    df.to_csv(os.path.join(RESULTS_DIR, "itemknn_tuning.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
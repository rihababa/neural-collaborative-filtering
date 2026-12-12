"""
Ablation study for NeuMF (resumable).
1. MLP depth: 1, 2, 3, 4 hidden layers.
2. Embedding dimension: 8, 16, 32, 64.
Each configuration uses seeds 0, 1, 2. Validation set only (test set not used).
Every finished run is saved immediately; if the session dies, run the same
command again and the finished runs are skipped.

Run from the project root:  python -m experiments.ablation
Optional: NCF_RESULTS_DIR=<folder> to save results elsewhere (e.g. Google Drive),
          ABLATION_PARTS=embedding to run only one part.
"""
import os
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.models.neumf import NeuMF
from src.train import train_and_validate
from src.data.load_data import load_dataset

EPOCHS = 30
PATIENCE = 5
NUM_NEG = 4
SEEDS = [0, 1, 2]

RESULTS_DIR = os.environ.get(
    "NCF_RESULTS_DIR",
    os.path.join(os.path.dirname(__file__), "..", "results"),
)
PARTS = os.environ.get("ABLATION_PARTS", "depth,embedding").split(",")


def tower(depth, last=8):
    """depth=1 -> (8,), 2 -> (16, 8), 3 -> (32, 16, 8), 4 -> (64, 32, 16, 8)."""
    return tuple(last * 2 ** (depth - 1 - d) for d in range(depth))


def save_ablation_plot(df, x_column, x_label, title, filename):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = df[x_column]
    ax.errorbar(x, df["Recall@10_mean"], yerr=df["Recall@10_std"],
                marker="o", capsize=4, label="Recall@10")
    ax.errorbar(x, df["NDCG@10_mean"], yerr=df["NDCG@10_std"],
                marker="s", capsize=4, label="NDCG@10")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Validation score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.legend()
    path = os.path.join(RESULTS_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Plot saved: {path}")


def run_grid(key, values, build_model, run, raw_path):
    """Run every (value, seed); save after each run; skip runs already saved."""
    rows = pd.read_csv(raw_path).to_dict("records") if os.path.exists(raw_path) else []
    done = {(r[key], r["seed"]) for r in rows}
    for v in values:
        for seed in SEEDS:
            if (v, seed) in done:
                print(f"Skipping {key}={v}, seed={seed} (already done)")
                continue
            print(f"\n=== {key}: {v}, seed: {seed} ===")
            torch.manual_seed(seed)
            metrics = run(build_model(v), seed)
            rows.append({key: v, "seed": seed, **metrics})
            pd.DataFrame(rows).to_csv(raw_path, index=False)   # checkpoint
    return pd.DataFrame(rows)


def summarize(raw, key):
    df = raw.groupby(key).agg({"Recall@10": ["mean", "std"],
                               "NDCG@10": ["mean", "std"]}).reset_index()
    df.columns = [key, "Recall@10_mean", "Recall@10_std",
                  "NDCG@10_mean", "NDCG@10_std"]
    return df


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Saving results to: {os.path.abspath(RESULTS_DIR)}")

    train_df, val_df, test_df, n_users, n_items, user_positives = load_dataset()

    def run(model, seed):
        _, metrics = train_and_validate(
            model.to(device), train_df, val_df, n_items, user_positives, device,
            epochs=EPOCHS, patience=PATIENCE, num_neg=NUM_NEG,
            seed=seed, return_metrics=True)
        return metrics

    if "depth" in PARTS:
        print("\n========== NEUMF DEPTH ABLATION ==========")
        raw = run_grid(
            "depth", range(1, 5),
            lambda d: NeuMF(n_users, n_items, gmf_dim=32, mlp_dim=32, mlp_layers=tower(d)),
            run, os.path.join(RESULTS_DIR, "ablation_depth_raw.csv"))
        df = summarize(raw, "depth")
        df.to_csv(os.path.join(RESULTS_DIR, "ablation_depth.csv"), index=False)
        print("\nDepth ablation results:")
        print(df.to_string(index=False))
        save_ablation_plot(df, "depth", "Number of MLP hidden layers",
                           "NeuMF Depth Ablation", "ablation_depth.png")

    if "embedding" in PARTS:
        print("\n========== NEUMF EMBEDDING ABLATION ==========")
        raw = run_grid(
            "embed_dim", (8, 16, 32, 64),
            lambda d: NeuMF(n_users, n_items, gmf_dim=d, mlp_dim=d, mlp_layers=(64, 32, 16, 8)),
            run, os.path.join(RESULTS_DIR, "ablation_embedding_raw.csv"))
        df = summarize(raw, "embed_dim")
        df.to_csv(os.path.join(RESULTS_DIR, "ablation_embedding.csv"), index=False)
        print("\nEmbedding dimension results:")
        print(df.to_string(index=False))
        save_ablation_plot(df, "embed_dim", "Embedding dimension",
                           "NeuMF Embedding Dimension Ablation", "ablation_embedding.png")

    print("\nABLATION STUDY COMPLETED")


if __name__ == "__main__":
    main()
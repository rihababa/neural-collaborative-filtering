
"""
Ablation study for NeuMF.

Experiments:
1. MLP depth: 1, 2, 3, and 4 hidden layers.
2. Embedding dimension: 8, 16, 32, and 64.

Each configuration is evaluated using seeds 0, 1, and 2.

Metrics:
- Recall@10
- NDCG@10

Results are saved in the results/ directory.
The test set is not used.
"""

import os
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.models.neumf import NeuMF
from src.train import train_and_validate
from src.data.load_data import load_dataset


# Experiment settings
EPOCHS = 30
PATIENCE = 5
NUM_NEG = 4
SEEDS = [0, 1, 2]

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "results"
)


def tower(depth, last=8):
    """
    Create the MLP hidden layers for a given depth.

    Examples:
    depth=1 -> (8,)
    depth=2 -> (16, 8)
    depth=3 -> (32, 16, 8)
    depth=4 -> (64, 32, 16, 8)
    """
    return tuple(
        last * 2 ** (depth - 1 - d)
        for d in range(depth)
    )


def save_ablation_plot(df, x_column, x_label, title, filename):
    """
    Plot Recall@10 and NDCG@10 with standard deviation error bars.
    Save the figure as a PNG file.
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    x = df[x_column]

    # Recall@10
    ax.errorbar(
        x,
        df["Recall@10_mean"],
        yerr=df["Recall@10_std"],
        marker="o",
        capsize=4,
        label="Recall@10"
    )

    # NDCG@10
    ax.errorbar(
        x,
        df["NDCG@10_mean"],
        yerr=df["NDCG@10_std"],
        marker="s",
        capsize=4,
        label="NDCG@10"
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Validation score")
    ax.set_title(title)

    ax.set_xticks(x)
    ax.set_ylim(0, 1.05)

    ax.grid(True, alpha=0.3)
    ax.legend()

    output_path = os.path.join(
        RESULTS_DIR,
        filename
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Plot saved: {output_path}")


def main():

    # Select CPU or GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load the dataset
    train_df, val_df, test_df, n_users, n_items, user_positives = load_dataset()

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Training and validation function
    def run(model, seed):

        _, metrics = train_and_validate(
            model.to(device),
            train_df,
            val_df,
            n_items,
            user_positives,
            device,
            epochs=EPOCHS,
            patience=PATIENCE,
            num_neg=NUM_NEG,
            seed=seed,
            return_metrics=True
        )

        return metrics

    # =====================================================
    # 1. NeuMF DEPTH ABLATION
    # =====================================================

    print("\n========== NEUMF DEPTH ABLATION ==========")

    depth_results = []

    for depth in range(1, 5):

        layers = tower(depth)

        for seed in SEEDS:

            print(
                f"\n=== Depth: {depth}, "
                f"Seed: {seed}, Layers: {layers} ==="
            )

            # Reproducible model initialization
            torch.manual_seed(seed)

            model = NeuMF(
                n_users,
                n_items,
                gmf_dim=32,
                mlp_dim=32,
                mlp_layers=layers
            )

            metrics = run(model, seed)

            depth_results.append({
                "depth": depth,
                "seed": seed,
                **metrics
            })

    # Convert results to DataFrame
    depth_raw = pd.DataFrame(depth_results)

    # Calculate mean and standard deviation
    depth_df = depth_raw.groupby("depth").agg({
        "Recall@10": ["mean", "std"],
        "NDCG@10": ["mean", "std"]
    }).reset_index()

    depth_df.columns = [
        "depth",
        "Recall@10_mean",
        "Recall@10_std",
        "NDCG@10_mean",
        "NDCG@10_std"
    ]

    # Save CSV
    depth_df.to_csv(
        os.path.join(RESULTS_DIR, "ablation_depth.csv"),
        index=False
    )

    print("\nDepth ablation results:")
    print(depth_df.to_string(index=False))

    # Save depth plot
    save_ablation_plot(
        depth_df,
        "depth",
        "Number of MLP hidden layers",
        "NeuMF Depth Ablation",
        "ablation_depth.png"
    )

    # =====================================================
    # 2. NEUMF EMBEDDING DIMENSION ABLATION
    # =====================================================

    print("\n========== NEUMF EMBEDDING ABLATION ==========")

    embedding_results = []

    for dim in (8, 16, 32, 64):

        for seed in SEEDS:

            print(
                f"\n=== Embedding dimension: {dim}, "
                f"Seed: {seed} ==="
            )

            # Reproducible model initialization
            torch.manual_seed(seed)

            model = NeuMF(
                n_users,
                n_items,
                gmf_dim=dim,
                mlp_dim=dim,
                mlp_layers=(64, 32, 16, 8)
            )

            metrics = run(model, seed)

            embedding_results.append({
                "embed_dim": dim,
                "seed": seed,
                **metrics
            })

    # Convert results to DataFrame
    emb_raw = pd.DataFrame(embedding_results)

    # Calculate mean and standard deviation
    emb_df = emb_raw.groupby("embed_dim").agg({
        "Recall@10": ["mean", "std"],
        "NDCG@10": ["mean", "std"]
    }).reset_index()

    emb_df.columns = [
        "embed_dim",
        "Recall@10_mean",
        "Recall@10_std",
        "NDCG@10_mean",
        "NDCG@10_std"
    ]

    # Save CSV
    emb_df.to_csv(
        os.path.join(RESULTS_DIR, "ablation_embedding.csv"),
        index=False
    )

    print("\nEmbedding dimension results:")
    print(emb_df.to_string(index=False))

    # Save embedding plot
    save_ablation_plot(
        emb_df,
        "embed_dim",
        "Embedding dimension",
        "NeuMF Embedding Dimension Ablation",
        "ablation_embedding.png"
    )

    print("\n========================================")
    print("ABLATION STUDY COMPLETED")
    print("All CSV files and plots have been saved.")
    print("========================================")


if __name__ == "__main__":
    main()

"""
Ablation study (validation metrics only, the test set is not touched):
  1. MLP depth      : MLP model with 0..4 hidden layers (tower halves, ends at 8)
  2. Embedding dim  : NeuMF with embedding size 8, 16, 32, 64
Results are saved to results/ablation_depth.csv and results/ablation_embedding.csv
"""
import os
import pandas as pd
import torch

from src.models.mlp import MLP
from src.models.neumf import NeuMF
from src.train import train_and_validate
from src.data.load_data import load_dataset

EPOCHS = 10
NUM_NEG = 4
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def tower(depth, last=8):
    """depth=3 -> (32, 16, 8); depth=0 -> () i.e. embeddings go straight to the output."""
    return tuple(last * 2 ** (depth - 1 - d) for d in range(depth))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, test_df, n_users, n_items, user_positives = load_dataset()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    def run(model):
        _, metrics = train_and_validate(model.to(device), train_df, val_df, n_items,
                                        user_positives, device, epochs=EPOCHS,
                                        num_neg=NUM_NEG, return_metrics=True)
        return metrics

    # 1) MLP depth
    rows = []
    for depth in range(5):
        layers = tower(depth)
        print(f"\n=== MLP depth {depth}  layers={layers} ===")
        torch.manual_seed(42)
        metrics = run(MLP(n_users, n_items, embed_dim=32, layers=layers))
        rows.append({"depth": depth, "layers": str(layers), **metrics})
    depth_df = pd.DataFrame(rows)
    depth_df.to_csv(os.path.join(RESULTS_DIR, "ablation_depth.csv"), index=False)
    print(depth_df)

    # 2) Embedding dimension
    rows = []
    for dim in (8, 16, 32, 64):
        print(f"\n=== NeuMF embedding dim {dim} ===")
        torch.manual_seed(42)
        metrics = run(NeuMF(n_users, n_items, gmf_dim=dim, mlp_dim=dim,
                            mlp_layers=(64, 32, 16, 8)))
        rows.append({"embed_dim": dim, **metrics})
    emb_df = pd.DataFrame(rows)
    emb_df.to_csv(os.path.join(RESULTS_DIR, "ablation_embedding.csv"), index=False)
    print(emb_df)


if __name__ == "__main__":
    main()
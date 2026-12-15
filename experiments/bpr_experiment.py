import torch
from src.models.bpr import BPRMF, train_bpr
from src.evaluation.evaluation import evaluate_model
from src.data.load_data import load_dataset


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, test_df, n_users, n_items, user_positives = load_dataset()

    model = BPRMF(n_users, n_items, emb_dim=64)
    model = train_bpr(model, train_df, val_df, n_items, user_positives,
                      device=device, epochs=30)

    test_metrics = evaluate_model(model, test_df, train_df, n_items,
                                  k_list=(5, 10, 20), device=device, exclude_df=val_df)
    print("\nBPR-MF test results:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
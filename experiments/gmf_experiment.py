import torch
from src.models.gmf import GMF
from src.train import train_and_validate
from src.evaluation.evaluation import evaluate_model
from src.data.load_data import load_dataset


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, test_df, n_users, n_items, user_positives = load_dataset()

    model = GMF(n_users=n_users, n_items=n_items, embed_dim=64).to(device)

    model = train_and_validate(
        model, train_df, val_df, n_items, user_positives,
        device, epochs=30, batch_size=1024, num_neg=4, lr=1e-3,
    )

    test_metrics = evaluate_model(model, test_df, train_df, n_items,
                                  k_list=(5, 10, 20), device=device, exclude_df=val_df)
    print("\nGMF test results:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
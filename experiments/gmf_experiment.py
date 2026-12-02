"""End-to-end GMF experiment: load -> preprocess -> train -> evaluate."""
import torch
import torch.optim as optim

from src.data.load_data import load_ratings
from src.data.preprocessing import filter_positive, remap_ids, leave_one_out_split
from src.models.gmf import GMF
from src.train import make_bce_loader, train_epoch
from src.evaluate import evaluate_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ratings = load_ratings()
    ratings = filter_positive(ratings, threshold=4)
    ratings, u2i, i2i = remap_ids(ratings)

    train_df, val_df, test_df = leave_one_out_split(ratings)
    n_users, n_items = len(u2i), len(i2i)

    user_positives = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    model = GMF(n_users, n_items, embed_dim=32).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    loader = make_bce_loader(
        train_df, batch_size=1024, num_neg=4,
        n_items=n_items, user_positives=user_positives,
    )

    for epoch in range(10):
        loss = train_epoch(model, loader, optimizer, device)
        metrics = evaluate_model(model, test_df, train_df, n_items, k=10, device=device)
        print(f"epoch {epoch+1}  loss={loss:.4f}  HR@10={metrics['HR@10']:.4f}  NDCG@10={metrics['NDCG@10']:.4f}")


if __name__ == "__main__":
    main()
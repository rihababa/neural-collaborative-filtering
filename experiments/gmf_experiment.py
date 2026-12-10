import torch
import pandas as pd
from src.models.gmf import GMF
from src.train import train_and_validate
from src.evaluation import evaluate_model
from src.data.load_data import prepare_data # Import your function

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load and prepare REAL data using your function
    print("Loading MovieLens 1M data...")
    train_df, val_df, test_df, n_users, n_items = prepare_data(threshold=4)
    
    # RENAME COLUMNS: Our training loop expects 'user_idx' and 'item_idx'
    for df in [train_df, val_df, test_df]:
        df.rename(columns={"user": "user_idx", "item": "item_idx"}, inplace=True)

    print(f"Loaded {len(train_df)} train, {len(val_df)} val, {len(test_df)} test interactions.")
    print(f"Users: {n_users}, Items: {n_items}")

    # 2. Create user_positives (ALL known interactions for negative sampling)
    # We combine train + val + test so the model never samples a known positive as a negative
    all_df = pd.concat([train_df, val_df, test_df])
    user_positives = all_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    # 3. Initialize Model
    model = GMF(n_users=n_users, n_items=n_items, embed_dim=64).to(device)

    # 4. Train & Validate
    print("Starting training...")
    model = train_and_validate(
        model, train_df, val_df, n_items, user_positives, 
        device, epochs=30, batch_size=1024, num_neg=8, lr=1e-3
    )

    # 5. Final Test
    print("\nEvaluating on Test Set...")
    test_metrics = evaluate_model(model, test_df, train_df, n_items, k_list=(5, 10, 20), device=device)
    
    print("\nFinal Test Results:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

if __name__ == "__main__":
    main()
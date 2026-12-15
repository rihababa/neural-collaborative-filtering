
import numpy as np
import torch

from src.data.load_data import load_dataset, load_ratings, load_movies
from src.models.bpr import BPRMF, train_bpr


# ==================================================
# 1. LOAD DATASET
# ==================================================

train, val, test, n_users, n_items, user_positives = load_dataset()

print(f"Loaded {len(train)} train, {len(val)} validation, {len(test)} test interactions.")
print(f"Users: {n_users}, Items: {n_items}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ==================================================
# 2. MAP ORIGINAL MOVIELENS IDs
# ==================================================

ratings = load_ratings()
ratings = ratings[ratings["rating"] >= 4]

user_counts = ratings["user_id"].value_counts()
valid_users = sorted(user_counts[user_counts >= 3].index)

ratings = ratings[ratings["user_id"].isin(valid_users)]

user_ids = sorted(ratings["user_id"].unique())
item_ids = sorted(ratings["item_id"].unique())


# ==================================================
# 3. SELECT USER 4277
# ==================================================

raw_user_id = 4277
user_idx = user_ids.index(raw_user_id)

print(f"\nSelected MovieLens user ID: {raw_user_id}")
print(f"Internal user index: {user_idx}")


# ==================================================
# 4. TRAIN BPR-MF
# ==================================================

DIM = 64
LR = 3e-3
WEIGHT_DECAY = 1e-6
EPOCHS = 100
PATIENCE = 10
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)

model = BPRMF(n_users, n_items, DIM).to(device)

print("\nTraining BPR-MF...")

model = train_bpr(
    model,
    train,
    val,
    n_items,
    user_positives,
    device=device,
    epochs=EPOCHS,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    patience=PATIENCE,
    seed=SEED
)


# ==================================================
# 5. SCORE ALL MOVIES FOR USER 4277
# ==================================================

model.eval()

with torch.no_grad():
    users = torch.full(
        (n_items,),
        user_idx,
        dtype=torch.long,
        device=device
    )

    items = torch.arange(
        n_items,
        dtype=torch.long,
        device=device
    )

    scores = model(users, items).cpu().numpy()


# ==================================================
# 6. EXCLUDE TRAINING AND VALIDATION MOVIES
# ==================================================

seen_items = set(user_positives.get(user_idx, set()))

val_items = set(
    val.loc[val["user_idx"] == user_idx, "item_idx"].tolist()
)

scores[list(seen_items | val_items)] = -np.inf


# ==================================================
# 7. EVALUATE THE HIDDEN TEST MOVIE
# ==================================================

raw_test_item_id = 2675
target_item_idx = item_ids.index(raw_test_item_id)

target_score = scores[target_item_idx]
target_rank = 1 + int(np.sum(scores > target_score))

movies = load_movies()

target_title = movies.loc[
    movies["item_id"] == raw_test_item_id, "title"
].iloc[0]

print("\n" + "=" * 55)
print("HIDDEN TEST MOVIE EVALUATION")
print("=" * 55)

print("Actual movie:", target_title)
print("Actual rating: 4/5")
print(f"BPR score: {target_score:.4f}")
print(f"Rank among unseen movies: {target_rank}")
print("Hit@10:", "YES" if target_rank <= 10 else "NO")


# ==================================================
# 8. DISPLAY TOP 10 RECOMMENDATIONS
# ==================================================

top_indices = np.argsort(-scores)[:10]

print("\n" + "=" * 55)
print(f"TOP 10 RECOMMENDATIONS FOR USER {raw_user_id}")
print("=" * 55)

for rank, item_idx in enumerate(top_indices, start=1):

    raw_item_id = item_ids[item_idx]

    title = movies.loc[
        movies["item_id"] == raw_item_id, "title"
    ].iloc[0]

    print(f"{rank:2}. {title:45} Score: {scores[item_idx]:.4f}")


# ==================================================
# 9. SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("SUMMARY")
print("=" * 55)

print("Training movies excluded:", len(seen_items))
print("Validation movies excluded:", len(val_items))
print("Test movie:", target_title)
print("Test movie rank:", target_rank)

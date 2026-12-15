"""Run from the project root:  python -m src.test.test_evaluation"""
import torch
from src.models.gmf import GMF
from src.evaluation.evaluation import evaluate_model
from src.data.load_data import prepare_data

train, val, test, n_users, n_items = prepare_data(threshold=4)

# use only 300 users so the test is fast
small_test = test[test.user_idx < 300]
small_val = val[val.user_idx < 300]

torch.manual_seed(0)
model = GMF(n_users, n_items, embed_dim=32)      # untrained model

m = evaluate_model(model, small_test, train, n_items,
                   k_list=(5, 10, 20), exclude_df=small_val)
print(m)

assert set(m.keys()) == {"Recall@5", "Recall@10", "Recall@20",
                         "NDCG@5", "NDCG@10", "NDCG@20"}
assert m["Recall@5"] <= m["Recall@10"] <= m["Recall@20"]
assert all(0.0 <= v <= 1.0 for v in m.values())
print("Step 2 OK ")
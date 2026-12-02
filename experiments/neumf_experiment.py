import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data.load_data import prepare_data
from evaluation import build_eval_set, evaluate
from neumf import NeuMF
from mlp_experiment import train_model      # same BCE + negative sampling loop as the MLP

if __name__ == "__main__":
    train, val, test, n_users, n_items = prepare_data()

    # validation candidates are used while training; test candidates only once, at the end
    v_users, v_cands = build_eval_set(val, [train], n_items)
    t_users, t_cands = build_eval_set(test, [train, val], n_items)

    model = NeuMF(n_users, n_items, gmf_dim=32, mlp_dim=32, mlp_layers=(64, 32, 16))
    train_model(model, train, n_items,
                eval_fn=lambda m: evaluate(m, v_users, v_cands, k=10), epochs=3)

    r, n = evaluate(model, t_users, t_cands, k=10)
    print(f"TEST  Recall@10={r:.4f}  NDCG@10={n:.4f}")
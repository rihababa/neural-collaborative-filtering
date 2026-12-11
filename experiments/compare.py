import pandas as pd, torch
from src.data.load_data import load_dataset
from src.models.gmf import GMF
from src.models.mlp import MLP
from src.models.neumf import NeuMF
from src.bpr import BPRMF, train_bpr
from src.train import train_and_validate
from src.evaluation import evaluate_model

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te, nu, ni, pos = load_dataset()
    D = 32   # use the best value from your ablation (Step 7)
    models = {"GMF": lambda: GMF(nu, ni, D),
              "MLP": lambda: MLP(nu, ni, D, (64, 32, 16, 8)),
              "NeuMF": lambda: NeuMF(nu, ni, D, D, (64, 32, 16, 8))}
    rows = []
    for name, build in models.items():
        torch.manual_seed(42)
        m = train_and_validate(build().to(dev), tr, va, ni, pos, dev, epochs=30)
        rows.append({"model": name, **evaluate_model(m, te, tr, ni, k_list=(5,10,20), device=dev, exclude_df=va)})
    torch.manual_seed(42)
    b = train_bpr(BPRMF(nu, ni, D), tr, va, ni, pos, device=dev, epochs=30)
    rows.append({"model": "BPR-MF", **evaluate_model(b, te, tr, ni, k_list=(5,10,20), device=dev, exclude_df=va)})
    pd.DataFrame(rows).to_csv("results/comparison.csv", index=False)

if __name__ == "__main__":
    main()
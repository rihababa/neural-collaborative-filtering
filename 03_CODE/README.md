# Neural Collaborative Filtering (GMF, MLP, NeuMF) on MovieLens-1M

Course project (Project 9, Recommender Systems). PyTorch implementation of
Neural Collaborative Filtering (He et al., 2017) with implicit feedback,
compared against BPR-MF, Item-kNN and MostPop baselines, plus ablations.
Everything (models, evaluation, training, experiments, tests) is written as
Jupyter notebooks.

## Setup

- Data: MovieLens-1M. Put `ratings.dat`, `movies.dat`, `users.dat` in `data/ml-1m/`.
- Install: `pip install -r requirements.txt`
- Every notebook finds the project root itself, so run it from anywhere inside the project (in Colab: `%cd /content/neural-collaborative-filtering` first).

## Data protocol

- Implicit feedback: rating >= 4 is a positive interaction.
- Time-based leave-one-out split per user: last item = test, second to last = validation, rest = train (563,206 train / 6,035 val / 6,035 test; 6,035 users, 3,533 items).
- Training: binary cross-entropy with sampled negatives, Adam, early stopping on validation Recall@10.
- Metrics: Recall@K and NDCG@K for K = 5, 10, 20; neural models and BPR-MF use 3 seeds (mean and std).

## Project structure

| Path                                                                        | Content                                                                                          |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `src/data/load_data.ipynb`                                                  | Load MovieLens-1M, build implicit dataset and split                                              |
| `src/data/negative_sampling.ipynb`                                          | Negative sampler                                                                                 |
| `src/models/gmf.ipynb`, `mlp.ipynb`, `neumf.ipynb`                          | Neural models                                                                                    |
| `src/models/bpr.ipynb`, `itemknn.ipynb`                                     | Baselines                                                                                        |
| `src/evaluation/metrics.ipynb`, `evaluation.ipynb`                          | Recall@K, NDCG@K, ranking evaluation                                                             |
| `src/train.ipynb`, `src/train_history.ipynb`                                | Generic training loop with early stopping, training curves                                       |
| `src/test/`                                                                 | Test notebooks (metrics, evaluation, GMF, NeuMF, sampler/split)                                  |
| `experiments/`                                                              | Per-model experiments, `compare.ipynb`, `ablation.ipynb`, `tune_bpr.ipynb`, `tune_itemknn.ipynb` |
| `recommend_user.ipynb`, `recommend_neumf.ipynb`, `recommend_new_user.ipynb` | Recommendation demos                                                                             |
| `check_project.ipynb`                                                       | Checks the whole project (syntax, files, requirements, tests)                                    |
| `results/`                                                                  | CSV tables and figures                                                                           |

## How to run

1. `%run check_project.ipynb` to verify the project.
2. `experiments/compare.ipynb` for the model comparison, `experiments/ablation.ipynb` for the ablations.
3. `recommend_neumf.ipynb` for top-10 recommendations from a trained NeuMF.

## Results (test set, mean over 3 seeds where applicable)

| Model    | Recall@10 | NDCG@10 |
| -------- | --------- | ------- |
| MostPop  | 0.0406    | 0.0190  |
| Item-kNN | 0.0754    | 0.0380  |
| BPR-MF   | 0.0762    | 0.0370  |
| GMF      | 0.0727    | 0.0356  |
| MLP      | 0.0610    | 0.0289  |
| NeuMF    | 0.0729    | 0.0352  |

Ablations (validation, Recall@10): MLP depth 1 to 4 gives 0.0853 to 0.0877 (no clear trend); embedding dimension 8 / 16 / 32 / 64 gives 0.078 / 0.085 / 0.085 / 0.090 (larger is better).

Figures are in `results/figures/`.

## Reference

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., Chua, T.-S. Neural Collaborative Filtering. WWW 2017.

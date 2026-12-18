# Neural Collaborative Filtering (GMF, MLP, NeuMF) on MovieLens-1M

Project 9 - Machine Learning, Recommendation Systems 2026-2027
Ferhat Abbas University - Setif 1, 4th year, AI Engineering

## Group

| Name               | Student ID |
| ------------------ | ---------- |
| Abaoui Rihab       |            |
| Marghem Aroua Alaa |            |

Group number: ...

## What this project does

We recommend movies to users with neural networks. We built three models
in PyTorch (GMF, MLP and NeuMF, from the paper by He et al., 2017) and
compared them with three simple baselines: MostPop, Item-kNN and BPR-MF.
We also tested how the MLP depth and the embedding size change the results.

The data is MovieLens-1M. A rating of 4 or 5 counts as "the user liked it".
For each user, the last liked movie is used for testing, the one before it
for validation, and the rest for training. Models are trained with binary
cross-entropy and random negative samples (Adam optimizer), and we stop
training early when the validation Recall@10 stops improving.
We measure Recall@K and NDCG@K for K = 5, 10 and 20.

## Folder layout

```
01_REPORT/          final report, figures and result tables (results/)
02_DOCUMENTATION/   technical documentation
03_CODE/            everything below (this folder)
04_DEFENSE/         slides and demo video
05_DATASETS/        MovieLens-1M data and the download link
06_PEER_EVALUATION/ peer evaluation forms
07_EXTRA/           screenshots
```

Inside `03_CODE/`:

| Path                            | What it is                                        |
| ------------------------------- | ------------------------------------------------- |
| `src/data/`                     | loading the data, splitting it, negative sampling |
| `src/models/`                   | GMF, MLP, NeuMF, BPR-MF, Item-kNN                 |
| `src/evaluation/`               | Recall@K, NDCG@K and the evaluation loop          |
| `src/train.ipynb`               | training loop with early stopping                 |
| `src/test/`                     | tests for the metrics, the models and the split   |
| `notebooks/experiments/`        | one notebook per experiment (see below)           |
| `notebooks/recommend_*.ipynb`   | demos that give top-10 movies to a user           |
| `notebooks/check_project.ipynb` | checks that everything works                      |

Everything is written as Jupyter notebooks (`.ipynb`).

## Installation

1. Install Python 3 and open a terminal in the `03_CODE` folder.
2. Install the libraries:

```
pip install -r requirements.txt
```

3. Download the dataset. The easy way is the script (run it from the main
   project folder):

```
python 05_DATASETS/download_data.py
```

Or do it by hand: download
https://files.grouplens.org/datasets/movielens/ml-1m.zip
and extract it so that these files exist:

```
05_DATASETS/data/ml-1m/ratings.dat
05_DATASETS/data/ml-1m/movies.dat
05_DATASETS/data/ml-1m/users.dat
```

## How to run

Open the notebooks in VS Code or Jupyter. Each notebook finds the project
folder by itself, so you can open it from anywhere inside the project.

1. `notebooks/check_project.ipynb`: run it first. It should end with `ALL GOOD`.
2. `notebooks/experiments/compare.ipynb`: trains and compares all the models.
3. `notebooks/experiments/ablation.ipynb`: MLP depth and embedding size tests.
4. `notebooks/recommend_neumf.ipynb`: top-10 recommendations from NeuMF.

Other notebooks in `notebooks/experiments/`: `gmf_experiment`, `mlp_experiment`,
`neumf_experiment` (one model each), `tune_bpr` and `tune_itemknn` (choosing
the baseline settings).

The full comparison takes a long time because every neural model is trained
with 3 random seeds. The results are saved after each run, so if you stop it
you can start it again and it continues where it stopped.

## Results (test set)

Mean over 3 seeds for the neural models and BPR-MF.

| Model    | Recall@10 | NDCG@10 |
| -------- | --------- | ------- |
| MostPop  | 0.0406    | 0.0190  |
| Item-kNN | 0.0754    | 0.0380  |
| BPR-MF   | 0.0762    | 0.0370  |
| GMF      | 0.0727    | 0.0356  |
| MLP      | 0.0610    | 0.0289  |
| NeuMF    | 0.0729    | 0.0352  |

Ablations (validation, Recall@10):

- MLP depth 1 to 4: between 0.0853 and 0.0877, no clear trend.
- Embedding size 8 / 16 / 32 / 64: 0.078 / 0.085 / 0.085 / 0.090, bigger is better.

In our runs BPR-MF and Item-kNN are as good as or slightly better than the
neural models. The tables and figures are in `01_REPORT/results/`.

## Reference

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., Chua, T.-S.
Neural Collaborative Filtering. WWW 2017.
Original code: https://github.com/hexiangnan/neural_collaborative_filtering

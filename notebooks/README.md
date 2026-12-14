# Project 9 — NCF notebooks

Copy these four `.ipynb` files into your repository's `notebooks/` directory.

## Recommended order
1. `01_data_exploration.ipynb`
2. `02_data_preprocessing_and_splits.ipynb`
3. Run the existing experiment scripts and save their logs/results.
4. `03_model_training_and_evaluation.ipynb`
5. `04_results_and_ablation_analysis.ipynb`

## Dependencies
Install in the project's Python environment:
`pip install jupyter pandas numpy matplotlib seaborn`

The notebooks assume the repository contains `src/`, `experiments/`, `data/`, and `results/` at its root. MovieLens 1M `ratings.dat` should be extracted under `data/ml-1m/` or placed at `data/ratings.dat`.

## Important integration note
Only the screenshot of the project tree was available when these notebooks were authored, not the Python source files or experiment CSV schemas. The notebooks therefore avoid guessing function signatures in `src/`. The split notebook documents its own chronological leave-two-out protocol; verify that this matches the split used by your official training/evaluation pipeline before reporting results. Update the CSV paths/column names in notebooks 03 and 04 to match the artifacts your experiment scripts actually produce.

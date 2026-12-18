# Dataset

We use MovieLens-1M (about 1 million ratings from 6,040 users on 3,900 movies).

- Official page: https://grouplens.org/datasets/movielens/1m/
- Download: https://files.grouplens.org/datasets/movielens/ml-1m.zip

The easy way is to run `python 05_DATASETS/download_data.py` from the main
project folder. It downloads the zip and extracts the files for you.

By hand: download the zip, then extract it into `05_DATASETS/data/ml-1m/`.
You should then have these three files:

- `05_DATASETS/data/ml-1m/ratings.dat`
- `05_DATASETS/data/ml-1m/movies.dat`
- `05_DATASETS/data/ml-1m/users.dat`

The data files are not stored in the Git repository because they are large.

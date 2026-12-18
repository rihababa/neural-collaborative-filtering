"""Download MovieLens-1M and extract it into 05_DATASETS/data/ml-1m/.

Run it from anywhere:
    python 05_DATASETS/download_data.py

The files are not stored in Git because they are large.
Source: https://grouplens.org/datasets/movielens/1m/
"""
import os
import sys
import urllib.request
import zipfile

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
FILES = ["ratings.dat", "movies.dat", "users.dat"]


def download_movielens(url=URL, target_dir=None):
    """Download the zip and put ratings.dat, movies.dat and users.dat in target_dir."""
    if target_dir is None:
        # this script lives in 05_DATASETS/, the data goes in 05_DATASETS/data/ml-1m/
        target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ml-1m")
    os.makedirs(target_dir, exist_ok=True)

    if all(os.path.exists(os.path.join(target_dir, f)) for f in FILES):
        print("The dataset is already here:", target_dir)
        return target_dir

    zip_path = os.path.join(target_dir, "ml-1m.zip")
    print("Downloading", url)
    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base:  # skip folder entries; the zip has an "ml-1m/" folder inside
                with open(os.path.join(target_dir, base), "wb") as out:
                    out.write(z.read(name))
    os.remove(zip_path)

    print("Done. Files saved in", target_dir)
    return target_dir


if __name__ == "__main__":
    # optional: python download_data.py <url>   (only useful for testing)
    download_movielens(sys.argv[1] if len(sys.argv) > 1 else URL)

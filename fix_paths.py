import pathlib

replacements = [
    # where each notebook lives
    (b'ROOT, \\"experiments\\", ', b'ROOT, \\"notebooks\\", \\"experiments\\", '),
    (b'ROOT, \\"recommend_user.ipynb\\"', b'ROOT, \\"notebooks\\", \\"recommend_user.ipynb\\"'),
    (b'ROOT, \\"check_project.ipynb\\"', b'ROOT, \\"notebooks\\", \\"check_project.ipynb\\"'),
    # data lives in 05_DATASETS/data/ml-1m
    (b'\\"..\\", \\"..\\", \\"data\\", \\"ml-1m\\"', b'\\"..\\", \\"..\\", \\"..\\", \\"05_DATASETS\\", \\"data\\", \\"ml-1m\\"'),
    (b'\\"data/ml-1m/ratings.dat\\"', b'\\"../05_DATASETS/data/ml-1m/ratings.dat\\"'),
    # results live in 01_REPORT/results
    (b'os.path.dirname(__file__), \\"..\\", \\"..\\", \\"results\\"', b'os.path.dirname(__file__), \\"..\\", \\"..\\", \\"..\\", \\"01_REPORT\\", \\"results\\"'),
    (b'os.path.dirname(__file__), \\"..\\", \\"results\\"', b'os.path.dirname(__file__), \\"..\\", \\"..\\", \\"..\\", \\"01_REPORT\\", \\"results\\"'),
    (b'\\"results/comparison_raw.csv\\"', b'\\"../01_REPORT/results/comparison_raw.csv\\"'),
    (b'\\"results/itemknn_tuning.csv\\"', b'\\"../01_REPORT/results/itemknn_tuning.csv\\"'),
    # check_project itself
    (b'ROOT = os.path.dirname(os.path.abspath(__file__))', b'ROOT = os.getcwd()'),
    (b'\\"experiments.compare\\"', b'\\"notebooks.experiments.compare\\"'),
    (b'\\"experiments.ablation\\"', b'\\"notebooks.experiments.ablation\\"'),
    (b'\\"experiments.tune_itemknn\\"', b'\\"notebooks.experiments.tune_itemknn\\"'),
]

for f in sorted(pathlib.Path("03_CODE").rglob("*.ipynb")):
    data = f.read_bytes()
    new = data
    for old, repl in replacements:
        new = new.replace(old, repl)
    if new != data:
        f.write_bytes(new)
        print("fixed", f)
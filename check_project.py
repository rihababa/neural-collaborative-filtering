"""Quick self-check. Run from the project root:  python check_project.py"""
import ast, glob, importlib, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
problems = 0


def report(ok, label, detail=""):
    global problems
    if not ok:
        problems += 1
    print(f"[{'OK' if ok else 'PROBLEM'}] {label}" + (f"  -> {detail}" if detail and not ok else ""))


# 1. every .py file has valid syntax
for f in sorted(glob.glob("**/*.py", recursive=True)):
    if ".venv" in f or "__pycache__" in f:
        continue
    try:
        ast.parse(open(f, encoding="utf-8-sig").read())
    except SyntaxError as e:
        report(False, f"syntax: {f}", f"line {e.lineno}: {e.msg}")
report(problems == 0, "all .py files have valid syntax")

# 2. key modules import
for mod in ["src.data.load_data", "src.data.negative_sampling", "src.models.gmf", "src.models.mlp",
            "src.models.neumf", "src.bpr", "src.itemknn", "src.metrics", "src.evaluation",
            "src.train", "experiments.compare", "experiments.ablation", "experiments.tune_itemknn"]:
    try:
        importlib.import_module(mod)
        report(True, f"import {mod}")
    except Exception as e:
        report(False, f"import {mod}", f"{type(e).__name__}: {e}")

# 3. dataset present
report(os.path.exists("data/ml-1m/ratings.dat"), "data/ml-1m/ratings.dat exists",
       "unzip ml-1m.zip into data/")

# 4. results files
import pandas as pd
try:
    raw = pd.read_csv("results/comparison_raw.csv")
    models = set(raw["model"])
    want = {"MostPop", "ItemKNN", "GMF", "MLP", "NeuMF", "BPR-MF"}
    report(want <= models, "comparison_raw.csv has all 6 models", f"missing: {want - models}")
    counts = raw.groupby("model")["seed"].nunique()
    report(all(counts[m] == 3 for m in ["GMF", "MLP", "NeuMF", "BPR-MF"]), "neural models + BPR have 3 seeds each")
except Exception as e:
    report(False, "results/comparison_raw.csv readable", str(e))
report(os.path.exists("results/itemknn_tuning.csv"), "results/itemknn_tuning.csv exists")

# 5. requirements.txt
if os.path.exists("requirements.txt"):
    lines = [l.strip() for l in open("requirements.txt", encoding="utf-8-sig") if l.strip()]
    unpinned = [l for l in lines if "==" not in l]
    report(not unpinned, "requirements.txt: every line pinned with ==", f"not pinned: {unpinned}")
    report(not any("+" in l for l in lines), "requirements.txt: no '+cpu'/'+cu' suffix", str([l for l in lines if "+" in l]))
    unused = [l for l in lines if l.split("==")[0].lower() in ("seaborn", "scikit-learn", "tqdm")]
    report(not unused, "requirements.txt: no unused packages", f"remove: {unused}")
    report(any(l.lower().startswith("scipy") for l in lines), "requirements.txt contains scipy (Item-kNN needs it)")
else:
    report(False, "requirements.txt exists")

# 6. notebooks are valid
for nb in sorted(glob.glob("notebooks/*.ipynb")):
    try:
        json.load(open(nb, encoding="utf-8"))
        report(True, f"notebook valid: {nb}")
    except Exception:
        report(False, f"notebook valid: {nb}", "empty or corrupted file")

# 7. README
readme = open("README.md", encoding="utf-8").read() if os.path.exists("README.md") else ""
report(len(readme) > 1500, "README.md has real content", f"only {len(readme)} characters")

# 8. tests
print("\nRunning tests (about a minute)...")
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
report(r.returncode == 0, "pytest passes", "\n" + "\n".join(r.stdout.strip().splitlines()[-6:]))

print(f"\n{'ALL GOOD' if problems == 0 else str(problems) + ' problem(s) found - send me this output'}")
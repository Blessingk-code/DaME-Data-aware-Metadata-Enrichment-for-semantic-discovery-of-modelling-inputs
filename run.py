import argparse
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("analysis", choices=["1", "2"])
parser.add_argument("--full", action="store_true", help="Recompute embeddings from metadata archives")
args = parser.parse_args()
folder = root / ("analysis" + args.analysis)
os.chdir(folder)
sys.path.insert(0, str(folder))
import pandas as pd

if args.analysis == "1":
    import analysis as a
    if args.full:
        manifest, docs = a.prepare()
        frames = [a.run_model(name, manifest, docs) for name in a.MODELS]
    else:
        frames = [pd.read_csv(root / "reference/paired_scores.csv")]
    print(a.report(frames))
else:
    import retrieval as r
    import evaluate as e
    if args.full:
        manifest, needs, judgments = e.load()
        r.prepare_channels(manifest)
        scores = r.score(manifest, needs)
    else:
        needs = pd.read_csv("needs.csv")
        judgments = pd.read_csv("judgments.csv")
        scores = pd.read_csv(root / "reference/scores.csv")
    e.report(scores, needs, judgments)

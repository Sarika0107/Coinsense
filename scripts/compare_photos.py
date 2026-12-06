"""
CoinSense 2.0 - before / after comparison (Rule 2).

    python scripts/compare_photos.py before.jpg after.jpg

Prints the change for each coin type and the alert, and saves a side-by-side image to outputs/.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import _path  # noqa: F401
from backend.detector import CoinDetector
from backend.pipeline import CoinPipeline
from backend.compare import compare

parser = argparse.ArgumentParser()
parser.add_argument("before")
parser.add_argument("after")
parser.add_argument("--model", default="models/coinsense_best.pt")
args = parser.parse_args()

pipeline = CoinPipeline(CoinDetector(args.model))
images, decisions = [], []
for path in (args.before, args.after):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Could not read image: {path}")
    annotated, _, decision = pipeline.process_frame(frame, use_stabilizer=False)
    images.append(annotated)
    decisions.append(decision)

change = compare(*decisions)
print(json.dumps(change.to_dict(), indent=2))
for row in change.table():
    print(f"{row['Coin']:<8} {row['Before']:>3} -> {row['After']:>3}  {row['Change']:>3}  {row['Value']}")
print("\n" + change.message)

h = min(img.shape[0] for img in images)
side = np.hstack([cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h)) for img in images])
Path("outputs").mkdir(exist_ok=True)
out = Path("outputs") / "before_after.jpg"
cv2.imwrite(str(out), side)
print(f"Saved {out}")

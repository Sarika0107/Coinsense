"""
CoinSense 2.0 - ask a question about a photo of coins.

    python scripts/ask_photo.py path/to/coins.jpg "Do I have enough for laundry? It's $3"
    python scripts/ask_photo.py coins.jpg "I need 2 dollars" --no-llm     # template answer only

Prints the counts, the answer as JSON and saves the annotated image to outputs/.
"""
import argparse
import json
from pathlib import Path

import cv2

import _path  # noqa: F401
from backend.detector import CoinDetector
from backend.pipeline import CoinPipeline
from backend.assistant import ask, ollama_available

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("question")
parser.add_argument("--model", default="models/coinsense_best.pt")
parser.add_argument("--no-llm", action="store_true")
args = parser.parse_args()

frame = cv2.imread(args.image)
if frame is None:
    raise SystemExit(f"Could not read image: {args.image}")

use_llm = not args.no_llm
if use_llm and not ollama_available():
    print("[ask_photo] Ollama / llama3.2:1b not found - using the template answer.")
    use_llm = False

pipeline = CoinPipeline(CoinDetector(args.model))
annotated, detections, decision = pipeline.process_frame(frame, use_stabilizer=False)
answer = ask(args.question, decision, use_llm=use_llm)

print(json.dumps({"detector": decision.to_dict(), "assistant": answer.to_dict()}, indent=2))
print("\nCoinSense:", answer.answer)

Path("outputs").mkdir(exist_ok=True)
out = Path("outputs") / f"ask_{Path(args.image).stem}.jpg"
cv2.imwrite(str(out), annotated)
print(f"Saved {out}")

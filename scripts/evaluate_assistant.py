"""
CoinSense 2.0 - evaluate the "Ask CoinSense" amount finder (proposal section 6).

    python scripts/evaluate_assistant.py                 # text rules only
    python scripts/evaluate_assistant.py --llm           # text rules, then the language model if they fail

Reads data/test_questions.csv (question, expected_cents) and reports how often the
amount is found correctly (goal: at least 90%) and how long each question takes.
"""
import argparse
import csv
import time

import _path  # noqa: F401
from backend.assistant import find_amount, money

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="data/test_questions.csv")
parser.add_argument("--llm", action="store_true", help="use the language model when the rules fail")
args = parser.parse_args()

rows = list(csv.DictReader(open(args.csv)))
correct, times = 0, []
print(f"{'question':<52} {'expected':>9} {'found':>9} {'method':>6}  ok")
for row in rows:
    start = time.time()
    cents, method = find_amount(row["question"], use_llm=args.llm)
    times.append(time.time() - start)
    ok = cents == int(row["expected_cents"])
    correct += ok
    found = "-" if cents is None else money(cents)
    print(f"{row['question'][:52]:<52} {money(int(row['expected_cents'])):>9} {found:>9} {method:>6}  {'✓' if ok else '✗'}")

acc = correct / len(rows)
print(f"\nAmount found correctly: {correct}/{len(rows)} = {acc:.0%} (goal: 90%)")
print(f"Average time per question: {sum(times) / len(times) * 1000:.0f} ms")

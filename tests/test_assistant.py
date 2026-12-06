"""Tests for the CoinSense 2.0 backend (no camera, no model, no Ollama needed)."""
import csv
from pathlib import Path

import backend.assistant as assistant
from backend.assistant import (parse_amount_rules, coins_to_add, describe_coins,
                               decide_answer, write_answer, _numbers_ok)
from backend.compare import compare
from backend.decisions import Detection, make_decision


def coins(*names, conf=0.9):
    """Fake detections, spaced apart so they do not overlap."""
    return [Detection(n, conf, (i * 100, 0, i * 100 + 50, 50)) for i, n in enumerate(names)]


def test_amount_formats():
    assert parse_amount_rules("Do I have enough for laundry? It's $3") == 300
    assert parse_amount_rules("I need $2.50") == 250
    assert parse_amount_rules("I need 3 bucks") == 300
    assert parse_amount_rules("two dollars and fifty cents") == 250
    assert parse_amount_rules("seventy five cents") == 75
    assert parse_amount_rules("Do I have 4 quarters?") == 100
    assert parse_amount_rules("half a dollar") == 50
    assert parse_amount_rules("Do I have a dollar?") == 100
    assert parse_amount_rules("How much money is here?") is None


def test_test_questions_reach_goal():
    rows = list(csv.DictReader(open(Path(__file__).parent.parent / "data" / "test_questions.csv")))
    correct = sum(parse_amount_rules(r["question"]) == int(r["expected_cents"]) for r in rows)
    assert correct / len(rows) >= 0.9


def test_fewest_coins():
    assert coins_to_add(115) == {"quarter": 4, "dime": 1, "nickel": 1}
    assert coins_to_add(41) == {"quarter": 1, "dime": 1, "nickel": 1, "penny": 1}
    assert describe_coins({"quarter": 4, "dime": 2}) == "4 quarters and 2 dimes"
    assert describe_coins({"penny": 1}) == "1 penny"


def test_rule1_need_more():
    d = make_decision(coins("quarter", "quarter", "dime"))          # $0.60
    a = decide_answer("I need $1", d, 100)
    write_answer(a, use_llm=False)
    assert a.status == "NEED_MORE"
    assert a.coins_to_add == {"quarter": 1, "dime": 1, "nickel": 1}
    assert "$0.40 more" in a.answer


def test_rule1_enough():
    d = make_decision(coins("quarter", "quarter", "quarter", "quarter"))
    a = decide_answer("Do I have $1?", d, 100)
    assert a.status == "ENOUGH" and "$1.00" in a.template_answer


def test_rule3_unsure():
    d = make_decision(coins("quarter", "dime", conf=0.6))
    a = decide_answer("I need $1", d, 100)
    assert a.status == "SPREAD_OUT" and "not sure about 2 coins" in a.template_answer


def test_no_coins_and_no_amount():
    assert decide_answer("I need $1", make_decision([]), 100).status == "NO_COINS"
    assert decide_answer("how much?", make_decision(coins("dime")), None).status == "NO_AMOUNT"


def test_llm_number_check():
    facts = {"total": "$0.60", "missing": "$0.40"}
    assert _numbers_ok("You have $0.60 and need $0.40 more.", facts)
    assert not _numbers_ok("You need $0.50 more.", facts)


def test_rule2_added_and_missing():
    before = make_decision(coins("quarter", "dime"))
    after = make_decision(coins("quarter", "quarter", "quarter", "dime", "dime"))
    c = compare(before, after)
    assert c.status == "ADDED" and c.message == "You added 2 quarters and 1 dime (+$0.60)"

    c = compare(after, before)
    assert c.status == "MISSING" and c.color == "red"

    c = compare(before, before)
    assert c.status == "NO_CHANGE"


def test_llm_cannot_drop_warning_or_meaning(monkeypatch):
    # model answers that lose the important part must be replaced by the template
    monkeypatch.setattr(assistant, "_ollama_chat", lambda *a, **k: "You have $0.98.")
    unsure = make_decision(coins("quarter", "dime", conf=0.6))
    a = write_answer(decide_answer("laundry is $3", unsure, 300))
    assert a.answer_source == "template" and "spread them out" in a.answer

    d = make_decision(coins("quarter", "quarter", "dime"))
    a = write_answer(decide_answer("how much money?", d, None))
    assert a.answer_source == "template" and "how much you need" in a.answer

    good = "You have $0.60, so you need $0.40 more - try adding a quarter, a dime and a nickel!"
    monkeypatch.setattr(assistant, "_ollama_chat", lambda *a, **k: good)
    a = write_answer(decide_answer("I need $1", d, 100))
    assert a.answer_source == "llm" and a.answer == good


def test_missing_message_shows_value_of_missing_coins():
    before = make_decision(coins("quarter", "quarter", "quarter", "dime", "dime", "penny"))
    after = make_decision(coins("quarter", "quarter", "dime", "dime", "dime", "dime", "nickel",
                                *["penny"] * 11))
    c = compare(before, after)
    assert c.message.startswith("Coins missing: 1 quarter (-$0.25); added 2 dimes, 1 nickel and 10 pennies (+$0.35); net +$0.10")

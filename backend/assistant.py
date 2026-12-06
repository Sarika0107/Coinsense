"""
CoinSense 2.0 - "Ask CoinSense" backend.

Turns a question typed in plain English ("Do I have enough for laundry? It's $3")
plus the coin counts from the detector into a short answer.

Steps (proposal section 4):
  1. find the amount in the question  -> text rules first, the language model only if they fail
  2. apply the decision rules in Python -> enough / need more / coins to add / spread out
  3. send ONLY the computed numbers to the language model and ask it to write a short answer,
     so the model never does the math itself. If the model is slow or fails, a fixed sentence
     template gives the same answer.
"""

import re
import time
from dataclasses import dataclass, field

import requests

from backend import config

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_TIMEOUT = 10          # seconds; slower than this -> template answer

COIN_ORDER = ["quarter", "dime", "nickel", "penny"]   # biggest first

# ------------------------------------------------------------------ 1. amount parser

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "a": 1, "an": 1,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_DOLLAR_WORDS = r"(?:dollars?|bucks?|usd)"
_CENT_WORDS = r"(?:cents?|c\b|¢)"
_COIN_UNITS = {"quarter": 25, "quarters": 25, "dime": 10, "dimes": 10,
               "nickel": 5, "nickels": 5, "penny": 1, "pennies": 1}


def _words_to_numbers(text):
    """'two dollars and fifty cents' -> '2 dollars and 50 cents' (numbers 0-99)."""
    tokens = re.findall(r"[a-z]+|[^a-z]+", text)
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _TENS:
            value = _TENS[tok]
            # "fifty five" / "fifty-five"
            if i + 2 < len(tokens) and tokens[i + 1] in (" ", "-") and tokens[i + 2] in _UNITS \
                    and tokens[i + 2] not in ("a", "an") and _UNITS[tokens[i + 2]] < 10:
                value += _UNITS[tokens[i + 2]]
                i += 2
            out.append(str(value))
        elif tok in _UNITS and tok not in ("a", "an"):
            out.append(str(_UNITS[tok]))
        elif tok in ("a", "an") and i + 2 < len(tokens) and \
                re.fullmatch(r"(?:dollar|buck|quarter|dime|nickel|penny)", tokens[i + 2]):
            out.append("1")
        else:
            out.append(tok)
        i += 1
    return "".join(out)


def parse_amount_rules(question):
    """
    Find a money amount in a question with simple text rules.
    Returns the amount in cents, or None if no amount was found.

    Handles: "$3", "$2.50", "2.50", "3 dollars", "3 bucks", "75 cents", "75c",
             "2 dollars and 50 cents", "two dollars and fifty cents", "a dollar",
             "$1.25 for the meter", "4 quarters", "half a dollar".
    """
    text = question.lower().replace(",", "")
    if re.search(r"\bhalf (?:a |of a )?(?:dollar|buck)\b", text):
        return 50
    text = _words_to_numbers(text)

    # "$2.50" or "$3"
    m = re.search(r"\$\s*(\d+(?:\.\d{1,2})?)", text)
    if m:
        return round(float(m.group(1)) * 100)

    # "2 dollars and 50 cents" / "2 dollars 50"
    m = re.search(rf"(\d+(?:\.\d{{1,2}})?)\s*{_DOLLAR_WORDS}\s*(?:and\s*)?(\d{{1,2}})\s*(?:{_CENT_WORDS})?", text)
    if m:
        return round(float(m.group(1)) * 100) + int(m.group(2))

    # "3 dollars" / "2.5 bucks"
    m = re.search(rf"(\d+(?:\.\d{{1,2}})?)\s*{_DOLLAR_WORDS}", text)
    if m:
        return round(float(m.group(1)) * 100)

    # "75 cents" / "75c"
    m = re.search(rf"(\d+)\s*{_CENT_WORDS}", text)
    if m:
        return int(m.group(1))

    # "4 quarters" / "3 dimes"
    m = re.search(r"(\d+)\s*(quarters?|dimes?|nickels?|penny|pennies)\b", text)
    if m:
        return int(m.group(1)) * _COIN_UNITS[m.group(2)]

    # a bare decimal like "2.50"
    m = re.search(r"\b(\d+\.\d{2})\b", text)
    if m:
        return round(float(m.group(1)) * 100)

    return None


def parse_amount_llm(question, url=OLLAMA_URL, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT):
    """Fallback: ask the language model to pull the amount out. Returns cents or None."""
    prompt = (
        "Extract the money amount the user needs from the question. "
        "Reply with ONLY the number of US dollars, like 2.50. "
        "If there is no amount, reply NONE.\n\nQuestion: " + question
    )
    try:
        reply = _ollama_chat([{"role": "user", "content": prompt}], url, model, timeout)
    except Exception:
        return None
    m = re.search(r"\d+(?:\.\d{1,2})?", reply)
    return round(float(m.group(0)) * 100) if m else None


def find_amount(question, use_llm=True, **llm_kwargs):
    """Step 1: text rules first, the language model only if the rules fail.
    Returns (cents or None, method) where method is 'rules', 'llm' or 'none'."""
    cents = parse_amount_rules(question)
    if cents is not None:
        return cents, "rules"
    if use_llm:
        cents = parse_amount_llm(question, **llm_kwargs)
        if cents is not None:
            return cents, "llm"
    return None, "none"


# ------------------------------------------------------------------ 2. decision rules

def coins_to_add(missing_cents):
    """Fewest US coins that make exactly `missing_cents` (greedy works for 25/10/5/1)."""
    result = {}
    left = max(0, int(missing_cents))
    for coin in COIN_ORDER:
        n, left = divmod(left, config.COIN_VALUES[coin])
        if n:
            result[coin] = n
    return result


def describe_coins(coins):
    """{'quarter': 4, 'dime': 2} -> '4 quarters and 2 dimes'."""
    parts = []
    for coin in COIN_ORDER:
        n = coins.get(coin, 0)
        if n:
            name = coin if n == 1 else ("pennies" if coin == "penny" else coin + "s")
            parts.append(f"{n} {name}")
    if not parts:
        return "nothing"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def money(cents):
    return f"${cents / 100:.2f}"


@dataclass
class Answer:
    """Everything the frontend needs to show for one question."""
    question: str
    status: str                  # ENOUGH, NEED_MORE, SPREAD_OUT, NO_COINS, NO_AMOUNT, TOTAL_ONLY
    color: str                   # green / red / yellow / grey
    facts: dict
    template_answer: str
    answer: str = ""
    answer_source: str = "template"   # "llm" or "template"
    amount_cents: int = None
    amount_method: str = "none"
    seconds: float = 0.0
    coins_to_add: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "question": self.question,
            "status": self.status,
            "color": self.color,
            "amount": None if self.amount_cents is None else money(self.amount_cents),
            "amount_method": self.amount_method,
            "coins_to_add": self.coins_to_add,
            "answer": self.answer,
            "answer_source": self.answer_source,
            "seconds": round(self.seconds, 2),
            "facts": self.facts,
        }


def decide_answer(question, decision, amount_cents, amount_method="rules"):
    """
    Apply Rules 1 and 3 to the detector's Decision (from backend.decisions)
    and build the facts plus a fixed template answer.
    """
    total = decision.total_cents
    counts = decision.counts
    facts = {"total": money(total), "coins": describe_coins(counts)}

    # Missing detections
    if decision.status == "NO_COINS":
        return Answer(question, "NO_COINS", "grey", facts,
                      "No coins detected. Put some coins under the camera and try again.",
                      amount_cents=amount_cents, amount_method=amount_method)

    # Rule 3: check the count first
    if decision.status == "SPREAD_OUT":
        unsure = decision.unsure_count + 2 * decision.overlapping_pairs
        facts["unsure_coins"] = unsure
        n = f"{unsure} coin" if unsure == 1 else f"{unsure} coins"
        return Answer(question, "SPREAD_OUT", "yellow", facts,
                      f"I'm not sure about {n}. Please spread them out and try again.",
                      amount_cents=amount_cents, amount_method=amount_method)

    # No amount in the question
    if amount_cents is None:
        return Answer(question, "NO_AMOUNT", "grey", facts,
                      f"You have {money(total)} ({describe_coins(counts)}). "
                      "Tell me how much you need, for example \"Do I have $2.50?\"",
                      amount_cents=None, amount_method=amount_method)

    facts["needed"] = money(amount_cents)

    # Rule 1: enough / need more
    if total >= amount_cents:
        facts["extra"] = money(total - amount_cents)
        return Answer(question, "ENOUGH", "green", facts,
                      f"Yes, you have {money(total)}, that's enough for {money(amount_cents)}.",
                      amount_cents=amount_cents, amount_method=amount_method)

    missing = amount_cents - total
    add = coins_to_add(missing)
    facts["missing"] = money(missing)
    facts["suggested_coins_to_add"] = describe_coins(add)
    return Answer(question, "NEED_MORE", "red", facts,
                  f"You have {money(total)}, so you need {money(missing)} more. "
                  f"Try adding {describe_coins(add)}.",
                  amount_cents=amount_cents, amount_method=amount_method, coins_to_add=add)


# ------------------------------------------------------------------ 3. language model answer

SYSTEM_PROMPT = (
    "You are CoinSense, a friendly coin-counting assistant. "
    "Reword the CORRECT ANSWER as one or two short, friendly sentences. "
    "Keep every dollar amount and coin count from it, copied exactly, and keep its meaning "
    "(how much more is needed, or that it is enough, or the request to say an amount). "
    "Do not calculate anything and do not add any other numbers."
)


def _ollama_chat(messages, url=OLLAMA_URL, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT):
    r = requests.post(
        f"{url}/api/chat",
        json={"model": model, "messages": messages, "stream": False,
              "options": {"temperature": 0}},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def _numbers_ok(text, facts):
    """The model's answer may only use dollar amounts that appear in FACTS."""
    allowed = set(re.findall(r"\$\d+\.\d{2}", " ".join(str(v) for v in facts.values())))
    used = set(re.findall(r"\$\d+(?:\.\d{2})?", text))
    used = {u if "." in u else u + ".00" for u in used}
    return used <= allowed


# Warnings must reach the user word for word, so the model never rewrites them.
KEEP_TEMPLATE = ("SPREAD_OUT", "NO_COINS")


def _keeps_key_facts(answer, text):
    """The model's wording must still contain the facts that matter for this status."""
    t = text.lower()
    if len(t.split()) < 6:                       # too short, e.g. just "$0.98"
        return False
    if answer.status == "NEED_MORE":
        return answer.facts["missing"] in text and "more" in t
    if answer.status == "ENOUGH":
        return answer.facts["total"] in text and ("enough" in t or "yes" in t)
    if answer.status == "NO_AMOUNT":
        return answer.facts["total"] in text and "how much" in t
    return True


def write_answer(answer, use_llm=True, url=OLLAMA_URL, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT):
    """Fill answer.answer: the language model writes it from the facts, the template is the backup."""
    answer.answer, answer.answer_source = answer.template_answer, "template"
    if not use_llm or answer.status in KEEP_TEMPLATE:
        return answer
    facts_text = "\n".join(f"- {k}: {v}" for k, v in answer.facts.items())
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content":
            f"QUESTION: {answer.question}\n\nFACTS:\n{facts_text}\n\n"
            f"CORRECT ANSWER TO REWORD: {answer.template_answer}"},
    ]
    try:
        text = _ollama_chat(messages, url, model, timeout)
        # keep the model's wording only if it is short, uses the right numbers
        # and still says what matters (how much more / enough / ask for an amount)
        if text and len(text) < 400 and _numbers_ok(text, answer.facts) \
                and _keeps_key_facts(answer, text):
            answer.answer, answer.answer_source = text, "llm"
    except Exception:
        pass   # slow or failed -> keep the template answer
    return answer


def ask(question, decision, use_llm=True, **llm_kwargs):
    """Full "Ask CoinSense" step: question + detector Decision -> Answer."""
    start = time.time()
    cents, method = find_amount(question, use_llm=use_llm, **llm_kwargs)
    answer = decide_answer(question, decision, cents, method)
    write_answer(answer, use_llm=use_llm, **llm_kwargs)
    answer.seconds = time.time() - start
    return answer


def ollama_available(url=OLLAMA_URL, model=OLLAMA_MODEL):
    """True if Ollama is running and the model is downloaded."""
    try:
        tags = requests.get(f"{url}/api/tags", timeout=3).json()
        return any(m.get("name", "").startswith(model) for m in tags.get("models", []))
    except Exception:
        return False

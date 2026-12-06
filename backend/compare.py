"""
CoinSense 2.0 - Before / After comparison (Rule 2).

Compares the coin counts of two photos and reports what changed,
for example "You added 2 quarters and 1 dime (+$0.60)".
If any coin type went DOWN, it raises a red "Coins missing" alert
(useful for checking a cash till).
"""

from dataclasses import dataclass

from backend import config
from backend.assistant import COIN_ORDER, describe_coins, money


@dataclass
class Change:
    before_counts: dict
    after_counts: dict
    diff: dict               # after - before, per coin type
    before_cents: int
    after_cents: int
    status: str              # ADDED, MISSING, NO_CHANGE, CHECK_PHOTOS
    color: str               # green / red / grey / yellow
    message: str

    @property
    def change_cents(self):
        return self.after_cents - self.before_cents

    def to_dict(self):
        return {
            "before": self.before_counts,
            "after": self.after_counts,
            "change": self.diff,
            "before_total": money(self.before_cents),
            "after_total": money(self.after_cents),
            "change_total": ("+" if self.change_cents >= 0 else "-") + money(abs(self.change_cents)),
            "status": self.status,
            "color": self.color,
            "message": self.message,
        }

    def table(self):
        """Rows for the frontend table."""
        rows = []
        for coin in COIN_ORDER:
            d = self.diff[coin]
            rows.append({
                "Coin": coin.capitalize(),
                "Before": self.before_counts[coin],
                "After": self.after_counts[coin],
                "Change": f"{d:+d}",
                "Value": ("+" if d >= 0 else "-") + money(abs(d) * config.COIN_VALUES[coin]),
            })
        return rows


def compare(before_decision, after_decision):
    """Rule 2: compare two detector Decisions (from backend.decisions)."""
    b, a = before_decision.counts, after_decision.counts
    diff = {coin: a[coin] - b[coin] for coin in COIN_ORDER}
    bt, at = before_decision.total_cents, after_decision.total_cents
    change = at - bt
    sign = "+" if change >= 0 else "-"

    added = {c: d for c, d in diff.items() if d > 0}
    removed = {c: -d for c, d in diff.items() if d < 0}

    # Rule 3 still applies: if either photo is uncertain, the change is not reliable
    unsure = [name for name, d in (("before", before_decision), ("after", after_decision))
              if d.status == "SPREAD_OUT"]

    net = f"net {sign}{money(abs(change))}"
    if removed:
        removed_value = sum(n * config.COIN_VALUES[c] for c, n in removed.items())
        msg = f"Coins missing: {describe_coins(removed)} (-{money(removed_value)})"
        if added:
            added_value = sum(n * config.COIN_VALUES[c] for c, n in added.items())
            msg += f"; added {describe_coins(added)} (+{money(added_value)}); {net}"
        status, color = "MISSING", "red"
    elif added:
        msg = f"You added {describe_coins(added)} (+{money(change)})"
        status, color = "ADDED", "green"
    else:
        msg = f"No change ({money(at)})"
        status, color = "NO_CHANGE", "grey"

    if unsure:
        msg += f" - check the {' and '.join(unsure)} photo: some coins are unsure or overlapping"
        if status == "NO_CHANGE":
            status, color = "CHECK_PHOTOS", "yellow"

    return Change(dict(b), dict(a), diff, bt, at, status, color, msg)

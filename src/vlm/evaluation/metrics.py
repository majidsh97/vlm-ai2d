from __future__ import annotations

import random
from collections.abc import Iterable


def win_rate(results: Iterable[str]) -> dict[str, float | int]:
    values = [r.upper() for r in results if r.upper() in {"WIN", "LOSS", "TIE"}]
    wins, losses, ties = values.count("WIN"), values.count("LOSS"), values.count("TIE")
    total = len(values)
    return {
        "wins": wins, "losses": losses, "ties": ties, "total": total,
        "win_rate": (wins + 0.5 * ties) / total if total else 0.0,
    }


def bootstrap_interval(results: list[str], samples: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not results:
        return 0.0, 0.0
    rng = random.Random(seed)
    rates = [float(win_rate(rng.choices(results, k=len(results)))["win_rate"]) for _ in range(samples)]
    rates.sort()
    return rates[int(samples * 0.025)], rates[int(samples * 0.975)]

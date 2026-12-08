from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Route:
    name: str
    sensor: str
    cost: float
    quality: float
    fidelity: float


def choose(options, budget):
    """Enumerate the tiny graph. Unique sensor per route, hard estimated-cost cap."""
    ranked = []
    credible = {o.sensor for o in options if o.quality >= 0.4}
    for n in range(1, min(2, len(options)) + 1):
        for subset in combinations(options, n):
            sensors = {o.sensor for o in subset}
            cost = sum(o.cost for o in subset)
            if len(sensors) != n or cost > budget:
                continue
            # Require verification of credible jointly captured channels, even under load.
            if not credible.issubset(sensors):
                continue
            gain = sum(o.quality * o.fidelity for o in subset)
            utility = gain - 0.28 * cost / budget
            if utility > 0:
                ranked.append((utility, tuple(o.name for o in subset)))
    return list(max(ranked, default=(0, ()))[1])


def fuse(items):
    # Each distribution is conditional on the same explicit sender and capture burst.
    good = [(s, p, q) for s, p, q in items if q >= 0.35 and p]
    if not good:
        return {
            "state": "clarify",
            "reason": "Insufficient sensor evidence",
            "score": 0,
        }
    tops = [(max(p, key=p.get), max(p.values()), q) for _, p, q in good]
    if len({k for k, v, q in tops if v >= 0.55 and q >= 0.4}) > 1:
        return {
            "state": "clarify",
            "reason": "Channels disagree. Confirm the intended message.",
            "score": 0,
        }
    labels = set().union(*(p for _, p, _ in good))
    denom = sum(q for _, _, q in good)
    mixture = {k: sum(q * p.get(k, 0.0) for _, p, q in good) / denom for k in labels}
    ordered = sorted(mixture, key=lambda k: (mixture[k], k), reverse=True)
    best = ordered[0]
    score = mixture[best] * max(q for _, _, q in good)
    margin = mixture[best] - (mixture[ordered[1]] if len(ordered) > 1 else 0.0)
    if best == "unknown" or score < 0.55 or margin < 0.18:
        return {
            "state": "clarify",
            "reason": "Unsupported or uncertain input. Repeat or type.",
            "score": score,
        }
    return {
        "state": "suggest",
        "text": best,
        "score": score,
        "reason": "Review before sharing",
    }

"""Replay evaluation of inspection policies under a fixed budget with label blocking.

Environment rules (from the professor's comments, fixed before running):
- Cost: one product (one cavity of one shot) uses 1 unit of the budget K.
- Both cavities of a shot are decided at the same time, then the selected labels are queued.
- A label of shot s becomes visible when deciding shot s + 1 + delay. Uninspected labels are never shown
  and are not treated as good.
- Every inspection (exploration and focused) counts towards K. Policies know the segment length T
  (assumption stated in the report) so they can pace the budget.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- policies
class Policy:
    name = "base"

    def reset(self, T: int, K: int, prior: np.ndarray, rng: np.random.Generator) -> None:
        self.T, self.K, self.prior, self.rng = T, K, np.asarray(prior, float), rng

    def observe(self, shot: int, cav: int, label: int) -> None:  # cav in {0, 1}
        pass

    def decide(self, t: int, remaining: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


def _even_positions(n_slots: int, k: int) -> np.ndarray:
    if k <= 0:
        return np.array([], dtype=int)
    return np.floor((np.arange(k) + 0.5) * n_slots / k).astype(int)


class RandomPolicy(Policy):
    name = "Random"

    def reset(self, T, K, prior, rng):
        super().reset(T, K, prior, rng)
        self.chosen = np.zeros(2 * T, bool)
        self.chosen[rng.choice(2 * T, size=K, replace=False)] = True

    def decide(self, t, remaining):
        sel = self.chosen[2 * t: 2 * t + 2].copy()
        return sel, sel.astype(float)


class UniformPolicy(Policy):
    """Every n-th shot, both cavities (a natural shop-floor rule). Spacing over shots, not products,
    so that an even product period does not silently pick only one cavity."""
    name = "Uniform interval"

    def reset(self, T, K, prior, rng):
        super().reset(T, K, prior, rng)
        self.chosen = np.zeros((T, 2), bool)
        pairs = _even_positions(T, K // 2)
        self.chosen[pairs, :] = True
        if K % 2:  # one leftover unit: cavity 1 of the shot halfway between the last two picks
            free = np.flatnonzero(~self.chosen[:, 0])
            self.chosen[free[len(free) // 2], 0] = True

    def decide(self, t, remaining):
        sel = self.chosen[t].copy()
        return sel, sel.astype(float)


class FixedRatePolicy(Policy):
    """Static policy using only training defect rates of (product type, cavity):
    spend the budget on the higher-rate cavity first, evenly spaced over the segment."""
    name = "Fixed rate (Type x Cavity)"

    def reset(self, T, K, prior, rng):
        super().reset(T, K, prior, rng)
        order = np.argsort(-self.prior, kind="stable")
        self.chosen = np.zeros((T, 2), bool)
        left = K
        for cav in order:
            k = min(left, T)
            self.chosen[_even_positions(T, k), cav] = True
            left -= k

    def decide(self, t, remaining):
        return self.chosen[t].copy(), np.where(self.chosen[t], self.prior, 0.0)


class AdaptivePolicy(Policy):
    """Exploration at a paced base rate + focused inspection after an observed defect.

    Parameters (chosen on the validation split, fixed during evaluation):
      L      focus window length in shots, counted from the *production* shot of the observed defect,
             so a stale observation (sparse sampling, delayed result) gives a shorter remaining window
      m      focus frequency: inspect every m-th shot inside the window
      gamma  base allocation weights w_c = prior_c ** gamma (gamma=inf: higher-rate cavity only)
      scope  'same' (defect alerts its own cavity) or 'both' (alerts both cavities of later shots)
    Remaining-budget rule: base rate_c = R * w_c / (sum w * shots_left), capped at 1; if the products left
    are no more than R, inspect everything left. Focus has priority over base inspection.
    """

    def __init__(self, L=10, m=1, gamma=1.0, scope="same"):
        self.L, self.m, self.gamma, self.scope = L, m, gamma, scope
        self.name = "Adaptive"

    def reset(self, T, K, prior, rng):
        super().reset(T, K, prior, rng)
        if np.isinf(self.gamma):
            w = (self.prior == self.prior.max()).astype(float)
        else:
            w = np.power(np.maximum(self.prior, 1e-6), self.gamma)
        self.w = w / w.sum()
        self.acc = np.zeros(2)
        self.last_def = np.full(2, -10 ** 9)

    def observe(self, shot, cav, label):
        if label:
            targets = [0, 1] if self.scope == "both" else [cav]
            for c in targets:
                self.last_def[c] = max(self.last_def[c], shot)

    def decide(self, t, remaining):
        sel = np.zeros(2, bool)
        score = np.zeros(2)
        left_products = 2 * (self.T - t)
        if remaining <= 0:
            return sel, score
        if left_products <= remaining:
            return np.ones(2, bool), np.ones(2)
        age = t - self.last_def
        focus = (age >= 1) & (age <= self.L) & ((age - 1) % self.m == 0)
        shots_left = self.T - t
        rate = np.minimum(1.0, remaining * self.w / shots_left)
        self.acc += rate
        score = np.where(focus, 1.0, rate)
        budget = remaining
        for c in np.argsort(-self.prior, kind="stable"):
            if focus[c] and budget > 0:
                sel[c] = True
                budget -= 1
        for c in np.argsort(-self.prior, kind="stable"):
            if not sel[c] and self.acc[c] >= 1 and budget > 0:
                sel[c] = True
                self.acc[c] -= 1
                budget -= 1
        return sel, score


# ---------------------------------------------------------------- environment
@dataclass
class ReplayResult:
    found: int
    inspected: int
    defects: int
    selected: np.ndarray  # (T, 2) bool
    log: list


def replay(policy: Policy, y: np.ndarray, K: int, prior, delay: int = 0, seed: int = 0,
           keep_log: bool = False) -> ReplayResult:
    """y: (T, 2) labels in production-order proxy. Only selected labels are ever passed to the policy."""
    T = y.shape[0]
    rng = np.random.default_rng(seed)
    policy.reset(T, K, prior, rng)
    selected = np.zeros((T, 2), bool)
    pending: dict[int, list[tuple[int, int]]] = {}
    remaining = K
    log = []
    for t in range(T):
        for (s, c) in pending.pop(t, []):
            policy.observe(s, c, int(y[s, c]))
        sel, score = policy.decide(t, remaining)
        sel = np.asarray(sel, bool)
        assert sel.sum() <= remaining, f"{policy.name} exceeded budget at t={t}"
        if keep_log:
            for c in range(2):
                log.append({"t": t, "cavity": c + 1, "info_upto_shot": t - 1 - delay, "inspect": bool(sel[c]),
                            "reveal_at": t + 1 + delay if sel[c] else None, "score": round(float(score[c]), 4),
                            "budget_before": remaining})
        remaining -= int(sel.sum())
        selected[t] = sel
        for c in np.flatnonzero(sel):
            pending.setdefault(t + 1 + delay, []).append((t, int(c)))
    found = int((selected & (y == 1)).sum())
    return ReplayResult(found, int(selected.sum()), int(y.sum()), selected, log)


def oracle_found(y: np.ndarray, K: int) -> int:
    return int(min(K, y.sum()))


def label_blocking_check(policy_factory, y, K, prior, delay=0, seed=0, n_trials=20) -> bool:
    """Changing labels that are never revealed must not change the selection log."""
    base = replay(policy_factory(), y, K, prior, delay, seed)
    hidden = ~base.selected
    rng = np.random.default_rng(seed + 999)
    for _ in range(n_trials):
        y2 = y.copy()
        flip = hidden & (rng.random(y.shape) < 0.5)
        y2[flip] = 1 - y2[flip]
        r = replay(policy_factory(), y2, K, prior, delay, seed)
        if not np.array_equal(r.selected, base.selected):
            return False
    return True

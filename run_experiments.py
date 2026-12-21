"""Run the full pipeline: cleaning -> split -> tuning on validation -> evaluation -> checks.

Usage: python run_experiments.py --csv DieCasting_Quality_Raw_Data.csv --out results [--config cols.json]
All settings below are fixed before looking at evaluation results.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import clean  # noqa: E402
from replay import (AdaptivePolicy, FixedRatePolicy, RandomPolicy, UniformPolicy,  # noqa: E402
                    label_blocking_check, oracle_found, replay)

# ------------------------------------------------------------ pre-registered settings
MIN_RUN_SHOTS = 100            # run inclusion by length only (not by defect count)
TRAIN_FRAC, VAL_FRAC = 0.4, 0.2  # first 40% fit rates, next 20% tune, last 40% evaluate
MAIN_BUDGET, AUX_BUDGETS = 0.10, [0.05, 0.20]
MAIN_DELAY, AUX_DELAY = 0, 10  # in shots, not minutes
N_RANDOM = 1000
N_SHUFFLE = 200
GRID = dict(L=[2, 5, 10, 20, 50], m=[1, 2], gamma=[1.0, 3.0, np.inf], scope=["same", "both"])


def to_matrix(seg: pd.DataFrame) -> np.ndarray:
    w = seg.pivot_table(index="pos", columns="cavity", values="defect", aggfunc="first").sort_index()
    return w[[1, 2]].to_numpy().astype(int)


def split_runs(prod: pd.DataFrame):
    parts = {}
    for run, g in prod.groupby("run"):
        y = to_matrix(g)
        T = len(y)
        if T < MIN_RUN_SHOTS:
            continue
        a, b = int(T * TRAIN_FRAC), int(T * (TRAIN_FRAC + VAL_FRAC))
        parts[int(run)] = dict(ptype=g.ptype.iloc[0], train=y[:a], val=y[a:b], fit=y[:b], test=y[b:])
    return parts


def group_prior(parts, key):
    """Defect rate per (ptype, cavity) pooled over runs, from the given split only."""
    acc = {}
    for p in parts.values():
        s = acc.setdefault(p["ptype"], [np.zeros(2), 0])
        s[0] += p[key].sum(0)
        s[1] += len(p[key])
    return {pt: (v[0] + 1) / (v[1] + 2) for pt, v in acc.items()}  # Laplace smoothing


def run_policies(parts, split, prior, budget, delay, adaptive_params, seed=0, n_random=N_RANDOM):
    rows = []
    for run, p in parts.items():
        y = p[split]
        T = len(y)
        K = int(round(budget * 2 * T))
        D = int(y.sum())
        pr = prior[p["ptype"]]
        rnd = np.array([replay(RandomPolicy(), y, K, pr, delay, seed + i).found for i in range(n_random)])
        res = {
            "Random": rnd.mean(),
            "Uniform interval": replay(UniformPolicy(), y, K, pr, delay).found,
            "Fixed rate": replay(FixedRatePolicy(), y, K, pr, delay).found,
            "Adaptive": replay(AdaptivePolicy(**adaptive_params), y, K, pr, delay).found,
            "Oracle": oracle_found(y, K),
        }
        rows.append(dict(run=run, ptype=p["ptype"], shots=T, products=2 * T, K=K, defects=D,
                         expected_random=K * D / (2 * T), random_p2_5=np.percentile(rnd, 2.5),
                         random_p97_5=np.percentile(rnd, 97.5), **res))
    return pd.DataFrame(rows)


def tune(parts, prior):
    best, scores = None, []
    for L, m, g, sc in itertools.product(*GRID.values()):
        params = dict(L=L, m=m, gamma=g, scope=sc)
        tot = 0
        for run, p in parts.items():
            y = p["val"]
            K = int(round(MAIN_BUDGET * 2 * len(y)))
            tot += replay(AdaptivePolicy(**params), y, K, prior[p["ptype"]], MAIN_DELAY).found
        scores.append({**params, "val_found": tot})
        # ties: keep the earlier (simpler: shorter window, every shot) setting
        if best is None or tot > best[1]:
            best = (params, tot)
    return best[0], pd.DataFrame(scores)


def shuffle_test(parts, prior, params, budget, delay, seed=0):
    rows, pooled = [], np.zeros(N_SHUFFLE)
    for run, p in parts.items():
        y = p["test"]
        K = int(round(budget * 2 * len(y)))
        pr = prior[p["ptype"]]
        orig = replay(AdaptivePolicy(**params), y, K, pr, delay).found - replay(FixedRatePolicy(), y, K, pr, delay).found
        gains = []
        rng = np.random.default_rng(seed + run)
        for _ in range(N_SHUFFLE):
            ys = y[rng.permutation(len(y))]  # both cavities of a shot move together
            gains.append(replay(AdaptivePolicy(**params), ys, K, pr, delay).found
                         - replay(FixedRatePolicy(), ys, K, pr, delay).found)
        gains = np.array(gains)
        pooled += gains
        rows.append(dict(run=run, gain_original=orig, gain_shuffled_mean=gains.mean(),
                         gain_shuffled_p2_5=np.percentile(gains, 2.5), gain_shuffled_p97_5=np.percentile(gains, 97.5),
                         p_value_one_sided=(1 + (gains >= orig).sum()) / (N_SHUFFLE + 1)))
    df = pd.DataFrame(rows)
    tot = df.gain_original.sum()
    df.loc[len(df)] = dict(run="all", gain_original=tot, gain_shuffled_mean=pooled.mean(),
                           gain_shuffled_p2_5=np.percentile(pooled, 2.5), gain_shuffled_p97_5=np.percentile(pooled, 97.5),
                           p_value_one_sided=(1 + (pooled >= tot).sum()) / (N_SHUFFLE + 1))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", default=Path("results"), type=Path)
    ap.add_argument("--config", type=Path)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    prod, report = clean(a.csv, out, a.config)
    parts = split_runs(prod)
    summary = {"cleaning": {k: v for k, v in report.items() if k != "columns"},
               "eval_runs": list(parts), "settings": dict(MIN_RUN_SHOTS=MIN_RUN_SHOTS, TRAIN_FRAC=TRAIN_FRAC,
                                                          VAL_FRAC=VAL_FRAC, MAIN_BUDGET=MAIN_BUDGET,
                                                          AUX_BUDGETS=AUX_BUDGETS, AUX_DELAY=AUX_DELAY)}

    # tuning: rates from train split, choose adaptive params on validation split
    prior_tune = group_prior(parts, "train")
    params, grid = tune(parts, prior_tune)
    grid.to_csv(out / "tuning_grid.csv", index=False)
    summary["adaptive_params"] = {k: (str(v) if isinstance(v, float) and np.isinf(v) else v) for k, v in params.items()}

    # evaluation: rates re-estimated on train+val, params frozen
    prior = group_prior(parts, "fit")
    summary["prior_fit"] = {k: v.round(4).tolist() for k, v in prior.items()}
    tables = {}
    for b in [MAIN_BUDGET] + AUX_BUDGETS:
        for d in [MAIN_DELAY, AUX_DELAY]:
            df = run_policies(parts, "test", prior, b, d, params)
            df.to_csv(out / f"eval_budget{int(b*100)}_delay{d}.csv", index=False)
            tables[(b, d)] = df
    main_df = tables[(MAIN_BUDGET, MAIN_DELAY)]

    # code checks
    tot = main_df[["K", "defects", "expected_random", "Random"]].sum()
    summary["check_random_mean_vs_KDN"] = {"random_mean": round(float(tot.Random), 2),
                                           "K*D/N": round(float(tot.expected_random), 2)}
    checks = {}
    for run, p in parts.items():
        y = p["test"]
        K = int(round(MAIN_BUDGET * 2 * len(y)))
        pr = prior[p["ptype"]]
        for name, f in [("Random", RandomPolicy), ("Uniform", UniformPolicy), ("Fixed", FixedRatePolicy),
                        ("Adaptive", lambda: AdaptivePolicy(**params))]:
            for d in [MAIN_DELAY, AUX_DELAY]:
                checks[f"run{run}_{name}_d{d}"] = label_blocking_check(f, y, K, pr, d)
    summary["label_blocking_all_pass"] = all(checks.values())
    # budget check: every policy uses exactly K
    summary["budget_exact"] = bool(all(
        replay(f(), p["test"], int(round(MAIN_BUDGET * 2 * len(p["test"]))), prior[p["ptype"]]).inspected
        == int(round(MAIN_BUDGET * 2 * len(p["test"])))
        for p in parts.values() for f in [RandomPolicy, UniformPolicy, FixedRatePolicy, lambda: AdaptivePolicy(**params)]))

    # decision log for one run (main condition)
    r0 = list(parts)[0]
    p = parts[r0]
    K = int(round(MAIN_BUDGET * 2 * len(p["test"])))
    res = replay(AdaptivePolicy(**params), p["test"], K, prior[p["ptype"]], MAIN_DELAY, keep_log=True)
    pd.DataFrame(res.log).to_csv(out / f"decision_log_adaptive_run{r0}.csv", index=False)

    # order dependence
    sh = shuffle_test(parts, prior, params, MAIN_BUDGET, MAIN_DELAY)
    sh.to_csv(out / "shuffle_test.csv", index=False)

    # overview
    pol = ["Random", "Uniform interval", "Fixed rate", "Adaptive", "Oracle"]
    ov = []
    for (b, d), df in tables.items():
        s = df[pol + ["defects", "K"]].sum()
        ov.append({"budget": b, "delay": d, "K": int(s.K), "defects": int(s.defects),
                   **{k: round(float(s[k]), 2) for k in pol},
                   "runs_adaptive_gt_fixed": int((df.Adaptive > df["Fixed rate"]).sum()),
                   "runs_adaptive_lt_fixed": int((df.Adaptive < df["Fixed rate"]).sum()), "n_runs": len(df)})
    pd.DataFrame(ov).to_csv(out / "overview.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(pd.DataFrame(ov).to_string())
    print(main_df.to_string())
    print(sh.to_string())


if __name__ == "__main__":
    main()

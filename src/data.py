"""Data cleaning for the KAMP die-casting quality dataset.

Steps (each step's counts are written to the validation table):
1. Load the raw CSV and detect columns (shot number, product type, cavity defect items).
2. Split runs where the shot number decreases or the product type changes (file order).
3. Check duplicates inside (Run, Shot) and across runs (identical rows, repeated blocks).
4. Drop exact duplicates inside (Run, Shot) only after checking all non-id values match.
5. Build the product table: one row per (Run, Shot, Cavity) with a binary defect label.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Columns:
    id: str | None
    shot: str
    ptype: str
    defect: dict[int, list[str]] = field(default_factory=dict)  # cavity -> defect item columns


DEFECT_ITEMS = ["Short_Shot", "Bubble", "Exfoliation", "Blow_Hole", "Stain", "Dent", "Deformation",
                "Contamination", "Impurity", "Crack", "Scratch", "Buring_Mark", "Inclusions"]  # KAMP guidebook


def _read_csv(path: Path) -> pd.DataFrame:
    """The KAMP file has a two-row header (category: Process/Sensor/Defects, then variable name).
    Keep the variable name; the category row is dropped."""
    for enc in ("utf-8-sig", "cp949", "euc-kr", "latin1"):
        try:
            head = pd.read_csv(path, encoding=enc, nrows=3, header=None)
            first = [str(x).strip().lower() for x in head.iloc[0].tolist()]
            two_rows = sum(x in ("process", "sensor", "defects") for x in first) >= 3
            df = pd.read_csv(path, encoding=enc, low_memory=False, header=[0, 1] if two_rows else 0)
            if two_rows:
                names = []
                for top, sub in df.columns:
                    sub = str(sub)
                    names.append(str(top) if sub.startswith("Unnamed") else sub)
                df.columns = names
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def detect_columns(df: pd.DataFrame, config: dict | None = None) -> Columns:
    """Guess the columns. A JSON config (same keys as Columns) overrides the guess."""
    if config:
        return Columns(id=config.get("id"), shot=config["shot"], ptype=config["ptype"],
                       defect={int(k): v for k, v in config["defect"].items()})
    cols = list(df.columns)
    low = {c: c.lower().replace(" ", "_") for c in cols}
    id_col = next((c for c in cols if low[c] in ("id", "index", "no", "unnamed:_0")), None)
    shot = [c for c in cols if "shot" in low[c] and "time" not in low[c]
            and pd.api.types.is_numeric_dtype(df[c])]
    ptype = [c for c in cols if ("type" in low[c] or "product" in low[c]) and df[c].nunique() <= 10]
    defect: dict[int, list[str]] = {
        k: [c for c in cols if any(c == f"{it}_{k}" for it in DEFECT_ITEMS)] for k in (1, 2)}
    for c in ([] if defect[1] and defect[2] else cols):
        m = re.search(r"cav(?:ity)?[_\s\-]?([12])", low[c])
        if not m:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        # defect items are counts/flags: non-negative small integers, mostly zero
        if vals.notna().mean() > 0.95 and (vals.dropna() >= 0).all() and (vals.fillna(0) == 0).mean() > 0.5 \
                and np.allclose(vals.dropna() % 1, 0):
            defect[int(m.group(1))].append(c)
    if not shot or not ptype or not defect[1] or not defect[2]:
        raise SystemExit(
            "Column detection failed. Write a config JSON with keys id, shot, ptype, defect={1:[...],2:[...]}.\n"
            f"Columns: {cols}")
    return Columns(id=id_col, shot=shot[0], ptype=ptype[0], defect=defect)


def assign_runs(df: pd.DataFrame, c: Columns) -> pd.Series:
    shot = df[c.shot].to_numpy()
    pt = df[c.ptype].astype(str).to_numpy()
    new = np.zeros(len(df), dtype=bool)
    new[0] = True
    new[1:] = (shot[1:] < shot[:-1]) | (pt[1:] != pt[:-1])
    return pd.Series(np.cumsum(new), index=df.index, name="run")


def clean(path: Path, out_dir: Path, config_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = _read_csv(path)
    cfg = json.loads(config_path.read_text()) if config_path else None
    c = detect_columns(raw, cfg)
    report: dict = {"raw_rows": len(raw), "raw_cols": raw.shape[1], "columns": c.__dict__}

    df = raw.copy()
    df["file_row"] = np.arange(len(df))
    df["run"] = assign_runs(df, c)
    value_cols = [x for x in raw.columns if x != c.id]

    # duplicates inside (Run, Shot): all non-id values must be identical before dropping
    g = df.groupby(["run", c.shot])
    n_variants = g[value_cols].nunique(dropna=False).max(axis=1)
    conflict = n_variants[n_variants > 1]
    report["dup_rows_within_run_shot"] = int(df.duplicated(["run", c.shot]).sum())
    report["conflicting_run_shot_keys"] = int(len(conflict))
    if len(conflict):
        conflict.reset_index().to_csv(out_dir / "conflicting_run_shot.csv", index=False)
    uniq = df.drop_duplicates(["run", c.shot] if not len(conflict) else ["run"] + value_cols, keep="first")
    report["unique_run_shot"] = int(len(uniq))

    # cross-run duplicates: identical value rows that appear in more than one run
    key = pd.util.hash_pandas_object(uniq[value_cols], index=False)
    runs_per_key = uniq.assign(_k=key).groupby("_k")["run"].nunique()
    report["rows_repeated_across_runs"] = int(uniq.assign(_k=key)["_k"].map(runs_per_key).gt(1).sum())
    # repeated blocks: same shot range + identical sensor sequence in two runs
    block_hits = []
    sig = uniq.assign(_k=key)
    for r1 in sig.run.unique():
        a = sig[sig.run == r1]
        for r2 in sig.run.unique():
            if r2 <= r1:
                continue
            b = sig[sig.run == r2]
            shared = len(set(a._k) & set(b._k))
            if shared:
                block_hits.append({"run_a": int(r1), "run_b": int(r2), "identical_rows": shared,
                                   "share_of_a": round(shared / len(a), 4), "share_of_b": round(shared / len(b), 4)})
    report["cross_run_identical"] = block_hits

    # product table
    rows = []
    for cav, items in c.defect.items():
        d = pd.DataFrame({
            "run": uniq["run"].to_numpy(),
            "shot": uniq[c.shot].to_numpy(),
            "file_row": uniq["file_row"].to_numpy(),
            "ptype": uniq[c.ptype].astype(str).to_numpy(),
            "cavity": cav,
            "defect": (uniq[items].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) > 0).astype(int).to_numpy(),
        })
        rows.append(d)
    prod = pd.concat(rows, ignore_index=True)
    # order inside a run = file order of the unique shot (proxy for production order)
    prod["pos"] = prod.groupby("run")["file_row"].rank(method="dense").astype(int) - 1
    prod = prod.sort_values(["run", "pos", "cavity"]).reset_index(drop=True)

    tab = prod.groupby(["run", "ptype", "cavity"]).agg(products=("defect", "size"), defects=("defect", "sum"))
    tab["defect_rate"] = (tab.defects / tab.products).round(4)
    tab.to_csv(out_dir / "validation_table.csv")
    report["products"] = int(len(prod))
    report["defects"] = int(prod.defect.sum())
    report["defects_by_cavity"] = {int(k): int(v) for k, v in prod.groupby("cavity").defect.sum().items()}
    report["shots_by_run"] = {int(k): int(v) for k, v in uniq.groupby("run").size().items()}
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    prod.to_csv(out_dir / "products.csv", index=False)
    return prod, report

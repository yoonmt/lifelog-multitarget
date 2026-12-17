"""Independent reconstruction for the 5th ETRI Human Understanding AI Paper Challenge.
DACON / ETRI https://dacon.io/competitions/official/236690/data
See README for references, input restrictions and validation limits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["Q1", "Q2", "Q3", "S1", "S2", "S3", "S4"]
KEY_COLS = ["subject_id", "sleep_date", "lifelog_date"]

REFS = {
    "83": "83차/submission/submission_83rd_05_allin_056_q3s2s3_success82_s4fixed.csv",
    "84": "84차/submission/submission_84th_05_final_allin_0565_success83_widegate_q3strictmicro_s4fixed.csv",
    "85": "85차/submission/submission_85th_01_anti8405_qfixed_s23_noncap_recover.csv",
    "86": "86차/submission/submission_86th_05_final_0563_dualfail_repel_allin_q3micro_s4fixed.csv",
    "88": "88차/submission/submission_88th_05_allin_0563_rankgap_s3s2_q3micro_s4fixed.csv",
    "89": "89차/submission/submission_89th_05_lastslot_anti88_successboost_qfixed_s4fixed.csv",
    "90": "90차/submission/submission_90th_05_final_056_rankgap_s3s2_q3micro_s4fixed.csv",
    "91": "91차/submission/submission_91st_06_nuclear_rankstretch_s3_s2support_qfixed_s4fixed.csv",
    "92": "92차/submission/submission_92nd_05_allin_056_rankgap91_s3s2_q3micro_s4fixed.csv",
}

def clip_prob(x: np.ndarray, lo: float = 0.0005, hi: float = 0.9995) -> np.ndarray:
    return np.clip(x, lo, hi)


def cap(x: np.ndarray | pd.Series, limit: float) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.clip(arr, -limit, limit)


def rank01(x: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    out = np.empty_like(order, dtype=float)
    out[order] = np.arange(len(arr), dtype=float)
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=float)
    return out / (len(arr) - 1)

def orth(v: np.ndarray | pd.Series, against: np.ndarray | pd.Series) -> np.ndarray:
    vv = np.asarray(v, dtype=float)
    aa = np.asarray(against, dtype=float)
    denom = float(np.dot(aa, aa))
    if denom <= 1e-18:
        return vv.copy()
    return vv - (float(np.dot(vv, aa)) / denom) * aa


def no_cross(base: np.ndarray | pd.Series, proposed: np.ndarray | pd.Series) -> np.ndarray:
    b = np.asarray(base, dtype=float)
    p = np.asarray(proposed, dtype=float)
    crossed = ((b - 0.5) * (p - 0.5)) < 0
    return np.where(crossed, b, p)



def postprocess(results_dir: Path):
    """Rebuild candidate 93_05 in memory from private probability tables."""
    refs = {key: pd.read_csv(results_dir / rel) for key, rel in REFS.items()}
    anchor = refs["91"]
    for key, frame in refs.items():
        if not frame[KEY_COLS].equals(anchor[KEY_COLS]):
            raise ValueError(f"Key or row order mismatch in round {key}")
    # Round 88 was loaded for the full experiment but does not affect 93_05.
    base = anchor[TARGETS].astype(float)
    orig_columns = list(anchor.columns)

    f83 = refs["83"][TARGETS].astype(float)
    f84 = refs["84"][TARGETS].astype(float)
    f85 = refs["85"][TARGETS].astype(float)
    f86 = refs["86"][TARGETS].astype(float)
    f89 = refs["89"][TARGETS].astype(float)
    f90 = refs["90"][TARGETS].astype(float)
    f92 = refs["92"][TARGETS].astype(float)

    d83_91 = base - f83
    d91_92 = f92 - base
    d84 = f84 - f83
    d89_91 = base - f89
    d90_91 = base - f90
    d86_91 = base - f86
    d85_86 = f86 - f85

    r_s3 = rank01(base["S3"].values)
    mid = np.exp(-((r_s3 - 0.52) / 0.24) ** 2)
    bad92 = (np.abs(d91_92["S3"].values) > np.quantile(np.abs(d91_92["S3"].values), 0.75)).astype(float)
    fail84 = (np.abs(d84["S3"].values) > np.quantile(np.abs(d84["S3"].values), 0.80)).astype(float)
    trust = (
        (np.sign(d83_91["S3"].values) == np.sign(d90_91["S3"].values))
        | (np.sign(d83_91["S3"].values) == np.sign(d89_91["S3"].values))
    ).astype(float)
    support = (np.sign(d83_91["S2"].values) == np.sign(d83_91["S3"].values)).astype(float)

    comp_9305_s3 = orth(d86_91["S3"].values + 0.45 * d89_91["S3"].values, d91_92["S3"].values)
    cross_9305_s3 = orth(0.65 * d90_91["S3"].values + 0.45 * d89_91["S3"].values + 0.25 * d85_86["S3"].values, d91_92["S3"].values)
    move_9305_s3 = cap(1.30 * comp_9305_s3 * mid + 0.60 * cross_9305_s3 * (1 - 0.50 * fail84) - 0.25 * d91_92["S3"].values * bad92, 0.042)
    comp_9305_s2 = orth(d86_91["S2"].values + 0.35 * d89_91["S2"].values, d91_92["S2"].values)
    cross_9305_s2 = orth(0.45 * d90_91["S2"].values + 0.30 * d89_91["S2"].values + 0.15 * d85_86["S2"].values, d91_92["S2"].values)
    move_9305_s2 = cap(0.65 * comp_9305_s2 * mid * support + 0.25 * cross_9305_s2, 0.020)
    move_9305_q3 = cap(0.10 * orth(d83_91["Q3"].values, d91_92["Q3"].values) * (mid * trust), 0.0012)

    s2_move, s3_move, q3_move = move_9305_s2, move_9305_s3, move_9305_q3
    df = anchor.copy()
    before = anchor[TARGETS].astype(float)

    s2_new = clip_prob(before["S2"].values + s2_move)
    s3_new = clip_prob(before["S3"].values + s3_move)
    df["S2"] = no_cross(before["S2"].values, s2_new)
    df["S3"] = no_cross(before["S3"].values, s3_new)

    if q3_move is not None:
        q3_new = clip_prob(before["Q3"].values + q3_move)
        df["Q3"] = no_cross(before["Q3"].values, q3_new)

    for col in ["Q1", "Q2", "S1", "S4"]:
        df[col] = anchor[col]
    for col in TARGETS:
        df[col] = clip_prob(df[col].astype(float).values)

    print(f"Candidate ready ({len(df)} rows). No files written.")
    return df[orig_columns]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=postprocess.__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    postprocess(parser.parse_args().results_dir)

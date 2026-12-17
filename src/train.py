"""Independent reconstruction for the 5th ETRI Human Understanding AI Paper Challenge.
DACON / ETRI https://dacon.io/competitions/official/236690/data
See README for references, input restrictions and validation limits.
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from features import TARGETS, build, inputs

SEEDS = (42, 1234, 9999, 7, 314, 2025, 777, 555)


def cross_validate(parts, historical=False):
    """Return OOF and test probabilities in memory. Test labels are not available."""
    train, keys = parts[:2]
    n = len(train)
    combined = np.zeros((len(keys), len(TARGETS)))
    original = inputs(parts) if historical else None
    for column, name in enumerate(TARGETS):
        y = train[name].astype(int).to_numpy()
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=5, random_state=seed, shuffle=True)
            predictions = np.zeros(len(keys))
            for fit, valid in cv.split(train, y):
                X = original if historical else inputs(parts, fit)
                model = lgb.LGBMClassifier(
                    random_state=seed, n_jobs=4, objective="binary", metric="binary_logloss",
                    n_estimators=2000, learning_rate=0.02, num_leaves=31,
                    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=5,
                    min_child_samples=20, reg_alpha=0.3, reg_lambda=2.0, verbosity=-1,
                )
                model.fit(X.iloc[fit], y[fit], eval_X=X.iloc[valid], eval_y=y[valid],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
                predictions[valid] = model.predict_proba(X.iloc[valid])[:, 1]
                predictions[n:] += model.predict_proba(X.iloc[n:])[:, 1] / cv.n_splits
            combined[:,column] += predictions / len(SEEDS)
    combined = np.clip(combined, 1e-6, 1-1e-6)
    losses = {t: log_loss(train[t], combined[:n,i], labels=[0,1]) for i,t in enumerate(TARGETS)}
    return losses, combined[:n], combined[n:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["historical", "fold", "decoded"], required=True)
    args = parser.parse_args()
    if args.mode == "historical":
        print("Historical reconstruction includes validation-label leakage.")
    data = build(args.data_dir, decode=args.mode == "decoded")
    scores, _, _ = cross_validate(data, historical=args.mode == "historical")
    print(scores)
    print("Average Log-Loss", np.mean(list(scores.values())))

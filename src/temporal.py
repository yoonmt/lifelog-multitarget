"""Independent reconstruction for the 5th ETRI Human Understanding AI Paper Challenge.
DACON / ETRI https://dacon.io/competitions/official/236690/data
See README for references, input restrictions and validation limits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def review(labels, predictions):
    keys = ['subject_id', 'sleep_date', 'lifelog_date']
    frame = pd.read_csv(labels, parse_dates=['sleep_date'])
    saved = pd.read_csv(predictions, parse_dates=['sleep_date'], float_precision='round_trip')
    if not frame[keys].equals(saved[keys]) or frame.duplicated(keys).any():
        raise ValueError('Prediction keys must match the training rows in order')
    ordered = frame.sort_values(['subject_id','sleep_date'])
    people = ordered.groupby('subject_id')
    fraction = (people.cumcount() / (people.sleep_date.transform('size')-1).clip(lower=1))
    fraction = fraction.reindex(frame.index)
    count = np.zeros(len(frame), dtype=int)
    for cutoff, stop in [(0.72, 2), (0.62, 0.82), (0.52, 0.72)]:
        earlier = fraction < cutoff
        later = (~earlier) & (fraction < stop)
        last = frame[earlier].groupby('subject_id').sleep_date.max()
        first = frame[later].groupby('subject_id').sleep_date.min()
        if not (last.reindex(first.index) < first).all():
            raise ValueError('Non-chronological split')
        count += later.to_numpy()
        print(cutoff, int(earlier.sum()), int(later.sum()))
    # Saved files already average overlapping windows and fill uncovered rows.
    valid = count > 0
    print('Covered', valid.sum(), 'overlap', (count > 1).sum())
    for target in ['Q3','S2','S3','S4']:
        prob = saved.loc[valid, 'pred_57_'+target].clip(1e-6, 1-1e-6)
        print(target, log_loss(frame.loc[valid,target], prob, labels=[0,1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('predictions', type=Path)
    args = parser.parse_args()
    review(args.labels, args.predictions)

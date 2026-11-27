"""Audit pacing × receipt correction on frozen, non-shock benchmark summaries."""
import argparse
from hashlib import sha256
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

DIGEST = 'e56c0a9e3a8fa94389317d43f1187fd68fed761bb83ec02653e2bad06b60a760'
KEYS = ['dataset', 'suite', 'regime', 'ood_domain', 'split_seed', 'T']
BACKBONES = ['ridge_dense', 'hgb']
CALIBRATORS = ['PD-Base', 'EWMA-PM']
METRICS = ['ewma_fast', 'ewma_slow', 'interaction', 'pace_alone', 'combined']


def run(source, dest):
    if sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Input differs from the audited archive')
    data = pd.read_csv(source, keep_default_na=False)
    normal = data.regime.str.endswith('_ID') | (data.regime.str.contains('LODO') & ~data.regime.str.contains('5x'))
    rows = data[normal & (data.is_tight == 0) & (data.guard == 'NoGuard')]
    results = []
    for key, cell in rows.groupby(KEYS):
        record = dict(zip(KEYS, key))
        for slower in ['pd_damped', 'horizon_sqrt']:
            curves = {}
            for backbone, policy, cal in product(BACKBONES, ['pd_base', slower], CALIBRATORS):
                arm = cell[(cell.backbone == backbone) & (cell.controller == policy) & (cell.calibrator == cal)]
                if set(arm.budget_frac) != {0.05, 0.1, 0.2, 0.35, 0.5} or len(arm) != 5:
                    raise ValueError(f'Unexpected grid at {key}')
                curve = arm.groupby('mean_cost').mean_quality.max().sort_index()
                curves[backbone, policy, cal] = (curve.index.to_numpy(), 100 * curve.to_numpy())
            lo = max(x.min() for x, y in curves.values())
            hi = min(x.max() for x, y in curves.values())
            if not hi > lo + 1e-12:
                raise ValueError(f'No common support at {key}')
            overlap = (hi-lo)/(max(x.max() for x,y in curves.values())-min(x.min() for x,y in curves.values()))
            for measure, begin, end in [('full',lo,hi),('middle_half',lo+0.25*(hi-lo),hi-0.25*(hi-lo))]:
                knots = np.unique([begin,end]+[p for x,y in curves.values() for p in x if begin<p<end])
                avg = {}
                for name,(x,y) in curves.items():
                    heights = np.interp(knots,x,y)
                    avg[name] = np.sum(np.diff(knots)*(heights[:-1]+heights[1:])*0.5)/(end-begin)
                    # Each interpolant is linear between consecutive knots.
                    mids = (knots[:-1]+knots[1:])/2
                    midpoint_area = np.average(np.interp(mids, x, y), weights=np.diff(knots))
                    assert np.isclose(avg[name], midpoint_area, rtol=0, atol=1e-10)
                for bb in BACKBONES:
                    a,b,c,d = [avg[bb,policy,cal] for policy,cal in product(['pd_base',slower],CALIBRATORS)]
                    results.append(record | dict(backbone=bb, slower=slower, measure=measure,
                                   low=begin, high=end, common_fraction=overlap, ewma_fast=b-a, ewma_slow=d-c,
                                   interaction=(d-c)-(b-a), pace_alone=c-a, combined=d-a))
    frame = pd.DataFrame(results)
    dest.mkdir(exist_ok=True, parents=True)
    frame.to_csv(dest/'panel_effects.csv', index=False)
    by_predictor = frame.groupby(['slower','measure','dataset','backbone'])[METRICS].mean()
    by_predictor.to_csv(dest/'by_predictor.csv')
    by_benchmark = by_predictor.groupby(level=['slower','measure','dataset']).mean()
    by_benchmark.to_csv(dest/'by_benchmark.csv')
    assert np.allclose(frame.combined, frame.pace_alone+frame.ewma_slow)
    return frame


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive_csv',type=Path)
    cli.add_argument('output_directory',type=Path)
    args = cli.parse_args()
    run(args.archive_csv,args.output_directory)

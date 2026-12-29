"""Reproduce aggregate statistical outputs on archived flow tables."""

import argparse
import json
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from data_prep import COMMON, ID_FIELDS, RICH, SEED, make_cohorts
from evaluation import (
    SEEDS,
    TREES,
    aggregate,
    encode,
    faithfulness,
    forest,
    metrics,
    paired_blocks,
    shap_groups,
    stability,
)
from transfer_stats import paired_training


def run(private, output, pilot=False):
    meta = json.loads((private / 'cohorts.json').read_text())

    def load(name):
        return pd.read_parquet(private / f'{name}.parquet')

    train, cal = load('train'), load('calibrate')
    source = load('pilot_source' if pilot else 'source_test')
    target = load('pilot_target' if pilot else 'target_test')
    anchors = source.sample(n=min(128, len(source)), random_state=SEED + 8)
    seeds = SEEDS[:2] if pilot else SEEDS
    importances, records, correctness = [], [], []
    oov = []
    for seed in seeds:
        sample = train.sample(n=5000 if pilot else 24000, random_state=seed)
        compare = {}
        for arm, fields in [('metadata', COMMON + ID_FIELDS), ('behavior', COMMON)]:
            encode_inputs, _, categories = encode(sample, fields)
            model = forest(encode_inputs(sample), sample['label'], seed)
            scores = model.predict_proba(encode_inputs(target))[:, 1]
            source_scores = model.predict_proba(encode_inputs(source))[:, 1]
            compare[arm] = {'unsw': metrics(target['label'], scores),
                            'cic': metrics(source['label'], source_scores)}
            compare[arm]['correct'] = (scores >= .5) == target['label'].to_numpy()
            if arm == 'metadata':
                oov.append({field: float((~target[field].isin(categories[field])).mean())
                            for field in ID_FIELDS})
        xai_transform, groups, _ = encode(sample, RICH + ID_FIELDS)
        model = forest(xai_transform(sample), sample['label'], seed)
        phi, error = shap_groups(model, xai_transform(anchors), groups)
        if error > 1e-5:
            raise ValueError('TreeSHAP numerical reconstruction exceeded tolerance')
        importances.append(aggregate(phi))
        correctness.append(compare['behavior'].pop('correct').astype(float) - compare['metadata'].pop('correct'))
        records.append({'seed': seed, **compare})
        print(f'Completed training replicate {len(records)}/{len(seeds)}', flush=True)
    accuracy_delta = [entry['behavior']['unsw']['accuracy'] - entry['metadata']['unsw']['accuracy']
                      for entry in records]
    h2 = paired_training(accuracy_delta)
    h2['block'] = paired_blocks(np.mean(correctness, axis=0), target['block'].to_numpy(), SEED + 9)
    h2['oov_by_category'] = {'address': float(np.mean([rates[f] for rates in oov for f in ID_FIELDS[:2]])),
                             'port': float(np.mean([rates[f] for rates in oov for f in ID_FIELDS[2:]]))}
    h3 = faithfulness(train.sample(n=4000 if pilot else 12000, random_state=SEED + 10),
                      cal.sample(n=12 if pilot else 100, random_state=SEED + 11),
                      source if pilot else source.sample(n=min(12000, len(source)), random_state=SEED + 12),
                      small=pilot)
    h3_primary = h3['insertion_deletion']['insertion']['paired_blocks']
    ordered = sorted([('h2', h2['p']), ('h3', h3_primary['p_signflip'])], key=lambda x: x[1])
    corrected = {}
    for i, (label, p_value) in enumerate(ordered):
        corrected[label] = min(1.0, max((2 - i) * p_value, *corrected.values())) if corrected else min(1., 2*p_value)
    out = {'pilot': pilot, 'cohorts': meta, 'seeds': list(seeds), 'protocol_seed': SEED,
           'trees': TREES, 'h1_source_anchors': len(anchors), 'h1': stability(importances), 'h2': h2, 'h3': h3,
           'holm_p': corrected, 'runs': records,
           'environment': {'date_utc': datetime.now(UTC).isoformat(),
                           'machine': platform.machine(), 'os': platform.platform(), 'python': platform.python_version(),
                           'packages': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn',
                                                                'shap', 'lime', 'pyarrow', 'matplotlib')}}}
    output.mkdir(parents=True, exist_ok=True)
    destination = output / ('pilot.json' if pilot else 'results.json')
    destination.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {destination.name}: source={len(source)}; external={len(target)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--private-work', type=Path, required=True)
    parser.add_argument('--reuse-cohorts', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if not args.reuse_cohorts:
        meta = make_cohorts(args.data, args.private_work)
        (args.private_work / 'cohorts.json').write_text(json.dumps(meta, indent=2) + '\n')
    run(args.private_work, args.output, args.pilot)
    if not args.pilot:
        from ranking_audit import run as run_ranking_audit
        from visuals import write_reports

        write_reports(args.output)
        run_ranking_audit(args.private_work, args.output)

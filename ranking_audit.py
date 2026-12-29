"""Compare held-out feature ranks and write only aggregate diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from data_prep import ID_FIELDS, RICH, SEED
from evaluation import SEEDS, aggregate, encode, forest, rank, shap_groups

REPEATS = 24


def balanced_accuracy(labels, decisions):
    positive = labels == 1
    negative = ~positive
    return (decisions[..., positive].mean(axis=-1) + (~decisions[..., negative]).mean(axis=-1)) / 2


def grouped_importance(model, features, labels, mapping, seed):
    if not np.any(labels == 1) or not np.any(labels == 0):
        raise ValueError('The held-out explanation sample needs both labels.')
    original = balanced_accuracy(labels, model.predict_proba(features)[:, 1] >= .5)
    rng = np.random.default_rng(seed)
    orders = np.stack([rng.permutation(len(features)) for _ in range(REPEATS)])
    report = {}
    for group, columns in mapping.items():
        # Permute an entire encoded field together, preserving its categorical structure.
        shuffled = np.repeat(features[None, :, :], REPEATS, axis=0)
        shuffled[:, :, columns] = features[orders][:, :, columns]
        scores = model.predict_proba(shuffled.reshape(-1, features.shape[1]))[:, 1]
        observations = scores.reshape(REPEATS, len(features)) >= .5
        report[group] = float(original - balanced_accuracy(labels, observations).mean())
    return report


def compare_ranks(source, alternative):
    fields = sorted(source)
    scores = ([source[f] for f in fields], [alternative[f] for f in fields])
    rho = stats.spearmanr(*scores).statistic if all(np.ptp(values) for values in scores) else None
    top_a, top_b = set(rank(source)[:5]), set(rank(alternative)[:5])
    similarity = len(top_a & top_b) / len(top_a | top_b)
    return {'spearman': None if rho is None else float(rho), 'top5_jaccard': similarity,
            'metadata_in_shap_top5': len(top_a & set(ID_FIELDS)),
            'metadata_in_permutation_top5': len(top_b & set(ID_FIELDS))}


def run(private_work, output):
    inputs = pd.read_parquet(private_work / 'train.parquet')
    holdout = pd.read_parquet(private_work / 'source_test.parquet')
    examples = holdout.sample(n=min(128, len(holdout)), random_state=SEED + 8)
    results = []
    for seed in SEEDS:
        train = inputs.sample(n=24000, random_state=seed)
        transform, mapping, _ = encode(train, RICH + ID_FIELDS)
        model = forest(transform(train), train['label'], seed)
        features, labels = transform(examples), examples['label'].to_numpy()
        values, _ = shap_groups(model, features, mapping)
        alternative = grouped_importance(model, features, labels, mapping, SEED + seed)
        results.append(dict(seed=seed, **compare_ranks(aggregate(values), alternative)))
        print(f'Finished rank comparison {len(results)}/{len(SEEDS)}.', flush=True)
    rhos = [row['spearman'] for row in results if row['spearman'] is not None]
    similarity = [row['top5_jaccard'] for row in results]
    report = {
        'anchors': len(examples),
        'positive': int(examples['label'].sum()),
        'runs': len(results),
        'repetitions': REPEATS,
        'metric': 'balanced_accuracy',
        'spearman_median': float(np.median(rhos)) if rhos else None,
        'spearman_range': [min(rhos), max(rhos)] if rhos else None,
        'undefined_correlations': len(SEEDS) - len(rhos),
        'jaccard_median': float(np.median(similarity)),
        'metadata_shap_at_least_two': sum(row['metadata_in_shap_top5'] >= 2 for row in results),
        'metadata_permutation_at_least_two': sum(row['metadata_in_permutation_top5'] >= 2 for row in results),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'ranking_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (output / 'ranking_audit_by_seed.csv').open('w', encoding='utf-8', newline='') as table:
        writer = csv.DictWriter(table, fieldnames=tuple(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-work', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    run(args.private_work, args.output)

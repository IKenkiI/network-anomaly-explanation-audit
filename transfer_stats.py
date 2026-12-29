"""Paired statistics for the external endpoint ablation."""

import numpy as np
from scipy import stats

TRANSFER_METRICS = {
    'accuracy': 'Accuracy (primary)',
    'balanced_accuracy': 'Balanced accuracy',
    'average_precision': 'Average precision',
    'roc_auc': 'ROC AUC',
}


def paired_training(deltas):
    values = np.asarray(deltas, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    margin = float(stats.t.ppf(.975, len(values) - 1) * stats.sem(values))
    gains, losses = int((values > 0).sum()), int((values < 0).sum())
    sign_p = stats.binomtest(gains, gains + losses).pvalue if gains + losses else 1.0
    significance = stats.ttest_1samp(values, 0.0) if sd else None
    shapiro_p = float(stats.shapiro(values).pvalue) if sd and len(values) >= 3 else None
    return {
        'mean': mean,
        'ci95': [mean - margin, mean + margin],
        't': float(significance.statistic) if significance is not None else None,
        'p': float(significance.pvalue) if significance is not None else float(mean == 0),
        'dz': mean / sd if sd else None,
        'shapiro_p': shapiro_p,
        'sign_test_sensitivity': {'gains': gains, 'losses': losses, 'p': float(sign_p)},
    }


def external_scores(runs, metric):
    """Return scores for the two arms in the same seed order."""
    return tuple(
        np.array([run[arm]['unsw'][metric] for run in runs])
        for arm in ('metadata', 'behavior')
    )


def transfer_summary(runs):
    for metric, label in TRANSFER_METRICS.items():
        metadata, behavior = external_scores(runs, metric)
        differences = behavior - metadata
        paired = paired_training(differences)
        lower, median, upper = np.quantile(differences, [.25, .5, .75])

        # Round before ranking so equal score differences share a rank.
        ranked_differences = np.round(differences, 12)
        signed_rank_p = (
            stats.wilcoxon(ranked_differences, method='auto').pvalue
            if np.any(ranked_differences) else 1.0
        )
        cliff_delta = np.sign(behavior[:, None] - metadata[None, :]).mean()
        yield {
            'metric': label,
            'pairs': len(runs),
            'mean_delta_pp': 100 * paired['mean'],
            'ci95_lower_pp': 100 * paired['ci95'][0],
            'ci95_upper_pp': 100 * paired['ci95'][1],
            'paired_t': paired['t'],
            'paired_t_p': paired['p'],
            'shapiro_p': paired['shapiro_p'],
            'median_delta_pp': 100 * median,
            'iqr_lower_pp': 100 * lower,
            'iqr_upper_pp': 100 * upper,
            'wilcoxon_p': signed_rank_p,
            'gains': paired['sign_test_sensitivity']['gains'],
            'cohen_dz': paired['dz'],
            'cliff_delta': cliff_delta,
        }

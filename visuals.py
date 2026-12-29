"""Generate the manuscript plots and tables from aggregate results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from transfer_stats import TRANSFER_METRICS, external_scores, transfer_summary

BLUE = '#31567f'
OCHRE = '#96734b'
GRID = '#dce3ee'


def plot_panels():
    figure = Figure(figsize=(7.6, 3.25), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', color=GRID)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8)
    return figure, axes


def plot_transfer(result, destination):
    """Figure 1. Paired external scores for the three metrics shown in the paper."""
    figure, axes = plot_panels()
    target = result['cohorts']['cohorts']['target_test']
    always_benign = (target['n'] - target['positive']) / target['n']
    runs = result['runs']
    metrics = (
        ('accuracy', 'External accuracy', always_benign),
        ('balanced_accuracy', 'Balanced accuracy', .5),
        ('roc_auc', 'ROC AUC', None),
    )
    for axis, (metric, title, baseline) in zip(axes, metrics, strict=True):
        metadata, behavior = external_scores(runs, metric)
        for left, right in zip(metadata, behavior, strict=True):
            axis.plot([0, 1], [100 * left, 100 * right], color='#a3b3c3', linewidth=.7, alpha=.7)
        for arm, values, color in ((0, metadata, OCHRE), (1, behavior, BLUE)):
            axis.scatter([arm] * len(values), 100 * values, color=color, s=17, zorder=3)
            axis.hlines(100 * values.mean(), arm - .17, arm + .17, color=color, linewidth=2, zorder=4)
        if baseline is not None:
            baseline_label = f'Always benign ({100 * baseline:.2f}%)' if metric == 'accuracy' else 'Always benign (50%)'
            axis.axhline(100 * baseline, color='#8292a1', linewidth=.9, linestyle=':')
            axis.text(.08, 100 * baseline, baseline_label, fontsize=7, color='#526779', va='bottom')
        axis.set(title=f'{title} (%)', xlim=(-.26, 1.26), xticks=[0, 1],
                 xticklabels=['With\nmetadata', 'Behavior\nonly'])

    accuracy, _ = external_scores(runs, 'accuracy')
    lowest = int(np.argmin(accuracy))
    value = 100 * accuracy[lowest]
    axes[0].annotate(
        f"Seed {runs[lowest]['seed']} ({value:.1f}%)", xy=(0, value), xytext=(.15, value),
        fontsize=7, va='center', arrowprops={'arrowstyle': '-', 'linewidth': .6},
    )
    figure.savefig(destination, dpi=220)


def plot_comparison(result, destination):
    """Figure 2. H2 accuracy intervals and the H3 insertion and deletion curves."""
    figure, (accuracy, insertion, deletion) = plot_panels()
    h2 = result['h2']
    h3 = result['h3']['insertion_deletion']
    mean_delta = 100 * h2['mean']
    accuracy.axvline(0, color='#8593a2', linewidth=.9)
    accuracy.axvline(5, color='#8593a2', linewidth=.9, linestyle=':')
    accuracy.text(4.8, 1.35, '+5 pp target', fontsize=7, ha='right', color='#526779')
    for row, interval, color in ((1, h2['ci95'], BLUE), (0, h2['block']['ci95'], OCHRE)):
        lower, upper = (100 * value for value in interval)
        accuracy.hlines(row, lower, upper, color=color, linewidth=2)
        accuracy.plot(mean_delta, row, 'o', color=color, markersize=4)
    accuracy.set(title='External accuracy', xlabel='Change (percentage points)',
                 yticks=[0, 1], yticklabels=['Time blocks', 'Training runs'], ylim=(-.5, 1.5))

    for axis, direction, action in ((insertion, 'insertion', 'added'), (deletion, 'deletion', 'removed')):
        for method, label, color, linestyle in (
            ('shap', 'TreeSHAP', BLUE, '-'),
            ('lime', 'LIME', OCHRE, '--'),
        ):
            curve = h3[direction]['mean_curves'][method]
            axis.plot(np.linspace(0, 1, len(curve)), curve, label=label, color=color, linestyle=linestyle)
        axis.set(title=direction.capitalize(), xlabel=f'Fraction {action}',
                 xticks=[0, .5, 1], ylim=(.4, 1.01))
    insertion.set(ylabel='Mean predicted-class probability')
    deletion.legend(frameon=False, fontsize=8)
    figure.savefig(destination, dpi=220)


def write_score_table(result, destination):
    with destination.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['corpus', 'arm', *TRANSFER_METRICS])
        writer.writeheader()
        for corpus in ('cic', 'unsw'):
            for arm in ('metadata', 'behavior'):
                averages = {metric: mean(run[arm][corpus][metric] for run in result['runs'])
                            for metric in TRANSFER_METRICS}
                writer.writerow(dict(corpus=corpus, arm=arm, **averages))


def write_reports(results_dir, output_dir=None):
    """Write manuscript artifacts using a completed main-run results.json."""
    result = json.loads((results_dir / 'results.json').read_text(encoding='utf-8'))
    if result['pilot'] or len(result['runs']) < 3:
        raise ValueError('The manuscript reports require completed main-run results.')
    destination = output_dir if output_dir is not None else results_dir
    destination.mkdir(parents=True, exist_ok=True)
    plot_transfer(result, destination / 'transfer_scores.png')
    plot_comparison(result, destination / 'comparison.png')
    write_score_table(result, destination / 'scores.csv')
    rows = list(transfer_summary(result['runs']))
    with (destination / 'table7.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--output-dir', type=Path, help='Defaults to the input results directory.')
    args = parser.parse_args()
    write_reports(args.results_dir, args.output_dir)

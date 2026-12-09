"""Draw aggregate validation figures from a completed analysis."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from statistics import mean


def create_figure(folder):
    result = json.loads((folder / 'results.json').read_text())
    h2 = result['h2']
    h3 = result['h3']['insertion_deletion']
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.25), layout='constrained')
    first, insertion, deletion = axes
    mean = 100 * h2['mean']
    first.axvline(0, color='#8593a2', linewidth=1)
    for y, key, interval, color in (
        (1, 'Training runs', h2['ci95'], '#31567f'),
        (0, 'Time blocks', h2['block']['ci95'], '#96734b'),
    ):
        lo, hi = (100 * bound for bound in interval)
        first.hlines(y, lo, hi, color=color, linewidth=2)
        first.plot(mean, y, 'o', color=color, label=key, markersize=4)
    first.set(title='External accuracy', xlabel='Change (percentage points)',
              yticks=[0, 1], yticklabels=['Time blocks', 'Training runs'], ylim=(-.5, 1.5))

    for ax, direction in ((insertion, 'insertion'), (deletion, 'deletion')):
        for method, curve in h3[direction]['mean_curves'].items():
            ax.plot(np.linspace(0, 1, len(curve)), curve,
                    label={'shap': 'TreeSHAP', 'lime': 'LIME'}[method],
                    color={'shap': '#31567f', 'lime': '#96734b'}[method],
                    linestyle={'shap': '-', 'lime': '--'}[method])
        ax.set(title=direction.capitalize(), xlabel='Fraction added' if direction == 'insertion' else 'Fraction removed',
               xticks=[0, .5, 1], ylim=(.4, 1.01))
    insertion.set(ylabel='Mean class probability')
    deletion.legend(frameon=False, fontsize=8, loc='best')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#dce3ee')
        ax.set_axisbelow(True)
    fig.savefig(folder / 'comparison.png', dpi=220)
    plt.close(fig)


def write_table(folder):
    result = json.loads((folder / 'results.json').read_text())
    metrics = ['accuracy', 'balanced_accuracy', 'average_precision', 'roc_auc']
    with (folder / 'scores.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['corpus', 'arm', *metrics])
        writer.writeheader()
        for corpus in ('cic', 'unsw'):
            for arm in ('metadata', 'behavior'):
                averages = {key: mean(run[arm][corpus][key] for run in result['runs']) for key in metrics}
                writer.writerow(dict(corpus=corpus, arm=arm, **averages))


if __name__ == '__main__':
    create_figure(Path('results'))
    write_table(Path('results'))

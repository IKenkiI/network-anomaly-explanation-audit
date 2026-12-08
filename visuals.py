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
    measures = ['accuracy', 'balanced_accuracy', 'average_precision']
    labels = ['Accuracy', 'Balanced\naccuracy', 'Average\nprecision']
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.25), layout='constrained')
    first, second = axes
    x = np.arange(len(measures))
    for index, (arm, label, color) in enumerate([
        ('metadata', 'With metadata', '#31567f'), ('behavior', 'Behavior only', '#96734b')
    ]):
        scores = [100 * np.mean([run[arm]['unsw'][metric] for run in result['runs']])
                  for metric in measures]
        first.bar(x + (index - .5) * .33, scores, width=.31, label=label, color=color)
    first.set(title='External benchmark', ylabel='Score (%)', xticks=x, xticklabels=labels, ylim=(0, 105))
    first.legend(frameon=False, loc='upper right', fontsize=8)

    for method, curve in result['h3']['curves'].items():
        second.plot(np.arange(len(curve)), curve, label={'shap': 'TreeSHAP', 'lime': 'LIME (observed)'}[method],
                    color={'shap': '#31567f', 'lime': '#96734b'}[method],
                    linestyle={'shap': '-', 'lime': '--'}[method], marker='o', markersize=3)
    second.set(title='Predictive utility of ranked groups', xlabel='Number of feature groups',
               ylabel='Agreement with frozen model')
    second.legend(frameon=False, fontsize=8, loc='lower right')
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

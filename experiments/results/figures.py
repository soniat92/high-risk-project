"""Draw the report charts from the saved results. No models or API calls."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FIGURES = OUT.parents[1] / 'paper' / 'figures'
SLIDES = OUT.parents[1] / 'presentation' / 'figures'
# The direct GPT prompt reported in the tables; '' selects the first prompt.
VARIANT = '_unrelated_aside'
BLUE, ORANGE = '#2a6fbb', '#d9822b'
METHODS = {
    'unfiltered': 'Unfiltered', 'ignore_prompt': 'Ignore instruction',
    'logistic': 'Logistic regression', 'neural': 'Neural',
    'xgb_meddistract': 'XGBoost (MDQA)', 'xgb_medpair': 'XGBoost (MedPAIR)',
    'direct_gpt': 'Direct GPT', 'medgemma': 'MedGemma',
}
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 300})


def save(figure, name, folder=FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(folder / name)
    plt.close(figure)


def paired_bars(axis, methods, first, second, labels, inside=False):
    y = np.arange(len(methods))
    for offset, values, color, label in [(-.19, first, BLUE, labels[0]),
                                         (.19, second, ORANGE, labels[1])]:
        bars = axis.barh(y + offset, values, .36, color=color, label=label)
        axis.bar_label(bars, padding=-16 if inside else 2, fontsize=6,
                       color='white' if inside else 'black')
    axis.set_yticks(y, [METHODS[m] for m in methods])
    axis.invert_yaxis()


def qa_accuracy(answers, medgemma):
    counts = answers[answers.kind.ne('clean')].groupby(['method', 'dataset']).correct.sum()
    methods = list(METHODS)
    first = [counts.get((m, 'MedDistractQA'), 0) for m in methods]
    first[-1] = medgemma[medgemma.kind.ne('clean')].correct.sum()
    second = [counts.get((m, 'MedQA-TD'), 0) for m in methods]
    figure, axis = plt.subplots(figsize=(3.33, 3.4))
    paired_bars(axis, methods, first, second, ['MedDistractQA', 'MedQA-TD'], inside=True)
    for text in axis.texts:
        if text.get_text() == '0':
            text.set_visible(False)
    axis.text(4, len(methods) - 1 + .19, 'MedQA-TD not run', va='center', fontsize=5.5)
    clean = answers[answers.kind.eq('clean') & answers.method.eq('unfiltered')].correct.sum()
    axis.axvline(2 * clean, color='#555555', linestyle='--', linewidth=.8,
                 label='Clean accuracy, same scale')
    axis.set_xlim(0, 300)
    axis.set_xlabel('Correct answers of 300 distracted inputs')
    axis.legend(loc='upper center', bbox_to_anchor=(.35, -.14), ncol=2, fontsize=6)
    save(figure, 'qa_accuracy.png')


def filter_tradeoff(local, direct, medgemma, size=(3.33, 2.4), scale=1, folder=FIGURES):
    methods = [m for m in METHODS if m not in ('unfiltered', 'ignore_prompt')]
    local = local[local.dataset.eq('MedDistractQA')]
    direct = direct[direct.dataset.eq('MedDistractQA')]
    removed = local.groupby('method').exact_removed.sum().to_dict()
    edited = local[local.kind.eq('clean')].groupby('method').edited.sum().to_dict()
    removed['direct_gpt'] = direct.exact_removed.sum()
    edited['direct_gpt'] = direct[direct.kind.eq('clean')].edited.sum()
    removed['medgemma'] = medgemma.exact_removal.sum()
    edited['medgemma'] = medgemma[medgemma.kind.eq('clean')].edited.sum()
    with plt.rc_context({'font.size': 7 * scale}):
        figure, axes = plt.subplots(1, 2, figsize=size, sharey=True)
        panels = [(removed, 300, BLUE, 'Insertions removed\n(of 300)'),
                  (edited, 150, ORANGE, 'Originals edited\n(of 150)')]
        for axis, (values, total, color, title) in zip(axes, panels):
            bars = axis.barh(range(len(methods)), [int(values[m]) for m in methods], .6,
                             color=color)
            axis.bar_label(bars, padding=2, fontsize=6 * scale)
            axis.set_xlim(0, total * 1.18)
            axis.set_xticks([0, total])
            axis.set_title(title, fontsize=6.5 * scale)
        axes[0].set_yticks(range(len(methods)), [METHODS[m] for m in methods])
        axes[0].invert_yaxis()
        save(figure, 'filter_tradeoff.png', folder)


def transfer(frame, size=(3.33, 2.2), scale=1, folder=FIGURES):
    rows = [('bystander', 'bystander'), ('bystander', 'nonliteral'),
            ('nonliteral', 'nonliteral'), ('nonliteral', 'bystander')]
    data = frame.set_index(['trained_on', 'tested_on']).loc[rows]
    names = {'bystander': 'Bystander', 'nonliteral': 'Nonliteral'}
    with plt.rc_context({'font.size': 7 * scale}):
        figure, axis = plt.subplots(figsize=size)
        y = np.arange(len(rows))
        for offset, column, color, label in [(-.19, 'ranked_first', BLUE, 'Ranked first'),
                                             (.19, 'exact_removed', ORANGE, 'Removed')]:
            bars = axis.barh(y + offset, data[column], .36, color=color, label=label)
            axis.bar_label(bars, padding=2, fontsize=6 * scale)
        axis.set_yticks(y, [f'{names[a]} \u2192 {names[b]}' for a, b in rows])
        axis.invert_yaxis()
        axis.set_xlim(0, 170)
        axis.set_xlabel('Insertions of 150 (trained on \u2192 tested on)')
        axis.legend(loc='lower center', bbox_to_anchor=(.4, 1), ncol=2, fontsize=6 * scale)
        save(figure, 'transfer.png', folder)


def cutoff_sweep(calibration):
    cutoffs = pd.read_json(OUT / 'cutoffs.json', typ='series')
    figure, axes = plt.subplots(2, 1, figsize=(3.33, 3.2), sharex=True)
    for axis, method in zip(axes, ['logistic', 'neural']):
        rows = calibration[calibration.method.eq(method) & calibration['index'].notna()]
        grid = np.linspace(0, 1, 501)
        removed = rows.score.to_numpy()[None, :] >= grid[:, None]
        exact = removed @ rows.exact.to_numpy().astype(int)
        clean = removed @ rows.kind.eq('clean').to_numpy().astype(int)
        distracted = rows.kind.ne('clean').sum()
        axis.plot(grid, 100 * exact / distracted, color=BLUE,
                  label='Exact removals (% of distracted)')
        axis.plot(grid, 100 * clean / rows.kind.eq('clean').sum(), color=ORANGE,
                  label='Originals edited (%)')
        axis.axvline(cutoffs[method], color='#555555', linestyle='--', linewidth=.8,
                     label='Chosen cutoff')
        axis.set_title(METHODS[method], fontsize=7)
        axis.set_ylabel('Percent')
    axes[1].set_xlabel('Score cutoff')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', fontsize=6)
    figure.tight_layout(rect=(0, .12, 1, 1))
    figure.savefig(FIGURES / 'cutoff_sweep.png')
    plt.close(figure)


if __name__ == '__main__':
    answers = pd.read_csv(OUT / f'answer_predictions{VARIANT}.csv')
    direct = pd.read_csv(OUT / f'direct_predictions{VARIANT}.csv')
    local = pd.read_csv(OUT / 'filter_predictions.csv')
    medgemma = pd.read_csv(OUT / 'medgemma_results/answer_predictions.csv')
    one_type = pd.read_csv(OUT / 'transfer.csv')
    qa_accuracy(answers, medgemma)
    filter_tradeoff(local, direct, medgemma)
    filter_tradeoff(local, direct, medgemma, size=(10, 5), scale=2, folder=SLIDES)
    transfer(one_type)
    transfer(one_type, size=(10, 5), scale=2, folder=SLIDES)
    cutoff_sweep(pd.read_csv(OUT / 'calibration.csv'))

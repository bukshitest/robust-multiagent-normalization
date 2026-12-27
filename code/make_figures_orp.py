"""Figures 1 and 2 of the revised manuscript (PDF with embedded fonts). MAGNITUDE_SUMMARY points to magnitude_summary.csv."""
import csv
import itertools
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from television_decision import CRITERIA, K, NAMES, X, minimum_width

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c'})
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'


def figure_1():
    x = X[:, :, [NAMES.index(c) for c in CRITERIA]]
    low, high = x.min(1), x.max(1)
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.9), sharey=True)
    y = np.arange(1, K + 1)
    for j, ax in enumerate(axes):
        L, H = np.median(low[:, j]), np.median(high[:, j])
        ax.axvspan(L, H, color='#cce3fd', lw=0, zorder=0, label='Common scale (median endpoints)')
        ax.hlines(y, low[:, j], high[:, j], color='#777', lw=1.6, zorder=2)
        ax.plot(low[:, j], y, 'o', color=BLUE, ms=5, mec='w', mew=.6, zorder=3, label='Lowest rating')
        ax.plot(high[:, j], y, 's', color=ORANGE, ms=5, mec='w', mew=.6, zorder=3, label='Highest rating')
        d = min(minimum_width(low[list(s), j], high[list(s), j], 3)[0] for s in itertools.combinations(range(K), K - 3))
        mid = (L + H) / 2
        ax.plot([L, H], [9.05] * 2, color=BLUE, lw=3, solid_capstyle='butt')
        ax.plot([mid - d / 2, mid + d / 2], [9.75] * 2, color='#222', lw=3, solid_capstyle='butt')
        ax.text(mid, 8.95, f'{H - L:.2f}', ha='center', va='bottom', fontsize=7)
        ax.text(mid, 9.9, f'{d:.2f}', ha='center', va='top', fontsize=7)
        ax.set_title(CRITERIA[j], fontsize=9, pad=6)
        ax.set(xlim=(0, 14.5), xlabel='Raw rating', xticks=[0, 5, 10])
    axes[0].set_yticks(list(y) + [9.05, 9.75], [f'Assessor {i}' for i in y] + ['Observed width', 'Min. width, b = 3'])
    axes[0].set_ylim(10.4, .4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig('Figure_1.pdf', metadata={'CreationDate': None})


def figure_2():
    with open(os.environ['MAGNITUDE_SUMMARY'], encoding='utf-8') as f:
        value = {(r['pattern'], r['method'], int(r['M'])): 100 * float(r['retained']) for r in csv.DictReader(f)}
    M = sorted({k[2] for k in value})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.7), sharey=True)
    for ax, pattern, title in zip(axes, ('one criterion', 'all criteria'),
                                  ('(a) Errors in one criterion', '(b) Errors in all criteria')):
        for method, color, marker in (('Regularized median', BLUE, 'o'), ('Trimmed min-max', ORANGE, 's'),
                                      ('Global min-max', GREEN, '^')):
            ax.plot(range(len(M)), [value[pattern, method, m] for m in M], color=color, marker=marker, ms=6, lw=2,
                    mec='w', mew=.6, label=method.replace('-', '–'))
        ax.set_title(title, fontsize=9, loc='left')
        ax.set_xticks(range(len(M)), M)
        ax.set_xlabel('Shift size (multiples of the criterion span)')
        ax.grid(axis='y', color='#e6e6e6', lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Reference choice retained (%)')
    axes[0].set_ylim(0, 100)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig('Figure_2.pdf', metadata={'CreationDate': None})


figure_1()
figure_2()

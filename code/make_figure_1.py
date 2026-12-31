"""Fig. 1: rating intervals of the 43 raters in one writing task, common scale and exact minimum width for b = 3.
Usage: PANEL_DATA=... python make_figure_1.py"""
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from exact_choice import scan_width
from writing_case import CRITERIA, texts

TASK, B = 'l2', 3
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
Y = texts(TASK)[0]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.5), sharey=True)
for j, ax in enumerate(axes):
    l, u = Y[:, :, j].min(1), Y[:, :, j].max(1)
    L, H = np.median(l), np.median(u)
    width = min(scan_width(np.delete(l, s), np.delete(u, s), B) for s in combinations(range(len(Y)), B))
    order = np.lexsort((u, l))
    ax.axvspan(L, H, color='#cde2fb', lw=0)
    ax.hlines(np.arange(1, len(Y) + 1), l[order], u[order], color='#1c5cab', lw=1.1)
    ax.plot(l[order], np.arange(1, len(Y) + 1), 'o', color='#1c5cab', ms=2.2)
    ax.plot(u[order], np.arange(1, len(Y) + 1), 'o', color='#1c5cab', ms=2.2)
    ax.barh(-2.5, width, left=L, height=1.6, color='black')
    ax.set(title=CRITERIA[j], xlim=(-.4, 7.4), ylim=(-4.5, 44.5), xticks=range(8), xlabel='Rating (0–7)')
    ax.title.set_fontsize(9)
    ax.spines[['top', 'right']].set_visible(False)
    print(CRITERIA[j], L, H, width)
axes[0].set_yticks([-2.5, 1, 10, 20, 30, 43], ['min. width', '1', '10', '20', '30', '43'])
axes[0].set_ylabel('Raters, sorted by lowest rating')
fig.tight_layout()
fig.savefig('Figure_1.pdf')
fig.savefig('Figure_1.png', dpi=300)

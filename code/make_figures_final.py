"""Figures 4 and 5 of the final manuscript, computed from the archived outputs."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P = Path(__file__).parent
C = '#2a6fb0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#555', 'axes.linewidth': 0.6})
# Figure 4: paired contrasts (regularized median minus comparator), reliable-majority profiles
a = pd.read_csv(P / 'synthetic_bootstrap.csv'); a = a[a.subset == 'Reliable majority'].drop(columns='subset')
b = pd.read_csv(P / 'v16_bootstrap.csv')
bt = pd.concat([a, b])
order = ['Global min–max', 'Median extrema', 'Median local quantiles', 'Pooled quantiles',
         'Regularized pooled quantiles', 'Median–IQR', 'Median–MAD', 'Trimmed min–max']
metrics = [('mae', '(a) MAE difference', 1), ('regret', '(b) Regret difference', 1), ('retained', '(c) Retention difference (pp)', 100)]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
y = list(range(len(order)))[::-1]
for k, (m, title, sc) in enumerate(metrics):
    for yi, meth in zip(y, order):
        r = bt[(bt.method == meth) & (bt.metric == m)].iloc[0]
        ax[k].plot([r.lo * sc, r.hi * sc], [yi, yi], color=C, lw=1.6, solid_capstyle='round')
        ax[k].plot(r['mean'] * sc, yi, 'o', ms=4.5, color=C, mec='white', mew=0.8)
    ax[k].axvline(0, color='#888', lw=0.8, ls='--'); ax[k].set_title(title, fontsize=8, loc='left')
    ax[k].grid(axis='x', color='#e5e5e5', lw=0.5); ax[k].set_axisbelow(True); ax[k].tick_params(axis='y', length=0)
ax[0].set_yticks(y); ax[0].set_yticklabels(order); ax[0].set_ylim(-0.6, len(order) - 0.4)
fig.tight_layout(); fig.savefig(P / 'figure_4.png', dpi=600); plt.close(fig)
# Figure 5: post hoc floor sensitivity, minority-replacement regime, direct mean aggregation
s = pd.read_csv(P / 'v16_sensitivity.csv'); g = s[s.regime == 1].groupby('floor').mean(numeric_only=True)
fl = g.index.values
panels = [(g.mae, '(a) MAE'), (g.retained * 100, '(b) Retention (%)'), (g.regret, '(c) Regret'), (g.activation * 100, '(d) Floor activation (%)')]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3))
for a_, (v, t) in zip(ax, panels):
    a_.plot(fl, v.values, '-', color=C, lw=1.6); a_.plot(fl, v.values, 'o', ms=4, color=C, mec='white', mew=0.8)
    a_.plot(0.02, v.loc[0.02], 'o', ms=7, mfc='none', mec='#222', mew=1.0)
    a_.set_xscale('log'); a_.set_xticks([0.002, 0.01, 0.04, 0.16]); a_.set_xticklabels(['0.002', '0.01', '0.04', '0.16'])
    a_.set_title(t, fontsize=8, loc='left'); a_.grid(color='#eeeeee', lw=0.5); a_.set_axisbelow(True)
    a_.set_xlabel('Range floor (raw units)', fontsize=7.5)
fig.tight_layout(); fig.savefig(P / 'figure_5.png', dpi=600); plt.close(fig)
print(g[['mae', 'retained', 'regret', 'activation']].round(4))
print(bt.round(4).to_string())

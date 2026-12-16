"""Figures 3, 4 and 5 of the revised manuscript (paired contrasts, floor sensitivity,
coordinator-free agreement), computed from the archived outputs."""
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
metrics = [('mae', '(a) MAE', 1), ('regret', '(b) Regret', 1), ('retained', '(c) Retention (pp)', 100)]
fig, ax = plt.subplots(1, 3, figsize=(6.4, 3.0), sharey=True)
y = list(range(len(order)))[::-1]
for k, (m, title, sc) in enumerate(metrics):
    for yi, meth in zip(y, order):
        r = bt[(bt.method == meth) & (bt.metric == m)].iloc[0]
        ax[k].plot([r.lo * sc, r.hi * sc], [yi, yi], color=C, lw=1.6, solid_capstyle='round')
        ax[k].plot(r['mean'] * sc, yi, 'o', ms=5, color=C, mec='white', mew=0.8)
    ax[k].axvline(0, color='#888', lw=0.8, ls='--'); ax[k].set_title(title, fontsize=9, loc='left')
    ax[k].tick_params(axis='x', labelsize=8); ax[k].xaxis.set_major_locator(plt.MaxNLocator(4))
    ax[k].grid(axis='x', color='#e5e5e5', lw=0.5); ax[k].set_axisbelow(True); ax[k].tick_params(axis='y', length=0)
ax[0].set_xticks([-0.10, -0.05, 0.0]); ax[0].set_yticks(y); ax[0].set_yticklabels(order, fontsize=9); ax[0].set_ylim(-0.6, len(order) - 0.4)
fig.supxlabel('Difference: regularized median minus comparator', fontsize=8.5)
fig.tight_layout(); fig.savefig(P / 'figure_3.png', dpi=600); plt.close(fig)
# Figure 4: post hoc floor sensitivity, minority-replacement regime, direct mean aggregation
s = pd.read_csv(P / 'v16_sensitivity.csv'); g = s[s.regime == 1].groupby('floor').mean(numeric_only=True)
fl = g.index.values
panels = [(g.mae, '(a) MAE'), (g.retained * 100, '(b) Retention (%)'), (g.regret, '(c) Regret'), (g.activation * 100, '(d) Floor activation (%)')]
fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6)); ax = axs.ravel()
for a_, (v, t) in zip(ax, panels):
    a_.plot(fl, v.values, '-', color=C, lw=1.6); a_.plot(fl, v.values, 'o', ms=4, color=C, mec='white', mew=0.8)
    a_.axvline(0.02, color='#888888', lw=0.8, ls=':')
    a_.plot(0.02, v.loc[0.02], 'o', ms=7, mfc='none', mec='#222', mew=1.0)
    a_.set_xscale('log'); a_.set_xticks([0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16])
    a_.set_xticklabels(['0.002', '0.005', '0.01', '0.02', '0.04', '0.08', '0.16'], fontsize=7.5)
    a_.minorticks_off()
    a_.set_title(t, fontsize=9, loc='left'); a_.grid(color='#eeeeee', lw=0.5); a_.set_axisbelow(True)
    a_.set_xlabel('Range floor τ (raw units, log scale)', fontsize=8)
fig.tight_layout(); fig.savefig(P / 'figure_4.png', dpi=600); plt.close(fig)
print(g[['mae', 'retained', 'regret', 'activation']].round(4))
print(bt.round(4).to_string())

# Figure 5: coordinator-free scale agreement (Section 6.11)
tr = pd.read_csv(P / 'resilient_scale_trace.csv'); d = pd.read_csv(P / 'resilient_scale.csv')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
t = tr[tr.t <= 30]
ax[0].semilogy(t.t, t.max_spread, '--', color='#7f9bb3', lw=1.6, label='maximum over profiles')
ax[0].semilogy(t.t, t.median_spread, '-', color='#2b6cb0', lw=2, label='median over profiles')
ax[0].set_xlabel('W-MSR iteration t'); ax[0].set_ylabel(r'$\max_j\,\Delta_j(t)$')
ax[0].set_title('(a) Endpoint disagreement, all criteria', loc='left', fontsize=9)
ax[0].legend(frameon=False, fontsize=8); ax[0].grid(axis='y', alpha=.25)
s = d[d.omega == '2^-4']
sty = {'floor_0.005': ('#9fb6c8', 's', ':'), 'floor_0.02': ('#2b6cb0', 'o', '-'), 'floor_0.08': ('#173a5e', '^', '-.')}
for m, (c, mk, ls) in sty.items():
    g = s[s.method == m].sort_values('t')
    ax[1].plot(g.t, 100 * g.certified / g.total, ls=ls, marker=mk, ms=3.5, color=c, lw=1.5,
               label=f'certified by Prop. 9(iv), τ = {m.split("_")[1]}')
g = s[s.method == 'floor_0.02'].sort_values('t')
ax[1].plot(g.t, 100 * g.agree / g.total, '--', color='#c05621', lw=1.6, label='equal to terminal proxy choice, τ = 0.02')
ax[1].set_xlabel('W-MSR iteration t'); ax[1].set_ylabel('Selections (%)'); ax[1].set_xlim(0, 30)
ax[1].set_title('(b) Current-margin certificate (ω = 2⁻⁴)', loc='left', fontsize=9)
ax[1].grid(axis='y', alpha=.25)
h_, l_ = ax[1].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(P / 'figure_5.png', dpi=600); plt.close(fig)

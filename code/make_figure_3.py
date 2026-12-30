"""Figure 3: decision scheme for choosing and checking a normalization procedure."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(7.2, 6.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
def box(x, y, w, h, text, kind):
    fc, ec, ls = {'q': ('#eaf1fb', '#1d5fa8', '-'), 'a': ('#ffffff', '#333333', '-'), 's': ('#f3f3f3', '#333333', '-')}[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1.1))
    ax.text(x, y, text, ha='center', va='center', linespacing=1.3)
def arrow(a, b, label=None, dx=0, dy=0):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color='#333333', lw=1))
    if label: ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, label, ha='center', va='center', style='italic')
L, R = 27, 77
ys = [93, 76, 59, 40, 23, 6]
box(L, ys[0], 46, 9, 'Must the size of rating differences be\ncomparable between assessors?', 'q')
box(L, ys[1], 46, 9, 'Is it plausible that fewer than half of\nthe assessors are unreliable?', 'q')
box(L, ys[2], 46, 9, 'Are errors likely to affect all criteria of an\nassessor by a similar relative amount?', 'q')
box(L, ys[3], 46, 11, 'Use median endpoints. Run Algorithm 1 for\nevery set of b assessors; set the floor by (18)\nor Proposition 6', 's')
box(L, ys[4], 46, 9, 'Primary objective: can a rival\ntie or strictly overtake the selected one?', 'q')
box(L, ys[5], 46, 8, 'Certify a unique primary minimizer\nfor b assessors', 'a')
box(R, ys[0], 40, 9, 'Normalize the ratings of each assessor on\ntheir own range (Section 7.4)', 'a')
box(R, ys[1], 40, 9, 'No scale rule is protected by theory;\ncollect or check the data first', 'a')
box(R, ys[2], 40, 9, 'Prefer trimmed min–max and test\nconcrete errors (Section 7.2)', 'a')
box(R, ys[3], 40, 11, 'If the minimum width is zero: drop the\ncriterion, accept distortion or collect\nmore ratings', 'a')
box(R, ys[4], 40, 9, 'Report potential rivals and sets;\ndistinguish ties from strict overtaking', 'a')
for i, lab in enumerate(['yes', 'yes', 'no', None, 'no']):
    arrow((L, ys[i] - (6 if i == 3 else 5)), (L, ys[i + 1] + (6 if i == 2 else 5 if i < 4 else 4)), lab, 3.2)
for i, lab in [(0, 'no'), (1, 'no'), (2, 'yes'), (3, None), (4, 'yes')]:
    arrow((L + 23.6, ys[i]), (R - 20.6, ys[i]), lab, 0, 2)
fig.savefig('Figure_3.pdf', bbox_inches='tight'); fig.savefig('Figure_3.png', dpi=600, bbox_inches='tight')

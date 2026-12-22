"""Plot the central distance and full36 sensitivity results from released tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEAL = '#007f78'
ORDERS = ['ascending', 'descending', 'perm1729', 'perm1730', 'perm1731', 'perm1732',
          'arithmetic_mean_six_scores']


def title(ax, label, text):
    ax.text(-.02, 1.12, label, transform=ax.transAxes, weight='bold', fontsize=10,
            ha='right', va='baseline')
    ax.set_title(text, loc='left', fontsize=9, pad=12)


def save(fig, path):
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not min(limits) <= tick.get_loc() <= max(limits):
                    hidden.update([tick.label1, tick.label2])
    for text in fig.findobj(Text):
        if text in hidden or not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1, text.get_text()
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=220)
    plt.close(fig)


def distance(out):
    base = ROOT/'results/figures/figure_2'
    methods = ['Flow D', 'Flow F', 'Categorical AR', 'Binary additive', 'Binary pairwise',
               'Measured-single', 'Neural pair', 'Neural potential', 'Pool mean']
    a = pd.read_csv(base/'exact50_absolute.csv').set_index('method').loc[methods]
    d = pd.read_csv(base/'distance_summary.csv')
    f = pd.read_csv(base/'fixed41_50_summary.csv')
    fig = plt.figure(figsize=(6.5, 5.7))
    ax = fig.add_axes([.12, .64, .85, .28])
    bx = fig.add_axes([.12, .22, .36, .28])
    cx = fig.add_axes([.64, .22, .33, .28])
    nx = fig.add_axes([.12, .09, .36, .055])
    ax.errorbar(np.arange(len(a)), a.estimate, yerr=[a.estimate-a.low, a.high-a.estimate],
                fmt='o', color=TEAL, capsize=2, ms=3)
    ax.set(xticks=range(len(a)), xticklabels=[x.replace(' ', '\n', 1) for x in methods],
           ylabel='Selected enrichment (log10)')
    title(ax, '(A)', 'Selection at 50 substitutions (36 parents)')
    bx.plot(d.distance, d.estimate, color=TEAL)
    bx.fill_between(d.distance, d.low, d.high, color=TEAL, alpha=.18)
    last = d[d.n.eq(1)]
    bx.scatter(last.distance, last.estimate, facecolors='white', edgecolors=TEAL, s=18)
    bx.axhline(0, color='.5', ls='--', lw=.7)
    bx.set(xlim=(1, 56), ylabel='D − F (log10)', xticklabels=[])
    title(bx, '(B)', 'Full distance sweep')
    nx.step(d.distance, d.n, where='mid', color='.45', lw=.8)
    nx.set(xlim=(1, 56), yticks=[1, 36], ylabel='Parents', xlabel='Exact substitutions',
           xticks=[1, 10, 20, 30, 40, 50, 55])
    cx.fill_between(f.distance, f.sim_low, f.sim_high, color=TEAL, alpha=.18)
    cx.errorbar(f.distance, f.estimate, yerr=[f.estimate-f.low, f.high-f.estimate],
                fmt='o-', color=TEAL, ms=3, capsize=2)
    cx.axhline(0, color='.5', ls='--', lw=.7)
    cx.set(xlabel='Exact substitutions', xticks=[41, 44, 47, 50])
    title(cx, '(C)', 'Fixed cohort (23 parents)')
    fig.text(.12, .012, 'Parent-bootstrap intervals conditional on the measured library and three fitted seeds.', fontsize=7)
    save(fig, out/'figure_2')


def sensitivity(out):
    base = ROOT/'results/figures/figure_3'
    orders = pd.read_csv(base/'order_summary.csv').set_index('order_id').loc[ORDERS]
    parents = pd.read_csv(base/'parent_gains.csv').sort_values('parent_index')
    omissions = pd.read_csv(base/'library_omissions.csv')
    fig = plt.figure(figsize=(6.5, 6.2))
    a = fig.add_axes([.30, .68, .66, .22])
    b = fig.add_axes([.13, .38, .83, .18])
    c = fig.add_axes([.30, .10, .66, .16])
    a.errorbar(orders.estimate, np.arange(7), xerr=[orders.estimate-orders.low, orders.high-orders.estimate],
               fmt='o', color=TEAL, capsize=2, ms=3)
    a.set(yticks=range(7), yticklabels=['Ascending', 'Descending', 'Permutation 1729', 'Permutation 1730',
          'Permutation 1731', 'Permutation 1732', 'Mean of six scores'], ylim=(6.5, -.5), xlabel='D − F (log10)')
    title(a, '(A)', 'Order sensitivity across 36 parents')
    b.scatter(parents.parent_index, parents.difference, color=TEAL, s=12)
    b.axhline(0, color='.5', ls='--', lw=.7)
    b.set(xlim=(0, 37), xlabel='Parent index (sequence-hash order)', ylabel='D − F (log10)')
    title(b, '(B)', 'Individual-parent updating gains')
    schemes = ['published_design_family', 'hamming_connected_component_5', 'hamming_connected_component_10']
    for i, scheme in enumerate(schemes):
        frame = omissions[omissions.scheme.eq(scheme)].sort_values('omission_id')
        jitter = np.linspace(-.16, .16, len(frame))
        c.scatter(frame.estimate, i+jitter, color=TEAL, alpha=.22, s=6)
        row = frame.sort_values('removed', ascending=False).iloc[0]
        c.errorbar(row.estimate, i, xerr=[[row.estimate-row.seed_min], [row.seed_max-row.estimate]],
                   fmt='o', color='#bc5b18', capsize=2, ms=4)
        right = row.estimate > .25
        c.annotate(f'{int(row.removed)} removed, {int(row.n)} parents', (row.estimate, i),
                   xytext=(-4 if right else 4, 9), ha='right' if right else 'left',
                   textcoords='offset points', fontsize=6.5)
    c.axvline(0, color='.5', ls='--', lw=.7)
    c.set(yticks=range(3), yticklabels=['Design family', 'Hamming ≤5', 'Hamming ≤10'],
          ylim=(2.6, -.7), xlabel='D − F averaged over seeds (log10)')
    title(c, '(C)', 'Library-component omissions')
    fig.text(.13, .014, 'A: conditional parent-bootstrap intervals. C: orange bars show seed ranges, not confidence intervals.', fontsize=7)
    save(fig, out/'figure_3')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/figures')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'pdf.fonttype': 42, 'lines.linewidth': 1})
    distance(args.output_dir)
    sensitivity(args.output_dir)
    print(f'Created figure_2 and figure_3 PDF/PNG files in {args.output_dir}')

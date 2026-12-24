"""Analysis from saved outputs only (no model). Usage: python3 analyze.py [--old <earlier summary.json>]
nDCG@10 with bootstrap intervals, paired cut-minus-full gaps, 100-query subsets, per-query head ranks, figures."""
import argparse, json, os
import numpy as np
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--old', default=None, help='summary.json of the earlier 100-query run (for the old gap)')
args = ap.parse_args()
rng = np.random.default_rng(1)
B, T, L, H = 10000, 0.001, 28, 16
sizes = [s for s in ['0.6b', '1.7b'] if os.path.exists(f'results/{s}/ndcg.npy')]
old = json.load(open(args.old)) if args.old else None


def ci(x):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


out = {}
for s in sizes:
    nd = np.load(f'results/{s}/ndcg.npy').astype(float)
    sets = json.load(open(f'results/{s}/sets.json'))['sets']
    names = list(sets)
    col = lambda n: nd[:, names.index(n)]
    key = 'core' if f'core_t{T}_p0.0' in sets else None
    o = dict(n_queries=int(nd.shape[0]), head_sets=key or 'pilot only')
    tok = json.load(open(f'results/{s}/named.json'))['tokens']
    o['prompt_tokens_min_max'] = [int(min(tok)), int(max(tok))]
    groups = ([f'core_t{t}' for t in [0.001, 0.01, 0.1]] if key else []) + ['pilot_t0.01']
    for g in groups:
        a, b = col(f'{g}_p0.0'), col(f'{g}_p0.5')
        d = b - a
        o[g] = dict(full=ci(a), cut=ci(b), cut_minus_full=ci(d), first100_cut_minus_full=ci(d[:100]),
                    share_cut_worse=round(float((d < 0).mean()), 3), share_tied=round(float((d == 0).mean()), 3),
                    share_cut_better=round(float((d > 0).mean()), 3))
        # spread of the gap if only 100 queries are drawn from these 1000
        sub = np.array([d[rng.choice(len(d), 100, replace=False)].mean() for _ in range(20000)])
        o[g]['subsets100'] = dict(p2_5=round(float(np.percentile(sub, 2.5)), 4), p97_5=round(float(np.percentile(sub, 97.5)), 4),
                                  sd=round(float(sub.std()), 4))
        np.save(f'results/{s}/subsets100_{g}.npy', sub.astype(np.float32))
        okey = f'own_t{T}' if g == f'core_t{T}' else g
        if g in (f'core_t{T}', 'pilot_t0.01') and old and f'{s}_8bit' in old and okey in old[f'{s}_8bit']:
            og = old[f'{s}_8bit'][okey]['cut_minus_full'][0]
            o[g]['old100_gap'] = og
            o[g]['subsets100']['share_at_or_below_old_gap'] = round(float((sub <= og).mean()), 4)
        if g == f'core_t{T}':
            # where does the loss come from: share of the total loss carried by the 10% worst queries
            loss = np.sort(-d)[::-1]
            o[g]['loss_share_worst10pct'] = round(float(loss[:len(d) // 10].sum() / d.sum() * -1), 3)
    o['icr'] = dict(full=ci(col('icr_28')), cut=ci(col('icr_14')))
    r28 = np.stack([col(f'rand28_{i}') for i in range(100)], 1)
    r14 = np.stack([col(f'rand14_{i}') for i in range(100)], 1)
    o['random8'] = dict(full=ci(r28.mean(1)), cut=ci(r14.mean(1)))
    tm = json.load(open(f'results/{s}/times.json'))
    med = {t: float(np.median([x['s'] for x in tm['times'] if x['tag'] == t])) for t in ['full', 'cut', 'stop']}
    o['timing'] = dict(head_set=tm['head_set'], n=len(tm['times']) // 3, stop_layers=tm['stop_layers'],
                       max_score_diff_full_vs_stop=max(tm['max_abs_score_diff_full_vs_stop']),
                       median_s={k: round(v, 3) for k, v in med.items()}, saved_stop=round(1 - med['stop'] / med['full'], 3))
    # per-query look at single heads
    S = np.stack([col(f'head_{l}_{h}') for l in range(L) for h in range(H)], 1)  # [Q, 448]
    mean_single = S.mean(0)
    o['single_heads'] = dict(best_overall=[divmod(int(i), H) for i in np.argsort(-mean_single)[:8]],
                             best_overall_mean=[round(float(mean_single[i]), 3) for i in np.argsort(-mean_single)[:8]])
    if key:
        full_h = [tuple(x) for x in sets[f'core_t{T}_p0.0']]
        cut_h = [tuple(x) for x in sets[f'core_t{T}_p0.5']]
        per = {}
        for l, h in sorted(set(full_h) | set(cut_h)):
            v = S[:, l * H + h]
            per[f'{l}-{h}'] = dict(in_full=(l, h) in full_h, in_cut=(l, h) in cut_h, mean_alone=round(float(v.mean()), 3),
                                   overall_rank=int((mean_single > mean_single[l * H + h]).sum() + 1),
                                   share_gold_first=round(float((v == 1).mean()), 3))
        o['listed_heads_alone'] = per
        deep = [x for x in full_h if x[0] >= 14]
        dmax = S[:, [l * H + h for l, h in deep]].max(1)
        cmax = S[:, [l * H + h for l, h in cut_h]].max(1)
        adv = S[:, [l * H + h for l, h in deep]].mean(1) - S[:, [l * H + h for l, h in cut_h]].mean(1)
        d = col(f'core_t{T}_p0.5') - col(f'core_t{T}_p0.0')
        rho, p = spearmanr(adv, d)
        o['deep_vs_cut_heads'] = dict(deep_heads=[f'{l}-{h}' for l, h in deep],
                                      best_deep_beats_best_cut=round(float((dmax > cmax).mean()), 3),
                                      best_cut_beats_best_deep=round(float((dmax < cmax).mean()), 3),
                                      best_tied=round(float((dmax == cmax).mean()), 3),
                                      share_deep_mean_better=round(float((adv > 0).mean()), 3),
                                      gap_when_deep_mean_better=ci(d[adv > 0]), gap_when_deep_mean_not_better=ci(d[adv <= 0]),
                                      spearman_deep_advantage_vs_gap=round(float(rho), 3), p=float(f'{p:.2g}'))
    out[s] = o
json.dump(out, open('results/summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))

def figure(G, name, title_heads):
    """left: nDCG@10 for no cut / 50% cut / stop; then one panel per size: the gap over random 100-query subsets."""
    plt.rcParams.update({'font.size': 8})
    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 1 + len(sizes), width_ratios=[1.25] + [1] * len(sizes))
    ax1 = fig.add_subplot(gs[0])
    cols = ['#0072B2', '#E69F00', '#009E73']  # Okabe-Ito
    labels = ['no cut (28 layers)', '50% cut (14 layers)', 'stop after deepest head']
    x = np.arange(len(sizes))
    for j, k in enumerate(['full', 'cut', 'stop']):
        m = [out[s][G]['cut' if k == 'cut' else 'full'] for s in sizes]
        ax1.bar(x + (j - 1) * 0.26, [v[0] for v in m], 0.26, yerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]], capsize=2,
                color=cols[j], edgecolor='black', lw=0.4, hatch=['', '//', '..'][j], label=labels[j])
    for i, s in enumerate(sizes):
        rm = out[s]['random8']['full'][0]
        ax1.plot([x[i] - 0.4, x[i] + 0.4], [rm, rm], color='black', ls=':', lw=1.2, zorder=5)
    ax1.plot([], [], color='black', ls=':', lw=1, label='random 8 heads, 28 layers')
    ax1.set_xticks(x); ax1.set_xticklabels([f'Qwen3-{s.upper()}' for s in sizes])
    ax1.set_ylim(0.3, 0.72); ax1.set_ylabel(f'nDCG@10 ({out[sizes[0]]["n_queries"]} NQ dev queries)')
    ax1.set_title(title_heads, fontsize=7.5)
    ax1.spines[['top', 'right']].set_visible(False)
    for i, s in enumerate(sizes):
        ax = fig.add_subplot(gs[1 + i])
        sub = np.load(f'results/{s}/subsets100_{G}.npy')
        g = out[s][G]
        ax.hist(sub, bins=50, color='#BBBBBB', edgecolor='#777777', lw=0.3, density=True, label='random 100 of the 1000')
        ax.axvline(g['cut_minus_full'][0], color='#0072B2', lw=1.8, ymax=0.66, label='all 1000')
        if 'old100_gap' in g:
            ax.axvline(g['old100_gap'], color='#D55E00', lw=1.4, ls='--', ymax=0.66, label='earlier 100 (NQ train)')
        ax.axvline(0, color='black', lw=0.6)
        ax.set_xlim(-0.14, 0.01); ax.set_xticks([-0.12, -0.08, -0.04, 0])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
        ax.set_title(f'Qwen3-{s.upper()}, gap per test set', fontsize=7.5)
        ax.set_xlabel('gap in nDCG@10 (cut minus no cut)', fontsize=7)
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
        if i == 0:
            ax.legend(fontsize=6, frameon=False, loc='upper left')
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f'results/{name}.pdf'); fig.savefig(f'results/{name}.png', dpi=150)


if all(f'core_t{T}' in out[s] for s in sizes):
    figure(f'core_t{T}', 'figure_gap', 'shared CoRe top-8 lists, t = 0.001')
figure('pilot_t0.01', 'figure_public', 'own pilot heads (found in 0.6B, t = 0.01)')

# public summary - only what does not use the shared head lists
pub = {}
for s in sizes:
    o = out[s]
    pub[s] = {k: o[k] for k in ['n_queries', 'prompt_tokens_min_max', 'pilot_t0.01', 'icr', 'random8', 'single_heads']}
json.dump(pub, open('results/public_summary.json', 'w'), indent=1)

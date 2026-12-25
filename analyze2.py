"""Analysis of run_sets.py outputs (no model). Usage: python3 analyze2.py
Leave one out over the top heads, top K with and without the 50% cut, every cut depth. Paired 95% bootstrap intervals.
Writes results/summary2.json (every source) and results/public_summary2.json + figures (own pilot heads only)."""
import json, os
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B, L, H, HALF = 10000, 28, 16, 14
KS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
sizes = [s for s in ['0.6b', '1.7b'] if os.path.exists(f'results/sets2/{s}/ndcg.npy')]
r6 = lambda v: round(float(v), 6)


def load(s):
    nd = np.load(f'results/sets2/{s}/ndcg.npy').astype(float)
    sets = json.load(open(f'results/sets2/{s}/sets.json'))['sets']
    return nd, sets, {n: i for i, n in enumerate(sets)}


def summarize(s, src, nd, sets, ix, idx):
    col = lambda n: nd[:, ix[n]]

    def ci(x):
        m = x[idx].mean(1)
        return [r6(x.mean()), r6(np.percentile(m, 2.5)), r6(np.percentile(m, 97.5))]

    o = dict(n_queries=int(nd.shape[0]))
    # top K, full and cut
    o['topk'] = {}
    for k in KS:
        a, b = col(f'{src}|top{k}|full'), col(f'{src}|top{k}|cut')
        hs = sets[f'{src}|top{k}|full']
        o['topk'][k] = dict(full=ci(a), cut=ci(b), cut_minus_full=ci(b - a),
                            share_cut_worse=round(float((b < a).mean()), 3), share_tied=round(float((b == a).mean()), 3),
                            deepest_layer_full=int(max(l for l, _ in hs)), stop_layers=int(max(l for l, _ in hs)) + 1,
                            heads_in_cut_layers=int(sum(l < HALF for l, _ in hs)))
    for k in [16, 32]:
        o['topk'][k]['minus_top8_full'] = ci(col(f'{src}|top{k}|full') - col(f'{src}|top8|full'))
        o['topk'][k]['minus_top8_cut'] = ci(col(f'{src}|top{k}|cut') - col(f'{src}|top8|cut'))
    # every cut depth
    o['depth'] = {}
    for k in [8, 16, 32]:
        full = col(f'{src}|top{k}|full')
        rows = []
        for d in range(1, L + 1):
            x = col(f'{src}|top{k}|d{d}')
            rows.append(dict(d=d, mean=r6(x.mean()), minus_full=ci(x - full)))
        same = [r['d'] for r in rows if np.allclose(col(f'{src}|top{k}|d{r["d"]}'), full)]
        within = [r['d'] for r in rows if r['minus_full'][1] <= 0 <= r['minus_full'][2]]
        best = max(rows, key=lambda r: r['mean'])
        o['depth'][k] = dict(rows=rows, first_depth_identical_to_full=min(same), first_depth_ci_covers_zero=min(within),
                             best_depth=best['d'], best_mean=best['mean'])
    # leave one out
    o['loo'] = {}
    for k, tag in [(8, 'full'), (8, 'cut'), (16, 'full')]:
        base = col(f'{src}|top{k}|{tag}')
        rows = []
        for l, h in sets[f'{src}|top{k}|{tag}']:
            x = col(f'{src}|top{k}|{tag}|minus_{l}-{h}')
            d = x - base
            rows.append(dict(head=f'{l}-{h}', mean=r6(x.mean()), minus_base=ci(d), share_changed=round(float((d != 0).mean()), 3),
                             share_worse=round(float((d < 0).mean()), 3), share_better=round(float((d > 0).mean()), 3)))
        order = sorted(rows, key=lambda r: r['minus_base'][0])
        o['loo'][f'top{k}_{tag}'] = dict(base=ci(base), rows=rows, most_needed=order[0]['head'],
                                          n_ci_below_zero=int(sum(r['minus_base'][2] < 0 for r in rows)),
                                          n_ci_above_zero=int(sum(r['minus_base'][1] > 0 for r in rows)))
    # single-head nDCG from the earlier 1,000-query run (same queries, same pass), for the top-8 heads
    if os.path.exists(f'results/{s}/ndcg.npy'):
        old = np.load(f'results/{s}/ndcg.npy')
        on = {n: i for i, n in enumerate(json.load(open(f'results/{s}/sets.json'))['sets'])}
        singles = {f'{l}-{h}': float(old[:, on[f'head_{l}_{h}']].mean()) for l in range(L) for h in range(H)}
        rank = {k: i + 1 for i, k in enumerate(sorted(singles, key=lambda k: -singles[k]))}
        for r in o['loo']['top8_full']['rows'] + o['loo']['top8_cut']['rows'] + o['loo']['top16_full']['rows']:
            r['alone'] = r6(singles[r['head']])
            r['alone_rank_of_448'] = rank[r['head']]
        # does the detection score order heads the way reranking alone does?
        sc = None
        if src.startswith('core_t'):
            f = f'data/head_scores/qwen3-{s}/core_temp{src[6:]}_prune0.0.json'
            sc = {k: v for k, v in json.load(open(f)).items()}
        elif src == 'pilot_t0.01':
            a = np.load('data/pilot_core_score_t0.01.npy')
            sc = {f'{l}-{h}': float(a[l, h]) for l in range(L) for h in range(H)}
        keys = sorted(singles)
        x, y = [sc[k] for k in keys], [singles[k] for k in keys]
        topn = sorted(keys, key=lambda k: -sc[k])[:32]
        o['score_vs_alone'] = dict(spearman_all_448=r6(spearmanr(x, y)[0]),
                                   spearman_top32=r6(spearmanr([sc[k] for k in topn], [singles[k] for k in topn])[0]))
        # sanity check - the top-8 sets must reproduce the earlier run exactly
        lab = 'core_t0.001' if src == 'core_t0.001' else src
        for tag, p in [('full', '0.0'), ('cut', '0.5')]:
            k = f'{lab}_p{p}'
            if k in on:
                o.setdefault('reproduces_earlier_run', {})[tag] = bool(np.array_equal(old[:, on[k]], col(f'{src}|top8|{tag}').astype(np.float32)))
    return o


rng = np.random.default_rng(2)
out, pub = {}, {}
for s in sizes:
    nd, sets, ix = load(s)
    idx = rng.integers(0, nd.shape[0], (B, nd.shape[0]))
    srcs = sorted({n.split('|')[0] for n in sets})
    out[s] = {src: summarize(s, src, nd, sets, ix, idx) for src in srcs}
    pub[s] = {'pilot_t0.01': out[s]['pilot_t0.01']}
json.dump(out, open('results/summary2.json', 'w'), indent=1)
json.dump(pub, open('results/public_summary2.json', 'w'), indent=1)

COL = {'0.6b': '#0072B2', '1.7b': '#D55E00'}


def fig_topk(src, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for s in sizes:
        t = out[s][src]['topk']
        ax.plot(KS, [t[k]['full'][0] for k in KS], '-o', color=COL[s], label=f'Qwen3-{s.upper()}, no cut')
        ax.plot(KS, [t[k]['cut'][0] for k in KS], '--s', color=COL[s], mfc='white', label=f'Qwen3-{s.upper()}, 50% cut')
    ax.set_xscale('log', base=2); ax.set_xticks(KS); ax.set_xticklabels(KS)
    ax.set_xlabel('number of top heads K'); ax.set_ylabel('nDCG@10 (1,000 NQ queries)')
    ax.legend(fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path + '.pdf'); fig.savefig(path + '.png', dpi=150)
    plt.close(fig)


def fig_loo(src, path, title):
    fig, axs = plt.subplots(2, len(sizes), figsize=(5.6 * len(sizes), 5.6), squeeze=False)
    for j, s in enumerate(sizes):
        for i, (key, lab) in enumerate([('top8_full', 'no cut'), ('top8_cut', '50% cut')]):
            ax = axs[i, j]
            rows = out[s][src]['loo'][key]['rows']
            y = np.array([-r['minus_base'][0] for r in rows])
            lo = np.array([-r['minus_base'][2] for r in rows]); hi = np.array([-r['minus_base'][1] for r in rows])
            c = ['#0072B2' if v > 0 else '#D55E00' for v in y]
            ax.bar(range(8), y, 0.6, color=c, yerr=[y - lo, hi - y], capsize=2)
            ax.axhline(0, color='black', lw=0.6)
            ax.set_xticks(range(8)); ax.set_xticklabels([r['head'] for r in rows], fontsize=8)
            ax.set_title(f'Qwen3-{s.upper()}, top 8, {lab}', fontsize=10)
            ax.set_ylabel('nDCG@10 lost without it', fontsize=9)
            ax.spines[['top', 'right']].set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel('head dropped (layer-head), in list order', fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path + '.pdf'); fig.savefig(path + '.png', dpi=150)
    plt.close(fig)


def fig_depth(src, path, title):
    fig, axs = plt.subplots(1, len(sizes), figsize=(11, 3.6), sharey=True)
    for a, s in zip(np.atleast_1d(axs), sizes):
        for k, m, c in [(8, 'o', '#000000'), (16, 's', '#0072B2'), (32, '^', '#009E73')]:
            rows = out[s][src]['depth'][k]['rows']
            a.plot([r['d'] for r in rows], [r['mean'] for r in rows], '-' + m, ms=3, color=c, label=f'top {k}')
        a.axvline(HALF, color='#E69F00', ls='--', lw=1)
        a.text(HALF + 0.3, 0.04, '50% cut', color='#9a6700', fontsize=8, transform=a.get_xaxis_transform())
        a.set_xlabel('layers kept (heads re-picked from these layers)')
        a.set_title(f'Qwen3-{s.upper()}', fontsize=10)
        a.spines[['top', 'right']].set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel('nDCG@10 (1,000 NQ queries)')
    np.atleast_1d(axs)[0].legend(fontsize=8, frameon=False, loc='lower right')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path + '.pdf'); fig.savefig(path + '.png', dpi=150)
    plt.close(fig)


if sizes and 'core_t0.001' in out[sizes[0]]:
    fig_topk('core_t0.001', 'results/figure_topk', 'Top K heads, shared CoRe head scores (t = 0.001)')
    fig_loo('core_t0.001', 'results/figure_loo', 'Leave one out, shared CoRe head scores (t = 0.001)')
    fig_depth('core_t0.001', 'results/figure_depth', 'Every cut depth, shared CoRe head scores (t = 0.001)')
if sizes:
    fig_topk('pilot_t0.01', 'results/figure_public2_topk', 'Top K heads, own 0.6B pilot head scores (t = 0.01)')
    fig_loo('pilot_t0.01', 'results/figure_public2_loo', 'Leave one out, own 0.6B pilot head scores (t = 0.01)')
    fig_depth('pilot_t0.01', 'results/figure_public2_depth', 'Every cut depth, own 0.6B pilot head scores (t = 0.01)')
print('ok', sizes)

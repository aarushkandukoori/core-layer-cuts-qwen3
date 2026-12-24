"""Rerank the larger NQ test set with every head set (and every single head) from one full pass per query,
then time the three depths on a few queries and check that stopping after the deepest head changes no score.
Usage: python3 run.py --size 0.6b|1.7b [--n 1000] [--smoke]. Saves to results/<size>/ and resumes from a checkpoint."""
import argparse, json, os, sys, time
import mlx.core as mx
import numpy as np
from model import encode, forward, get, suffix
from parse_heads import read

ap = argparse.ArgumentParser()
ap.add_argument('--size', choices=['0.6b', '1.7b'], required=True)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--time-n', type=int, default=20)
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
L, H, K, HALF, BITS = 28, 16, 8, 14, 8
MAIN_T = 0.001
out = f'results/{args.size}' + ('_smoke' if args.smoke else '')
os.makedirs(out, exist_ok=True)
data = json.load(open('data/nq1000.json'))[:2 if args.smoke else args.n]
t0 = time.time()
log = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
LIMIT = 3.0


def check():
    peak = mx.get_peak_memory() / 1e9
    if peak > LIMIT:
        sys.exit(f'peak memory {peak:.2f} GB is over the {LIMIT} GB limit, stopping')
    return peak


# head sets, fixed before any query is scored
sets = {}
if os.path.exists('data/linh_top_heads.txt'):  # lists shared by the CoRe authors (kept out of the public repo)
    lin = read()
    for t in [0.001, 0.01, 0.1]:
        for p in [0.0, 0.5]:
            sets[f'core_t{t}_p{p}'] = lin[f'qwen3-{args.size}'][t][p]
pilot = json.load(open('data/pilot_sets.json'))
sets['pilot_t0.01_p0.0'] = [tuple(x) for x in pilot['core_full']]
sets['pilot_t0.01_p0.5'] = [tuple(x) for x in pilot['core_cut']]
rng = np.random.default_rng(0)
for nl in [L, HALF]:
    pool = [(l, h) for l in range(nl) for h in range(H)]
    sets[f'icr_{nl}'] = pool
    for r in range(100):
        sets[f'rand{nl}_{r}'] = [pool[i] for i in rng.choice(len(pool), K, replace=False)]
for l in range(L):
    for h in range(H):
        sets[f'head_{l}_{h}'] = [(l, h)]
names = list(sets)
named = [n for n in names if not n.startswith(('rand', 'head_'))]
W = np.zeros((len(names), L * H), np.float32)
for i, n in enumerate(names):
    for l, h in sets[n]:
        W[i, l * H + h] = 1
json.dump(dict(sets=sets, main_t=MAIN_T, bits=BITS), open(f'{out}/sets.json', 'w'))
W = mx.array(W)

model, tok = get(f'Qwen/Qwen3-{args.size.upper()}', BITS)
log('loaded', args.size, BITS, 'bit, weights GB', round(mx.get_active_memory() / 1e9, 2))


def ndcg(order, rel, ideal):
    d = sum(rel[j] / np.log2(r + 2) for r, j in enumerate(order[:10]))
    return d / sum(g / np.log2(r + 2) for r, g in enumerate(ideal[:10]))


def doc_scores(d, spans):
    """d: [sets, tokens] calibrated attention. CoRe token mask, then sum per document -> [sets, docs]."""
    s = []
    for b, e in spans:
        x = d[:, b:e]
        s.append((x * (x > x.mean(1, keepdims=True) - 2 * x.std(1, ddof=1, keepdims=True))).sum(1))
    return np.stack(s, 1)


# 1. rerank: one full pass (all heads) + one N/A pass per query; checkpoint every 50 queries
ck = f'{out}/partial.npz'
if not os.path.exists(f'{out}/ndcg.npy'):
    res, raw, ntok = [], [], []
    if os.path.exists(ck):
        z = np.load(ck)
        res, raw, ntok = list(z['res']), list(z['raw']), list(z['ntok'])
        log('resuming at query', len(res))
    for i in range(len(res), len(data)):
        ex = data[i]
        ids, spans = encode(tok, ex['docs'])
        n = len(ids)
        suf, nq = suffix(tok, ex['query'])
        att, past = forward(model, ids + suf, n, n + nq, L, keep=n)
        a = W @ mx.stack([att[l] for l in range(L)])[:, :, :n].reshape(-1, n)
        suf, nq = suffix(tok, 'N/A')
        att, _ = forward(model, suf, 0, nq, L, past)
        d = np.array(a - W @ mx.stack([att[l] for l in range(L)])[:, :, :n].reshape(-1, n))
        del past, att, a
        s = doc_scores(d, spans)
        res.append([ndcg(np.argsort(-r, kind='stable'), ex['rel'], ex['ideal']) for r in s])
        raw.append(s[[names.index(x) for x in named]])
        ntok.append(n)
        if i % 50 == 49:
            np.savez(ck, res=np.array(res), raw=np.array(raw), ntok=np.array(ntok))
            log('rerank', i + 1, 'tokens', n, 'peak GB', round(check(), 2))
    np.save(f'{out}/ndcg.npy', np.array(res, np.float32))
    np.save(f'{out}/named_doc_scores.npy', np.array(raw, np.float32))
    json.dump(dict(named=named, tokens=[int(x) for x in ntok]), open(f'{out}/named.json', 'w'))
    m = np.mean(res, 0)
    log('mean nDCG@10', {x: round(float(m[names.index(x)]), 3) for x in named})

# 2. time one rerank (both passes, only the needed heads) at three depths, and check that stopping after the deepest head changes no score
if args.time_n == 0:
    sys.exit(0)
key = f'core_t{MAIN_T}' if f'core_t{MAIN_T}_p0.0' in sets else 'pilot_t0.01'
full, cut = sets[f'{key}_p0.0'], sets[f'{key}_p0.5']
stop = max(l for l, _ in full) + 1
plans = {'full': (L, full), 'cut': (HALF, cut), 'stop': (stop, full)}
times, diffs = [], []
for i, ex in enumerate(data[:2 if args.smoke else args.time_n]):
    ids, spans = encode(tok, ex['docs'])
    n = len(ids)
    tags = ['full', 'cut', 'stop']
    tags = tags[i % 3:] + tags[:i % 3]
    got = {}
    for tag in tags:
        nl, hs = plans[tag]
        need = {}
        for l, h in hs:
            need.setdefault(l, []).append(h)
        mx.clear_cache()
        b = time.perf_counter()
        suf, nq = suffix(tok, ex['query'])
        att, past = forward(model, ids + suf, n, n + nq, nl, need=need, keep=n)
        a = mx.concatenate([att[l][:, :n] for l in sorted(need)]).sum(0)
        suf, nq = suffix(tok, 'N/A')
        att, _ = forward(model, suf, 0, nq, nl, past, need=need)
        a2 = mx.concatenate([att[l][:, :n] for l in sorted(need)]).sum(0)
        mx.eval(a, a2)
        d = np.array(a - a2)[None]
        sec = time.perf_counter() - b
        got[tag] = doc_scores(d, spans)[0]
        times.append(dict(i=i, tag=tag, layers=nl, s=sec, tokens=n))
        del past
    diffs.append(float(np.abs(got['full'] - got['stop']).max()))
json.dump(dict(head_set=key, times=times, stop_layers=stop, max_abs_score_diff_full_vs_stop=diffs), open(f'{out}/times.json', 'w'))
log('time medians', {t: round(float(np.median([x['s'] for x in times if x['tag'] == t])), 3) for t in plans}, 'max score diff full vs stop', max(diffs))
log('done, peak GB', round(check(), 2))

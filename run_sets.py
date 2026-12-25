"""Rerank the 1,000 NQ dev queries with many head sets built from full per-head CoRe scores:
top K at full depth and under a layer cut, every cut depth, and leave-one-out over the top heads.
Usage: python3 run_sets.py --size 0.6b|1.7b [--n 1000] [--smoke]. Saves to results/sets2/<size>/, resumes from a checkpoint."""
import argparse, json, os, sys, time
import mlx.core as mx
import numpy as np
from model import encode, forward, get, suffix

ap = argparse.ArgumentParser()
ap.add_argument('--size', choices=['0.6b', '1.7b'], required=True)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
L, H, HALF, BITS, LIMIT = 28, 16, 14, 8, 3.0
KS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
out = f'results/sets2/{args.size}' + ('_smoke' if args.smoke else '')
os.makedirs(out, exist_ok=True)
data = json.load(open('data/nq1000.json'))[:2 if args.smoke else args.n]
t0 = time.time()
log = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


def check():
    peak = mx.get_peak_memory() / 1e9
    if peak > LIMIT:
        sys.exit(f'peak memory {peak:.2f} GB is over the {LIMIT} GB limit, stopping')
    return peak


def sources():
    """name -> [L, H] array of per-head CoRe scores."""
    src = {}
    for t in ['0.001', '0.01', '0.1']:
        f = f'data/head_scores/qwen3-{args.size}/core_temp{t}_prune0.0.json'
        if os.path.exists(f):
            d = json.load(open(f))
            a = np.full((L, H), -np.inf)
            for k, v in d.items():
                l, h = map(int, k.split('-'))
                a[l, h] = v
            src[f'core_t{t}'] = a
    src['pilot_t0.01'] = np.load('data/pilot_core_score_t0.01.npy')
    return src


def top(score, k, depth=L):
    """Top k heads (layer, head) among layers < depth, ties broken by position."""
    s = score[:depth].ravel()
    o = np.argsort(-s, kind='stable')[:k]
    return [(int(i // H), int(i % H)) for i in o]


# head sets, fixed before any query is scored
sets = {}
for name, sc in sources().items():
    for k in KS:
        sets[f'{name}|top{k}|full'] = top(sc, k)
        sets[f'{name}|top{k}|cut'] = top(sc, k, HALF)
    for k in [8, 16, 32]:
        for d in range(1, L + 1):
            sets[f'{name}|top{k}|d{d}'] = top(sc, k, d)
    for k, depth, tag in [(8, L, 'full'), (8, HALF, 'cut'), (16, L, 'full')]:
        base = top(sc, k, depth)
        for l, h in base:
            sets[f'{name}|top{k}|{tag}|minus_{l}-{h}'] = [x for x in base if x != (l, h)]
names = list(sets)
W = np.zeros((len(names), L * H), np.float32)
for i, n in enumerate(names):
    for l, h in sets[n]:
        W[i, l * H + h] = 1
json.dump(dict(sets=sets, bits=BITS), open(f'{out}/sets.json', 'w'))
log('head sets', len(names))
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


ck = f'{out}/partial.npz'
if os.path.exists(f'{out}/ndcg.npy'):
    sys.exit('already done')
res, ranks = [], []
if os.path.exists(ck):
    z = np.load(ck)
    res, ranks = list(z['res']), list(z['ranks'])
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
    orders = np.argsort(-s, axis=1, kind='stable')
    res.append([ndcg(o, ex['rel'], ex['ideal']) for o in orders])
    gold = ex['rel'].index(1)
    ranks.append((orders == gold).argmax(1) + 1)
    if i % 50 == 49 or i == len(data) - 1:
        np.savez(ck, res=np.array(res), ranks=np.array(ranks))
        log('rerank', i + 1, 'tokens', n, 'peak GB', round(check(), 2))
np.save(f'{out}/ndcg.npy', np.array(res, np.float32))
np.save(f'{out}/gold_rank.npy', np.array(ranks, np.int16))
log('done, peak GB', round(check(), 2))

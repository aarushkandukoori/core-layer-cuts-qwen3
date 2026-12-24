"""Qwen3 forward pass in MLX that also returns, for chosen heads, the mean attention from the query tokens to every earlier token."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

PRE = '<|im_start|>user\n Here are some paragraphs:\n\n'
ASK = 'Please find information that are relevant to the following query in the paragraphs above.\n\nQuery: '
END = '<|im_end|>\n<|im_start|>assistant\n'


def get(name, bits):
    mx.set_cache_limit(128 * 1024 * 1024)
    model, tok = load(name, lazy=True)
    if bits < 16:
        nn.quantize(model, group_size=64, bits=bits)
    mx.eval(model.model.embed_tokens.parameters())
    for layer in model.model.layers:  # one layer at a time keeps the peak low
        mx.eval(layer.parameters())
    mx.eval(model.parameters())
    return model, tok


def encode(tok, docs):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    ids, spans = enc(PRE), []
    for i, d in enumerate(docs):
        ids += enc(f'[document {i + 1}]')
        a = len(ids)
        ids += enc(' ' + d.strip())
        spans.append((a, len(ids)))
        ids += enc('\n\n')
    return ids, spans


def suffix(tok, query):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    q = enc(ASK + query.strip())
    return q + enc(END), len(q)


def causal(n, off):
    return mx.arange(off + n)[None] <= mx.arange(off, off + n)[:, None]


def forward(model, ids, q_from, q_to, n_layers, past=None, need=None, keep=0):
    """Run the first n_layers on ids. need: layer -> heads to read (None = every head). keep: how many leading tokens of (k, v) to return.
    Returns {layer: attention [heads, tokens]} and the kept (k, v) list."""
    h = model.model.embed_tokens(mx.array(ids)[None])
    n, off = len(ids), past[0][0].shape[2] if past else 0
    att, kvs = {}, []
    for i, layer in enumerate(model.model.layers[:n_layers]):
        a, x = layer.self_attn, layer.input_layernorm(h)
        q = a.q_norm(a.q_proj(x).reshape(1, n, a.n_heads, -1)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(1, n, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = a.v_proj(x).reshape(1, n, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = a.rope(q, offset=off), a.rope(k, offset=off)
        if past:
            k, v = mx.concatenate([past[i][0], k], 2), mx.concatenate([past[i][1], v], 2)
        if keep:
            kvs.append((mx.contiguous(k[:, :, :keep]), mx.contiguous(v[:, :, :keep])))
        if need is None or i in need:
            hs = list(range(a.n_heads)) if need is None else need[i]
            rep = a.n_heads // a.n_kv_heads
            qq = q[0, mx.array(hs), q_from:q_to].astype(mx.float32)
            kk = k[0, mx.array([j // rep for j in hs])].astype(mx.float32)
            s = qq @ kk.transpose(0, 2, 1) * a.scale
            row = mx.arange(off + q_from, off + q_to)[:, None]
            s = mx.where(mx.arange(off + n)[None] <= row, s, -mx.inf)
            att[i] = mx.softmax(s, -1).mean(1)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask='causal' if not past else causal(n, off))
        h = h + a.o_proj(o.transpose(0, 2, 1, 3).reshape(1, n, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mx.eval(h, *kvs[-1:], *([att[i]] if i in att else []))
        if past:
            past[i] = None
    return att, kvs

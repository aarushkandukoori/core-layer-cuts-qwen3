"""Read the shared top-8 head lists (text file) into {model: {temp: {prune: [(layer, head), ...]}}}. Layers and heads counted from 0."""
import re


def read(path='data/linh_top_heads.txt'):
    out, cur = {}, None
    for line in open(path):
        m = re.match(r'(qwen3-[\d.]+b)/core_temp([\d.]+)_prune([\d.]+)\.json', line.strip())
        if m:
            cur = out.setdefault(m[1], {}).setdefault(float(m[2]), {}).setdefault(float(m[3]), [])
            continue
        m = re.match(r'\s*\d+\.\s+head\s+(\d+)-(\d+)\s+score=([\d.e-]+)', line)
        if m:
            cur.append((int(m[1]), int(m[2])))
    return out


if __name__ == '__main__':
    for k, v in read().items():
        for t, d in v.items():
            for p, hs in d.items():
                print(k, t, p, len(hs), hs)

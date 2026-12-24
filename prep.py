"""Build the larger NQ test set from the public Tevatron/wikipedia-nq dev file (first 45 MB of nq-dev.jsonl.gz).
Dev queries are disjoint from the NQ train queries used for head detection. No model needed.
Format as in the earlier pilot - 1 positive + the first 19 hard negatives, positive at a random place, 20 documents."""
import json, random, zlib

rng = random.Random(0)
raw = zlib.decompressobj(31).decompress(open('data/raw/nq-dev-head.gz', 'rb').read())
rows = [json.loads(x) for x in raw.split(b'\n')[:-1]]  # the last line may be cut off by the partial download
rows = [r for r in rows if r['positive_passages'] and len(r['negative_passages']) >= 19]
rng.shuffle(rows)


def nq(r, pos):
    g = r['positive_passages'][0]
    docs = [n['title'] + ' ' + n['text'] for n in r['negative_passages'][:19]]
    docs.insert(pos, g['title'] + ' ' + g['text'])
    return dict(qid=r['query_id'], query=r['query'], docs=docs, rel=[int(i == pos) for i in range(20)], ideal=[1])


test = [nq(r, rng.randrange(20)) for r in rows[:1000]]
json.dump(test, open('data/nq1000.json', 'w'))
print('usable rows', len(rows), 'test queries', len(test), 'unique', len({x['qid'] for x in test}))

"""Pair two complete LIBERO-10 sweeps by task, initial state and seed (CPU)."""
import argparse
import json
from pathlib import Path


def load(directory):
    report = json.loads((directory / 'summary.json').read_text())
    rows = {}
    for i in range(10):
        run = json.loads((directory / f'task-{i}.json').read_text())
        assert run['variant'] == report['variant']
        assert (run['chunk'], run['max_steps']) == (8, 520)
        assert len(run['episodes']) == 50
        assert sum(e['success'] for e in run['episodes']) == run['successes']
        for e in run['episodes']:
            j = e['episode']
            assert type(e['success']) is bool and e['task'] == i and 0 <= j < 50
            assert 0 < e['steps'] <= 520 and e['calls'] == (e['steps'] + 7) // 8
            assert e['seed'] == 20261212 + i * 100 + j and (i, j) not in rows
            rows[i, j] = e
    assert len(rows) == report['total'] == 500
    assert list(rows.values()) == report['episodes']
    assert sum(e['success'] for e in rows.values()) == report['successes']
    queues = {u['queue'] for u in report['tasks'].values()}
    assert queues == {'direct'} or ('direct' not in queues and len(queues) == 10)
    return report['variant'], rows


def counts(pairs):
    failures, candidate, base, both = [
        sum(2 * int(x['success']) + int(y['success']) == k for x, y in pairs)
        for k in range(4)
    ]
    return dict(n=len(pairs), base=base+both, optimized=candidate+both,
                difference_pp=round((candidate-base)*100/len(pairs), 2),
                both=both, base_only=base, optimized_only=candidate, neither=failures)


def compare(base, candidate):
    name, lhs = load(base)
    version, rhs = load(candidate)
    assert (name, version) in {('base', '4090_best'), ('5090_eager', '5090_best')}
    pairs = [(lhs[k], rhs[k]) for k in sorted(lhs)]
    for x, y in pairs:
        assert all(x[k] == y[k] for k in ('task', 'episode', 'prompt', 'seed'))
    tasks = []
    for i in range(10):
        group = [pair for pair in pairs if pair[0]['task'] == i]
        labels = ('neither', 'optimized_only', 'base_only', 'both')
        ids = {label: [] for label in labels}
        for x, y in group:
            code = 2 * int(x['success']) + int(y['success'])
            ids[labels[code]].append(x['episode'])
        tally = counts(group)
        assert all(len(rows) == tally[k] for k, rows in ids.items())
        tasks.append(dict(task=i, prompt=group[0][0]['prompt'], **tally, episode_ids=ids))
    return dict(variant=version, total=counts(pairs), tasks=tasks)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    result = compare(a.base, a.candidate)
    if a.out:
        a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(result['total'])

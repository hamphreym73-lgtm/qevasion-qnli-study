"""Audit all class probabilities, splits and eight sets of scores using the standard library."""
from pathlib import Path
from hashlib import sha256
from math import isclose
from collections import Counter
import csv
import json


def verify_results(directory):
    def rows(name):
        with (directory / name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def data(name):
        return json.loads((directory / name).read_text(encoding='utf8'))

    scores = data('metrics.json')
    compact = {r['model']:r for r in rows('metrics.csv')}
    records = rows('predictions.csv')
    assignments = rows('splits.csv')
    assert len(records) == 4540 and len(scores) == 8
    assert len(set((a['model'],a['row_id']) for a in records)) == len(records)
    assert Counter(a["split"] for a in assignments) == dict(
        qe_train=2801,qe_test=308,qn_train=4000,qn_validation=1000)
    for model, expected in scores.items():
        labels = list(expected['classes'])
        split = 'qe_test' if len(labels) == 3 else 'qn_validation'
        gold = {a['row_id']:labels[int(a['label'])] for a in assignments if a['split'] == split}
        items = [r for r in records if r['model'] == model]
        assert {r['row_id']:r['gold'] for r in items} == gold
        cm = [[0 for _ in labels] for _ in labels]
        for r in items:
            probs = [float(r['p_'+label]) for label in labels]
            assert abs(sum(probs)-1) < 1e-8 and min(probs) >= 0 and max(probs) <= 1
            assert labels[probs.index(max(probs))] == r['prediction']
            cm[labels.index(r['gold'])][labels.index(r['prediction'])] += 1
        assert cm == expected['cm']
        tp = [row[i] for i,row in enumerate(cm)]
        actual = [sum(row) for row in cm]
        counts = [sum(col) for col in zip(*cm)]
        avg = lambda nums:sum(nums)/len(labels)
        precision = avg(tp[i] / max(1,n) for i,n in enumerate(counts))
        recall = avg(tp[i] / n for i,n in enumerate(actual))
        f1 = avg(2*tp[i]/(n+counts[i]) for i,n in enumerate(actual))
        for key, value in dict(accuracy=sum(tp)/len(items),macro_p=precision,
                               macro_r=recall,macro_f1=f1).items():
            assert isclose(value, expected[key], abs_tol=1e-12)
            assert isclose(value, float(compact[model][key]), abs_tol=1e-12)
        print(f'{model:18s} {len(items):4d} rows, Macro-F1 {f1:.4f}')
    logs = sorted(directory.glob('run_*.json'), key=lambda p:int(p.stem[4:]))
    latest = data(logs[-1].name)
    for name, sha in latest['hashes'].items():
        assert sha256((directory/name).read_bytes()).hexdigest() == sha, name
    if len(logs) > 1:
        assert latest['hashes'] == data(logs[-2].name)['hashes']
        print('Two latest runs match.')
    print('All 4,540 records agree with the evaluation tables.')


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    verify_results(base)
    if (base/'results'/'run_1.json').is_file():
        verify_results(base/'results')

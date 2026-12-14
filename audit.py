import csv
import json
from pathlib import Path

data = Path(__file__).resolve().parent / 'data'
with (data / 'episodes.csv').open() as f:
    expected = {(r['arm'], int(r['seed']), r['question']): bool(int(r['passed']))
                for r in csv.DictReader(f) if r['split'] == 'test' and int(r['seed']) in (73000, 83000, 93000)}
seen = set()
survivors = {}
for line in (data / 'audit.jsonl').read_text().splitlines():
    r = json.loads(line)
    key = (r['arm'], r['seed'], r['task'])
    assert key not in seen and (r['original'] == 'pass') == expected[key]
    seen.add(key)
    passed = expected[key] and r['worlds'] == dict.fromkeys('ABC', 'pass')
    assert passed == r['passed']
    survivors[r['arm']] = survivors.get(r['arm'], 0) + int(passed)
assert seen == set(expected) and len(expected) == 252
for arm in ('full', 'oec_matched', 'mixed'):
    original = sum(passed for key, passed in expected.items() if key[0] == arm)
    print(f'{arm}: {survivors[arm]}/{original} original passes survived')

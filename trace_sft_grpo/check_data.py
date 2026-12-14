"""Inspect official CSV structure without computing answers from expressions."""
import hashlib
import json
from collections import Counter
from common import ROOT, read_rows


def main():
    splits, report = {}, {}
    for name, count in [('train', 1800), ('validation', 300), ('test', 600)]:
        path = ROOT / 'data' / f'{name}.csv'
        rows = read_rows(path)
        fields = {'id', 'expression', 'difficulty'} | ({'answer'} if name != 'test' else set())
        assert set(rows[0]) == fields, (name, set(rows[0]))
        assert len(rows) == count, (name, len(rows))
        counts = Counter(r['difficulty'] for r in rows)
        assert counts == dict.fromkeys(['easy', 'medium', 'hard'], count // 3), counts
        assert all(r['expression'].strip() for r in rows)
        if name != 'test':
            for row in rows:
                int(row['answer'])
        splits[name] = rows
        report[name] = dict(rows=len(rows), difficulty=dict(counts),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    template_path = ROOT / 'data/sample_submission.csv'
    template = read_rows(template_path)
    assert set(template[0]) == {'id', 'answer'}
    assert [r['id'] for r in template] == [r['id'] for r in splits['test']]
    report['sample_submission'] = dict(rows=len(template),
        sha256=hashlib.sha256(template_path.read_bytes()).hexdigest())
    all_ids = [r['id'] for rows in splits.values() for r in rows]
    assert len(set(all_ids)) == len(all_ids)
    report['shared_expression_counts'] = {}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        report['shared_expression_counts'][f'{a}/{b}'] = len(
            {r['expression'] for r in splits[a]} & {r['expression'] for r in splits[b]})
    out = ROOT / 'results/data_check.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

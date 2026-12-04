"""Validate review completeness; never treats AI drafts as approved benchmark labels."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

LABELS = {'none','against','favor'}


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_review(row, strict, pair=False):
    review = row['review']
    assert review['status'] in {'pending','approved','rejected'}
    if strict:
        assert review['status'] != 'pending', 'Pending records must be reviewed before freezing'
    if review['status'] != 'pending':
        assert review['reviewer'].strip() and review['note'].strip(), 'Record reviewer and rationale'
    if review['status'] == 'approved':
        if pair:
            assert review['left_label'] in LABELS and review['right_label'] in LABELS
        else:
            assert review['label'] in LABELS
    return review['status'] == 'approved'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-ready',action='store_true')
    parser.add_argument('--export-ready',type=Path)
    args = parser.parse_args()
    if args.export_ready and not args.require_ready:
        parser.error('--export-ready requires --require-ready')
    folder = Path(__file__).parent
    ood = read_jsonl(folder/'ood_synthetic_draft.jsonl')
    paraphrases = read_jsonl(folder/'paraphrase_review_template.jsonl')
    pairs = read_jsonl(folder/'minimal_pairs_draft.jsonl')
    manifest = json.loads((folder/'paraphrase_source_manifest.json').read_text(encoding='utf-8'))
    source = {r['original_sample_id']:r for r in manifest['records']}
    ready = {'ood':[],'paraphrase':[],'minimal_pairs':[]}
    for row in ood:
        assert row['text'].strip() and row['draft_label'] in LABELS
        assert row['source_type'] in {'synthetic_authored','natural_external'}
        assert row['source'].strip()
        if check_review(row,args.require_ready):
            ready['ood'].append(dict(row,label=row['review']['label']))
    for row in paraphrases:
        original = source[row['original_sample_id']]
        assert all(row[k] == original[k] for k in ['original_text','original_label'])
        if check_review(row,args.require_ready):
            assert row['paraphrased_text'].strip() and row['paraphrased_text'] != row['original_text']
            assert row['method'] != 'not_generated' and row['generator_version'].strip()
            assert row['meaning_preserved'] is True and row['target_preserved'] is True
            assert row['negation_preserved'] is True
            assert row['review']['label'] == row['original_label'], 'Reject meaning/label-changing rewrites'
            ready['paraphrase'].append(dict(row,label=row['review']['label']))
    for row in pairs:
        assert row['left_text'].strip() and row['right_text'].strip()
        assert row['expected_relation'] in {'same','flip'}
        if check_review(row,args.require_ready,pair=True):
            same = row['review']['left_label'] == row['review']['right_label']
            assert same == (row['expected_relation']=='same')
            ready['minimal_pairs'].append(row)
    for name,rows in [('ood',ood),('paraphrase',paraphrases),('minimal_pairs',pairs)]:
        key='pair_id' if name=='minimal_pairs' else 'item_id'
        assert len({r[key] for r in rows})==len(rows)
        print(name,'total',len(rows),'review',dict(collections.Counter(r['review']['status'] for r in rows)))
    if args.require_ready:
        for name in ['ood','paraphrase']:
            counts=collections.Counter(r['label'] for r in ready[name])
            assert all(counts[label]>=3 for label in LABELS), f'{name} needs at least 3 reviewed cases per class'
        assert len(ready['minimal_pairs'])>=4
        assert {r['expected_relation'] for r in ready['minimal_pairs']}=={'same','flip'}
    if args.export_ready:
        if args.export_ready.exists():
            parser.error('Choose a new export path; preserve earlier frozen sets')
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.jsonl')}
        payload={'reviewed_data':ready,'source_hashes':hashes,
                 'limitations':'Synthetic OOD is not natural OOD; selected dev paraphrases are exploratory; manual fields are not automatic proof of semantic equivalence.'}
        args.export_ready.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Frozen reviewed export:',args.export_ready)
    elif not args.require_ready:
        print('Draft validation only. These files are NOT approved evaluation data.')


if __name__=='__main__':
    main()

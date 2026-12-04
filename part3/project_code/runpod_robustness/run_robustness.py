"""Frozen reviewed diagnostics using existing adapters; no training or selection."""
import argparse
import gc
import hashlib
import json
import os
import statistics
from pathlib import Path

os.environ['USE_HUB_KERNELS'] = 'NO'
from training_core import choose_examples, load_model, metrics, score_records, write_json

ROOT = Path(__file__).resolve().parent
LABELS = ['none', 'against', 'favor']


def build_records(frozen, protocol):
    groups = frozen['reviewed_data']
    records = []
    for row in groups['ood']:
        records.append(dict(sample_id=row['item_id'], text=row['text'],
                            label=LABELS.index(row['label']), group='synthetic_ood'))
    dev = {r['sample_id']: r for r in protocol['dev']}
    for row in groups['paraphrase']:
        original = dev[row['original_sample_id']]
        assert original['text'] == row['original_text']
        assert original['label'] == LABELS.index(row['label'])
        for side, text in [('original', row['original_text']), ('rewrite', row['paraphrased_text'])]:
            records.append(dict(sample_id=row['item_id'] + ':' + side, text=text,
                                label=original['label'], group='paraphrase_' + side,
                                pair_id=row['item_id'], original_sample_id=row['original_sample_id']))
    for row in groups['minimal_pairs']:
        for side in ['left', 'right']:
            records.append(dict(sample_id=row['pair_id'] + ':' + side, text=row[side + '_text'],
                                label=LABELS.index(row['review'][side + '_label']),
                                group='minimal_' + side, pair_id=row['pair_id'],
                                expected_relation=row['expected_relation'], category=row['category']))
    assert len({r['sample_id'] for r in records}) == len(records)
    assert len(records) == 90, 'Frozen v1 is 18 OOD + 28x2 paraphrases + 8x2 pairs'
    return records


def paired_summary(rows):
    subsets = {name: [r for r in rows if r['group'] == name]
               for name in ['synthetic_ood', 'paraphrase_original', 'paraphrase_rewrite', 'minimal_left', 'minimal_right']}
    summary = {k: metrics(v) for k, v in subsets.items()}
    originals = {r['pair_id']: r for r in subsets['paraphrase_original']}
    rewrites = {r['pair_id']: r for r in subsets['paraphrase_rewrite']}
    assert originals.keys() == rewrites.keys()
    n = len(originals)
    initially_correct = sum(r['predicted_label'] == r['label'] for r in originals.values())
    damaged = sum(a['predicted_label'] == a['label'] and rewrites[k]['predicted_label'] != a['label']
                  for k, a in originals.items())
    summary['paraphrase_change'] = {
        'n_pairs': n,
        'macro_f1_rewrite_minus_original': summary['paraphrase_rewrite']['macro_f1'] - summary['paraphrase_original']['macro_f1'],
        'prediction_consistency': sum(a['predicted_label'] == rewrites[k]['predicted_label'] for k, a in originals.items()) / n,
        'correct_to_wrong_count': damaged,
        'correct_to_wrong_fraction_all_pairs': damaged / n,
        'originally_correct_count': initially_correct,
        'correct_to_wrong_fraction_originally_correct': damaged / initially_correct if initially_correct else None}
    left = {r['pair_id']: r for r in subsets['minimal_left']}
    right = {r['pair_id']: r for r in subsets['minimal_right']}
    pair_rows = []
    for key, a in left.items():
        b = right[key]
        pair_rows.append({'pair_id': key, 'category': a['category'], 'expected_relation': a['expected_relation'],
                          'both_correct': a['predicted_label'] == a['label'] and b['predicted_label'] == b['label'],
                          'relation_correct': (a['predicted_label'] == b['predicted_label']) == (a['expected_relation'] == 'same')})
    summary['minimal_pairs'] = {'n_pairs': len(pair_rows),
        'both_correct_rate': statistics.mean(r['both_correct'] for r in pair_rows),
        'relation_correct_rate': statistics.mean(r['relation_correct'] for r in pair_rows), 'pairs': pair_rows}
    return summary


def verify_files():
    manifest = json.loads((ROOT / 'file_hashes.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    frozen = json.loads((ROOT / 'reviewed_set_v1.json').read_text())
    for name, digest in frozen['source_hashes'].items():
        assert hashlib.sha256((ROOT / 'reviewed_sources' / name).read_bytes()).hexdigest() == digest
    return protocol, frozen, build_records(frozen, protocol)


def report(results, output):
    lines = ['# Frozen reviewed robustness diagnostics', '',
        '| System | Synthetic OOD F1 | Original F1 | Rewrite F1 | Prediction consistency | Both-correct pairs |',
        '|---|---:|---:|---:|---:|---:|']
    for name, r in results.items():
        lines.append(f"| {name} | {r['synthetic_ood']['macro_f1']:.3f} | {r['paraphrase_original']['macro_f1']:.3f} | {r['paraphrase_rewrite']['macro_f1']:.3f} | {r['paraphrase_change']['prediction_consistency']:.3f} | {r['minimal_pairs']['both_correct_rate']:.3f} |")
    lines += ['', 'Synthetic OOD: 18 authored examples, not natural out-of-domain evidence.',
              'Paraphrases: 28 approved rewrites of previously inspected dev examples; 2 rejected before inference.',
              'Minimal pairs: 8 manually reviewed pairs; relation accuracy alone can hide two wrong predictions.',
              'Three LoRA runs share the same data. Seed SD measures training variability, not generalization.',
              'No threshold, instruction, weights, epoch or example selection is optimized on these diagnostics.',
              'Project 1/2 robustness inference and matched outer-fold comparison remain separate work.']
    seeds = [r for name, r in results.items() if name.startswith('lora_rank8_')]
    if len(seeds) == 3:
        lines += ['', '## Rank8 ordinary-loss seed summary']
        for group in ['synthetic_ood', 'paraphrase_original', 'paraphrase_rewrite']:
            values = [r[group]['macro_f1'] for r in seeds]
            lines.append(f"{group}: Macro-F1 {statistics.mean(values):.4f}, seed sample SD {statistics.stdev(values):.4f}.")
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    protocol, frozen, records = verify_files()
    if args.validate_only:
        print('Validated hashes, frozen labels, dev linkage, 90 inputs and three rank8 adapters.')
        return
    if args.output is None:
        parser.error('--output is required')
    if args.output.exists():
        parser.error('Choose a new output directory; do not overwrite previous results')
    import torch
    import transformers
    import peft
    from peft import PeftModel
    if not torch.cuda.is_available():
        raise RuntimeError('Use a CUDA GPU; this script does not train.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True)
    write_json(args.output / 'environment.json', {'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
        'USE_HUB_KERNELS': os.environ['USE_HUB_KERNELS'], 'dtype': 'float32', 'tf32': False,
        'training_performed': False, 'model': protocol['model']})
    write_json(args.output / 'reviewed_set_v1.json', frozen)
    tokenizer, base, tokens = load_model(protocol)
    results = {}

    def evaluate(name, model, examples=()):
        predictions, timing = score_records(model, tokenizer, tokens, records, protocol,
                                            args.output / (name + '_predictions.json'), examples)
        results[name] = paired_summary(predictions)
        results[name]['inference_seconds'] = timing['inference_seconds']
        write_json(args.output / 'summary.json', results)
        report(results, args.output)

    evaluate('zero_shot', base)
    examples = choose_examples(protocol['fit'], 1, 0)
    write_json(args.output / 'few_shot_examples.json', examples)
    evaluate('one_shot_seed0', base, examples)
    model = None
    for seed in [0, 3, 5]:
        path = ROOT / 'adapters' / f'rank8_seed{seed}'
        spec = json.loads((path / 'adapter_config.json').read_text())
        assert spec['r'] == 8 and spec['lora_alpha'] == 16
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=f'seed{seed}', is_trainable=False)
        else:
            model.load_adapter(path, adapter_name=f'seed{seed}', is_trainable=False)
        model.set_adapter(f'seed{seed}')
        model.requires_grad_(False)
        assert not any(p.requires_grad for p in model.parameters()), 'Inference adapters must be frozen'
        evaluate(f'lora_rank8_seed{seed}', model)
    print((args.output / 'report.md').read_text(), flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

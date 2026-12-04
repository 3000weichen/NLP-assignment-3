"""Frozen FP32 Qwen scale comparison on a single CUDA GPU."""
import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def validate(protocol):
    assert protocol['labels'] == ['none', 'against', 'favor']
    assert protocol['candidate_letters'] == ['A', 'B', 'C']
    assert len(protocol['models']) == 2
    assert all(len(model['revision']) == 40 for model in protocol['models'])
    items = protocol['items']
    assert len(items) == 83
    assert len({item['sample_id'] for item in items}) == 83
    assert sum(item['subset'] == 'dev' for item in items) == 74
    assert sum(item['subset'] == 'synthetic' for item in items) == 9
    assert all(item['label'] in range(3) for item in items)
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    assert digest == protocol['data_sha256']


def evaluate(rows, labels):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    gold = [r['label'] for r in rows]
    pred = [r['predicted_label'] for r in rows]
    return {'n': len(rows), 'accuracy': accuracy_score(gold, pred),
            'macro_f1': f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
            'stance_f1': f1_score(gold, pred, labels=[1, 2], average='macro', zero_division=0),
            'class_report': classification_report(gold, pred, labels=[0, 1, 2],
                                                 target_names=labels, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
            'inference_seconds': sum(row['seconds'] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    protocol = json.loads((folder / 'frozen_inputs.json').read_text(encoding='utf-8'))
    validate(protocol)
    if args.validate_only:
        print('Protocol validated: 9 synthetic + 74 dev, two pinned models, data hash verified.')
        return
    if args.output is None:
        parser.error('--output is required for inference')
    if args.output.exists():
        parser.error('Choose a new output directory; previous runs are never overwritten')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use a GPU-enabled RunPod image.')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True)
    write_json(args.output / 'protocol.json', protocol)
    environment = {'python': platform.python_version(), 'torch': torch.__version__,
                   'transformers': transformers.__version__, 'cuda_runtime': torch.version.cuda,
                   'gpu': torch.cuda.get_device_name(0), 'dtype': 'float32', 'tf32': False,
                   'method': 'raw next-token A/B/C scores; no calibration or generation penalties',
                   'cache_reuse': False}
    write_json(args.output / 'environment.json', environment)
    print(json.dumps(environment, indent=2), flush=True)
    summary = {}
    for spec in protocol['models']:
        key = spec['key']
        print('Loading', spec['id'], spec['revision'], flush=True)
        tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'])
        model = AutoModelForCausalLM.from_pretrained(spec['id'], revision=spec['revision'],
                                                    dtype=torch.float32).to('cuda').eval()
        tokens = [tokenizer.encode(c, add_special_tokens=False) for c in protocol['candidate_letters']]
        assert all(len(ids) == 1 for ids in tokens)
        assert len({ids[0] for ids in tokens}) == 3
        token_ids = torch.tensor([ids[0] for ids in tokens], device='cuda')
        write_json(args.output / f'{key}_model.json',
                   {'id': spec['id'], 'revision': spec['revision'],
                    'parameters': sum(p.numel() for p in model.parameters()),
                    'dtype': str(next(model.parameters()).dtype),
                    'chat_template': tokenizer.chat_template, 'candidate_token_ids': token_ids.tolist()})
        torch.cuda.reset_peak_memory_stats()
        rows = []
        for index, item in enumerate(protocol['items']):
            messages = [{'role': 'system', 'content': protocol['instruction']},
                        {'role': 'user', 'content': 'Tweet: ' + item['text']}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda')
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
                scores = logits.index_select(0, token_ids).float()
                values = scores.cpu().tolist()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            predicted = max(range(3), key=lambda i: values[i])
            rows.append({**item, 'scores': values, 'predicted_label': predicted,
                         'seconds': seconds, 'model_key': key})
            write_json(args.output / f'{key}_predictions.json', rows)
            print(f'{key}: {index + 1}/{len(protocol["items"])} {item["subset"]}', flush=True)
        summary[key] = {subset: evaluate([r for r in rows if r['subset'] == subset], protocol['labels'])
                        for subset in ['synthetic', 'dev']}
        summary[key]['peak_allocated_gpu_gib'] = torch.cuda.max_memory_allocated() / 2**30
        write_json(args.output / 'summary.json', summary)
        del model, tokenizer, inputs, logits, scores, token_ids
        gc.collect()
        torch.cuda.empty_cache()
    print('MODEL        DEV ACCURACY  DEV MACRO-F1  FAVOR RECALL', flush=True)
    for key, result in summary.items():
        dev = result['dev']
        print(f'{key:12s} {dev["accuracy"]:.4f}        {dev["macro_f1"]:.4f}        '
              f'{dev["class_report"]["favor"]["recall"]:.4f}', flush=True)


if __name__ == '__main__':
    main()

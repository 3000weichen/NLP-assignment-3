"""Fit-only score-offset calibration of the pinned 1.5B model."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def validate(inputs):
    assert inputs['labels'] == ['none', 'against', 'favor']
    assert inputs['model']['id'] == 'Qwen/Qwen2.5-1.5B-Instruct'
    assert len(inputs['model']['revision']) == 40
    cal, dev = inputs['calibration'], inputs['dev']
    assert len(cal) == 59 and len(dev) == 74
    assert len({r['sample_id'] for r in cal}) == 59
    assert len({r['sample_id'] for r in dev}) == 74
    assert not {r['sample_id'] for r in cal} & {r['sample_id'] for r in dev}
    for subset in ['calibration', 'dev']:
        digest = hashlib.sha256(json.dumps(inputs[subset], sort_keys=True).encode()).hexdigest()
        assert digest == inputs[f'{subset}_sha256']
    assert inputs['grid'] == {'none': 0, 'against': [-6, 6, 0.5], 'favor': [-6, 6, 0.5]}


def select_bias(scores, labels):
    import numpy as np
    from sklearn.metrics import f1_score
    candidates = [(a, b) for a in np.arange(-6, 6.01, 0.5) for b in np.arange(-6, 6.01, 0.5)]
    candidates.sort(key=lambda pair: (pair[0]**2 + pair[1]**2, pair))
    best, best_score = None, -1.0
    for against, favor in candidates:
        bias = np.array([0.0, against, favor])
        predictions = (scores + bias).argmax(1)
        score = f1_score(labels, predictions, labels=[0, 1, 2], average='macro', zero_division=0)
        if score > best_score + 1e-12:
            best, best_score = bias, score
    return best, best_score


def evaluate(gold, pred):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    return {'n': len(gold), 'accuracy': accuracy_score(gold, pred),
            'macro_f1': f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
            'stance_f1': f1_score(gold, pred, labels=[1, 2], average='macro', zero_division=0),
            'class_report': classification_report(gold, pred, labels=[0, 1, 2],
                                                 target_names=['none', 'against', 'favor'],
                                                 output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    inputs = json.loads((Path(__file__).parent / 'calibration_inputs.json').read_text(encoding='utf-8'))
    validate(inputs)
    if args.validate_only:
        print('Validated fixed 59 fit-only calibration items, 74 saved dev predictions, hashes and grid.')
        return
    if args.output is None:
        parser.error('--output is required')
    if args.output.exists():
        parser.error('Choose a new output directory; old experiments are preserved')
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Use a CUDA-enabled RunPod instance.')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True)
    write_json(args.output / 'inputs.json', inputs)
    environment = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                   'transformers': transformers.__version__, 'dtype': 'float32', 'tf32': False,
                   'dev_scores_reused_from': '20261204_102240', 'dev_environment': inputs['dev_environment']}
    write_json(args.output / 'environment.json', environment)
    spec = inputs['model']
    tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'])
    model = AutoModelForCausalLM.from_pretrained(spec['id'], revision=spec['revision'],
                                                dtype=torch.float32).to('cuda').eval()
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == 3
    token_ids = torch.tensor([t[0] for t in tokens], device='cuda')
    write_json(args.output / 'model.json', {'id': spec['id'], 'revision': spec['revision'],
               'chat_template': tokenizer.chat_template, 'candidate_token_ids': token_ids.tolist()})
    rows = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for i, record in enumerate(inputs['calibration']):
        messages = [{'role': 'system', 'content': inputs['instruction']},
                    {'role': 'user', 'content': 'Tweet: ' + record['text']}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1]
            scores = logits.index_select(0, token_ids).float().cpu().tolist()
        rows.append({**record, 'scores': scores})
        write_json(args.output / 'calibration_scores.json', rows)
        print(f'Calibration {i+1}/59', flush=True)
    torch.cuda.synchronize()
    environment['calibration_seconds'] = time.perf_counter() - started
    environment['peak_allocated_gpu_gib'] = torch.cuda.max_memory_allocated() / 2**30
    write_json(args.output / 'environment.json', environment)
    scores = np.array([r['scores'] for r in rows])
    gold = np.array([r['label'] for r in rows])
    bias, score = select_bias(scores, gold)
    write_json(args.output / 'frozen_bias.json', {'bias': dict(zip(inputs['labels'], bias.tolist())),
               'calibration_macro_f1': score, 'selected_before_dev_evaluation': True,
               'selection': inputs['selection']})
    summary = {'bias': dict(zip(inputs['labels'], bias.tolist())), 'calibration': {
        'uncalibrated': evaluate(gold, scores.argmax(1)),
        'calibrated': evaluate(gold, (scores + bias).argmax(1))}}
    dev = inputs['dev']
    dev_scores = np.array([r['scores'] for r in dev])
    dev_gold = np.array([r['label'] for r in dev])
    dev_predictions = (dev_scores + bias).argmax(1)
    summary['dev'] = {'uncalibrated': evaluate(dev_gold, dev_scores.argmax(1)),
                      'calibrated': evaluate(dev_gold, dev_predictions)}
    write_json(args.output / 'dev_predictions.json', [dict(r, calibrated_label=int(pred))
                                                     for r, pred in zip(dev, dev_predictions)])
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

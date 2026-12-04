"""Fit class-score offsets on a fit-only calibration split, evaluate frozen offsets on dev."""
import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer
from pilot import LABELS, prepare, read_rows


def select_bias(scores, labels):
    candidates = [(a, b) for a in np.arange(-6, 6.01, 0.5) for b in np.arange(-6, 6.01, 0.5)]
    candidates.sort(key=lambda pair: (pair[0]**2 + pair[1]**2, pair))
    best_f1 = -1.0
    best = None
    for against, favor in candidates:
        bias = np.array([0.0, against, favor])
        predictions = (scores + bias).argmax(axis=1)
        score = f1_score(labels, predictions, labels=[0, 1, 2], average='macro', zero_division=0)
        if score > best_f1 + 1e-12:
            best_f1 = score
            best = bias
    return best, best_f1


def metrics(labels, predictions):
    return {'n': len(labels), 'accuracy': accuracy_score(labels, predictions),
            'macro_f1': f1_score(labels, predictions, labels=[0, 1, 2], average='macro', zero_division=0),
            'stance_f1': f1_score(labels, predictions, labels=[1, 2], average='macro', zero_division=0),
            'class_report': classification_report(labels, predictions, labels=[0, 1, 2],
                                                 target_names=LABELS, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
            'prediction_counts': dict(collections.Counter(LABELS[int(i)] for i in predictions))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing calibration experiment')
    root = Path(__file__).resolve().parents[2]
    baseline = root/'part2/project_code/results/weighted_20261120_180229/pooling_finetuned'
    data = {}
    for path in baseline.glob('seed-0_fold-*/predictions.csv'):
        for row in read_rows(path):
            data[row['sample_id']] = {'sample_id':row['sample_id'], 'text':row['text'], 'label':int(row['gold'])}
    split = read_rows(baseline/'seed-0_fold-0/split_ids.csv')
    fit = [data[r['sample_id']] for r in split if r['subset']=='fit']
    unused, calibration = train_test_split(fit, test_size=0.2, random_state=42,
                                         stratify=[r['label'] for r in fit])
    dev, _ = prepare(root, 0, 0, 0, 0, 'choice', 'dev', 'original')
    cal_ids = {r['sample_id'] for r in calibration}
    dev_ids = {r['sample_id'] for r in dev}
    assert cal_ids.isdisjoint(dev_ids)
    assert cal_ids.isdisjoint({r['sample_id'] for r in unused})
    args.output.mkdir(parents=True)
    instruction = dev[0]['messages'][0]['content']
    settings = {'model':'Qwen/Qwen2.5-0.5B-Instruct','split_seed':0,'fold':0,
                'calibration_split_seed':42,'calibration_fraction_of_fit':0.2,
                'calibration_ids':sorted(cal_ids),'dev_ids':sorted(dev_ids),
                'unused_fit_ids':[r['sample_id'] for r in unused],
                'score':'raw next-token A/B/C logits; A=none B=against C=favor',
                'bias_grid':{'none':0,'against':[-6,6,0.5],'favor':[-6,6,0.5]},
                'selection':'calibration macro-F1, ties smallest squared bias norm then lexicographic',
                'dev_role':'evaluation only, not selection','instruction':instruction,
                'training':'no model parameters updated; supervised calibration, not pure zero-shot',
                'limitations':'single small calibration split and previously inspected dev; exploratory'}
    (args.output/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(settings['model'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(settings['model'],local_files_only=True).eval()
    candidate_ids=[tokenizer.encode(c,add_special_tokens=False) for c in 'ABC']
    assert all(len(ids)==1 for ids in candidate_ids)
    assert len({ids[0] for ids in candidate_ids})==3
    records=[];started=time.perf_counter()
    for subset, samples in [('calibration',calibration),('dev',dev)]:
        for index, record in enumerate(samples):
            messages=[{'role':'system','content':instruction},{'role':'user','content':'Tweet: '+record['text']}]
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
            with torch.inference_mode():
                logits=model(**inputs,logits_to_keep=1).logits[0,-1]
                scores=logits[[ids[0] for ids in candidate_ids]].float().tolist()
            records.append({'subset':subset,'sample_id':record['sample_id'],'text':record['text'],
                            'label':record['label'],'scores':scores})
            (args.output/'scores.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
            print(f'{subset} {index+1}/{len(samples)}',flush=True)
        if subset=='calibration':
            cal_scores=np.array([r['scores'] for r in records])
            cal_labels=np.array([r['label'] for r in records])
            bias,selected_f1=select_bias(cal_scores,cal_labels)
            frozen={'bias':dict(zip(LABELS,bias.tolist())), 'calibration_macro_f1':selected_f1,
                    'selected_before_dev_scoring':True}
            (args.output/'frozen_bias.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
            print('Frozen bias:',frozen,flush=True)
    summary={'bias':dict(zip(LABELS,bias.tolist())),'seconds':time.perf_counter()-started}
    for subset in ['calibration','dev']:
        rows=[r for r in records if r['subset']==subset]
        scores=np.array([r['scores'] for r in rows]);labels=np.array([r['label'] for r in rows])
        summary[subset]={'uncalibrated':metrics(labels,scores.argmax(1)),
                         'calibrated':metrics(labels,(scores+bias).argmax(1))}
    majority=int(collections.Counter(cal_labels.tolist()).most_common(1)[0][0])
    dev_labels=np.array([r['label'] for r in records if r['subset']=='dev'])
    summary['dev_majority_reference']=metrics(dev_labels,np.full(len(dev_labels),majority))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

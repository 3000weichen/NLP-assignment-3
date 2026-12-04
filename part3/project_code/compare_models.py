"""Frozen zero-shot cross-family comparison; no bias calibration or training."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from pilot import LABELS, prepare
from calibrate_scores import metrics
from check_synthetic import CASES

MODELS = [('qwen','Qwen/Qwen2.5-0.5B-Instruct'),
          ('smollm2','HuggingFaceTB/SmolLM2-360M-Instruct')]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-set',choices=['small','scale'],default='small')
    parser.add_argument('--synthetic-only',action='store_true')
    parser.add_argument('--allow-download',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    models = MODELS if args.model_set == 'small' else [
        ('qwen','Qwen/Qwen2.5-0.5B-Instruct'),
        ('qwen15','Qwen/Qwen2.5-1.5B-Instruct')]
    if args.model_set == 'scale':
        import psutil
        available = psutil.virtual_memory().available / 2**30
        if available < 8:
            raise RuntimeError(f'Only {available:.2f} GiB RAM available; free about 8 GiB before FP32 1.5B inference.')
    if args.output.exists() and not args.resume: raise FileExistsError('Use --resume only for an interrupted identical experiment')
    root=Path(__file__).resolve().parents[2]
    dev,_=prepare(root,0,0,0,0,'choice','dev','original')
    instruction=dev[0]['messages'][0]['content']
    synthetic=[{'sample_id':f'synthetic:{i}','text':text,'label':LABELS.index(gold)}
               for i,(_,text,gold) in enumerate(CASES)]
    items=[dict(r,subset=subset) for subset,rows in [('synthetic',synthetic),('dev',dev)] for r in rows]
    items=[{k:r[k] for k in ['sample_id','text','label','subset']} for r in items]
    if args.synthetic_only:
        items=[r for r in items if r['subset']=='synthetic']
    args.output.mkdir(parents=True,exist_ok=args.resume)
    content_hash=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
    settings={'models':models,'instruction':instruction,'label_mapping':dict(zip('ABC',LABELS)),
              'method':'raw next-token A/B/C logits, no calibration and no repetition penalty',
              'demonstrations':0,'device':'cpu','torch_threads':4,'data_sha256':content_hash,
              'torch_version':torch.__version__,'transformers_version':transformers.__version__,
              'evaluation':'same 9 authored sanity-check cases and 74 previously inspected dev records',
              'limitations':'Exploratory; family, tokenizer, training data and model size differ. Native chat templates differ.',
              'cache_policy':'Reuse Qwen dev logits only if instruction, IDs, texts and labels exactly match saved uncalibrated scores'}
    if args.resume:
        previous=json.loads((args.output/'settings.json').read_text())
        assert previous['data_sha256']==content_hash and previous['instruction']==instruction
        assert previous['models']==[list(pair) for pair in models]
    (args.output/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    (args.output/'dataset.json').write_text(json.dumps(items,indent=2),encoding='utf-8')
    cached={}
    old=root/'part3/project_code/results/fit-calibration-v1'
    old_settings=json.loads((old/'settings.json').read_text())
    if old_settings['instruction']==instruction:
        cached={r['sample_id']:r for r in json.loads((old/'scores.json').read_text()) if r['subset']=='dev'}
    torch.set_num_threads(4)
    all_results=json.loads((args.output/'predictions.json').read_text()) if args.resume and (args.output/'predictions.json').exists() else []
    summary=json.loads((args.output/'summary.json').read_text()) if args.resume and (args.output/'summary.json').exists() else {}
    for key,model_id in models:
        if key in summary:
            completed=[r for r in all_results if r['model_key']==key]
            assert len(completed)==len(items)
            print('Reusing completed model:',model_id,flush=True)
            continue
        assert not any(r['model_key']==key for r in all_results), 'Partial model predictions require a fresh output directory'
        print('Loading',model_id,flush=True)
        tokenizer=AutoTokenizer.from_pretrained(model_id,local_files_only=not args.allow_download)
        model=AutoModelForCausalLM.from_pretrained(model_id,local_files_only=not args.allow_download).eval()
        tokens=[tokenizer.encode(c,add_special_tokens=False) for c in 'ABC']
        assert all(len(t)==1 for t in tokens) and len({t[0] for t in tokens})==3
        metadata={'model':model_id,'parameters':sum(p.numel() for p in model.parameters()),
                  'revision':getattr(model.config,'_commit_hash',None),
                  'chat_template':tokenizer.chat_template,'candidate_token_ids':[t[0] for t in tokens]}
        (args.output/f'{key}_model.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        rows=[]
        for index,item in enumerate(items):
            cached_row=cached.get(item['sample_id']) if key=='qwen' and item['subset']=='dev' else None
            if cached_row is not None:
                assert cached_row['text']==item['text'] and cached_row['label']==item['label']
                scores=cached_row['scores'];seconds=None;source='cached fit-calibration-v1 uncalibrated logits'
            else:
                messages=[{'role':'system','content':instruction},{'role':'user','content':'Tweet: '+item['text']}]
                prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
                started=time.perf_counter()
                with torch.inference_mode():
                    logits=model(**inputs,logits_to_keep=1).logits[0,-1]
                    scores=logits[[t[0] for t in tokens]].float().tolist()
                seconds=time.perf_counter()-started;source='fresh inference'
            pred=int(np.argmax(scores))
            row={**item,'model_key':key,'scores':scores,'predicted_label':pred,'seconds':seconds,'source':source}
            rows.append(row);all_results.append(row)
            (args.output/'predictions.json').write_text(json.dumps(all_results,indent=2),encoding='utf-8')
            print(f'{key} {index+1}/{len(items)} {item["subset"]} {source}',flush=True)
        summary[key]={}
        for subset in (['synthetic'] if args.synthetic_only else ['synthetic','dev']):
            subset_rows=[r for r in rows if r['subset']==subset]
            result=metrics([r['label'] for r in subset_rows],[r['predicted_label'] for r in subset_rows])
            fresh=[r['seconds'] for r in subset_rows if r['seconds'] is not None]
            result.update(fresh_inference_count=len(fresh),fresh_inference_seconds=sum(fresh),
                          cached_inference_count=len(subset_rows)-len(fresh))
            summary[key][subset]=result
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        del model,tokenizer;gc.collect()
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

"""Matched five-fold exploratory comparison; no official test access."""
import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault('USE_HUB_KERNELS','NO')
from training_core import write_json, choose_examples, load_model, score_records, train_one, metrics, self_test


def validate(protocol):
    folds=protocol['folds']
    assert len(folds)==5
    assert protocol['lora']['ranks']==[8] and protocol['lora']['losses']==['ordinary']
    assert protocol['lora']['epochs']==3
    assert protocol['few_shot_seeds']==[0,3,5]
    assert protocol['lora_training_seeds']==[0,3,5]
    assert protocol['few_shot_per_class']==1
    assert hashlib.sha256(json.dumps(folds,sort_keys=True).encode()).hexdigest()==protocol['data_sha256']
    all_outer=[]
    reference=None
    for fold in folds:
        groups=[{r['sample_id'] for r in fold[k]} for k in ['fit','dev','outer_eval']]
        assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
        combined=set.union(*groups)
        assert len(combined)==461
        if reference is None:reference=combined
        assert combined==reference
        all_outer.extend(groups[2])
    assert len(all_outer)==len(set(all_outer))==461


def aggregate(rows, baselines):
    groups={}
    for name in sorted({r['system'] for r in rows}):
        selected=[r for r in rows if r['system']==name]
        per_fold=[]
        for fold in range(5):
            values=[r['metrics']['macro_f1'] for r in selected if r['fold']==fold]
            if values:per_fold.append({'fold':fold,'mean_macro_f1_over_repetitions':statistics.mean(values),
                                        'n_repetitions':len(values)})
        values=[r['mean_macro_f1_over_repetitions'] for r in per_fold]
        groups[name]={'completed_folds':len(per_fold),'fold_scores':per_fold,
                     'macro_f1_fold_mean':statistics.mean(values),
                     'macro_f1_fold_sample_sd':statistics.stdev(values) if len(values)>1 else None}
    p1=[float(r['macro_f1']) for r in baselines['project1_bow_mlp1']]
    p2=[]
    for row in baselines['project2_weighted_pooling']:
        items=[{'label':g,'predicted_label':p} for g,p in zip(row['gold'],row['predicted'])]
        p2.append(metrics(items)['macro_f1'])
    return {'llm_procedures':groups,'stored_baselines':{
        'project1_bow_mlp1':{'fold_scores':p1,'mean':statistics.mean(p1),'sd':statistics.stdev(p1)},
        'project2_weighted_pooling':{'fold_scores':p2,'mean':statistics.mean(p2),'sd':statistics.stdev(p2)}},
        'limitations':baselines['verification'],
        'aggregation':'Average repetitions within each fold first, then average the five folds. SD is descriptive; overlapping training folds and shared texts are not independent trials.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    folder=Path(__file__).parent
    protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    baselines=json.loads((folder/'baseline_results.json').read_text(encoding='utf-8'))
    validate(protocol)
    if args.validate_only:
        print('Validated five matched partitions, 461 outer records, no official validation/test; P1/P2 partitions verified.')
        return
    if args.self_test:
        self_test()
        return
    if args.output is None:parser.error('--output is required')
    if args.output.exists():parser.error('Use a new output directory; previous results are preserved')
    if os.environ.get('USE_HUB_KERNELS')!='NO':parser.error('USE_HUB_KERNELS must be NO')
    import torch
    import transformers
    import peft
    from peft import PeftModel
    if not torch.cuda.is_available():raise RuntimeError('Run this workload on CUDA.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True)
    write_json(args.output/'protocol.json',protocol)
    write_json(args.output/'baseline_results.json',baselines)
    write_json(args.output/'environment.json',{'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'transformers':transformers.__version__,'peft':peft.__version__,'dtype':'float32','tf32':False,
        'USE_HUB_KERNELS':os.environ['USE_HUB_KERNELS'],'official_test_used':False})
    rows=[]
    tokenizer,model,tokens=load_model(protocol)
    all_items=[r for fold in protocol['folds'] for r in fold['outer_eval']]
    zero_predictions,_=score_records(model,tokenizer,tokens,all_items,protocol,args.output/'zero_all_outer.json')
    zero={r['sample_id']:r for r in zero_predictions}
    for fold in protocol['folds']:
        number=fold['fold']
        target=args.output/f'fold{number}'
        target.mkdir()
        selected=[zero[r['sample_id']] for r in fold['outer_eval']]
        rows.append({'system':'zero_shot','fold':number,'seed':None,'metrics':metrics(selected)})
        for seed in protocol['few_shot_seeds']:
            examples=choose_examples(fold['fit'],protocol['few_shot_per_class'],seed)
            assert not {r['sample_id'] for r in examples}&{r['sample_id'] for r in fold['outer_eval']}
            write_json(target/f'few_seed{seed}_examples.json',examples)
            _,score=score_records(model,tokenizer,tokens,fold['outer_eval'],protocol,
                                  target/f'few_seed{seed}_outer.json',examples)
            rows.append({'system':'few_shot_1_per_class','fold':number,'seed':seed,'metrics':score})
            write_json(args.output/'fold_results.json',rows)
            write_json(args.output/'summary.json',aggregate(rows,baselines))
    del model,tokenizer,tokens
    gc.collect();torch.cuda.empty_cache()
    for fold in protocol['folds']:
        for seed in protocol['lora_training_seeds']:
            config=copy.deepcopy(protocol)
            config['fit']=fold['fit'];config['dev']=fold['dev']
            config['lora']['training_seed']=seed
            run=args.output/f'fold{fold["fold"]}'/f'lora_rank8_seed{seed}'
            run.mkdir()
            final=train_one(config,run,8,False)
            assert final['epoch']==3
            tokenizer,base,tokens=load_model(config)
            model=PeftModel.from_pretrained(base,run/'final_adapter',is_trainable=False).eval()
            _,score=score_records(model,tokenizer,tokens,fold['outer_eval'],config,run/'outer_predictions.json')
            rows.append({'system':'lora_rank8_ordinary','fold':fold['fold'],'seed':seed,
                         'metrics':score,'inner_dev_epoch3':final['dev'],
                         'checkpoint_selection':'fixed epoch3, outer labels not used for training or selection'})
            write_json(args.output/'fold_results.json',rows)
            write_json(args.output/'summary.json',aggregate(rows,baselines))
            del model,base,tokenizer,tokens
            gc.collect();torch.cuda.empty_cache()
    print(json.dumps(aggregate(rows,baselines),indent=2))


if __name__=='__main__':main()

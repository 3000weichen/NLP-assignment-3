"""Training-seed replication with a frozen final epoch and standard PyTorch kernels."""
import argparse
import copy
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault('USE_HUB_KERNELS', 'NO')
from training_core import validate, write_json, self_test, load_model, score_records, train_one


def summarize(results):
    groups = {}
    for rank in [8, 16]:
        rows = [r for r in results.values() if r['rank'] == rank]
        if len(rows) == 3:
            metrics = [r['final']['dev']['macro_f1'] for r in rows]
            accuracy = [r['final']['dev']['accuracy'] for r in rows]
            groups[str(rank)] = {'n_training_seeds': 3, 'macro_f1_mean': statistics.mean(metrics),
                'macro_f1_sample_sd': statistics.stdev(metrics),
                'accuracy_mean': statistics.mean(accuracy),
                'scope': 'Fixed inspected dev; training-seed variability only, not independent samples'}
    if len(groups) == 2:
        paired = []
        for seed in [0, 3, 5]:
            a = results[f'rank8_seed{seed}']['final']['dev']['macro_f1']
            b = results[f'rank16_seed{seed}']['final']['dev']['macro_f1']
            paired.append({'training_seed': seed, 'rank16_minus_rank8_macro_f1': b-a})
        groups['paired_differences'] = paired
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    protocol = json.loads((Path(__file__).parent/'protocol.json').read_text(encoding='utf-8'))
    validate(protocol)
    assert protocol['repeats']['training_seeds'] == [0, 3, 5]
    assert protocol['lora']['epochs'] == 3
    assert protocol['lora']['losses'] == ['ordinary']
    if args.validate_only:
        print('Validated: six ordinary-loss runs, rank8/16 x seeds0/3/5; fixed epoch3, fit294/dev74.')
        return
    if args.self_test:
        self_test()
        return
    if args.output is None:
        parser.error('--output is required')
    if args.output.exists():
        parser.error('Choose a new output directory; previous runs are never overwritten')
    if os.environ.get('USE_HUB_KERNELS') != 'NO':
        parser.error('USE_HUB_KERNELS must be NO for this protocol')
    import gc
    import torch
    import transformers
    import peft
    if not torch.cuda.is_available():
        raise RuntimeError('Run on a CUDA-enabled instance.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True)
    write_json(args.output/'protocol.json',protocol)
    write_json(args.output/'environment.json',{'gpu':torch.cuda.get_device_name(0),
        'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,
        'dtype':'float32','tf32':False,'USE_HUB_KERNELS':os.environ['USE_HUB_KERNELS'],
        'checkpoint_selection':'fixed final epoch3','ordinary_loss_only':True})
    self_test()
    tokenizer, model, tokens = load_model(protocol)
    _, baseline = score_records(model, tokenizer, tokens, protocol['dev'], protocol,
                                 args.output/'standard_kernel_zero_shot_predictions.json')
    write_json(args.output/'standard_kernel_zero_shot_metrics.json',baseline)
    del model,tokenizer,tokens
    gc.collect()
    torch.cuda.empty_cache()
    results = {}
    for rank in [8,16]:
        for seed in [0,3,5]:
            config = copy.deepcopy(protocol)
            config['lora']['training_seed'] = seed
            name = f'rank{rank}_seed{seed}'
            folder = args.output/name
            folder.mkdir()
            final = train_one(config,folder,rank,False)
            assert final['epoch'] == 3
            results[name] = {'rank':rank,'training_seed':seed,'final':final}
            write_json(args.output/'repeat_results.json',results)
            write_json(args.output/'summary.json',summarize(results))
    print(json.dumps(summarize(results),indent=2))


if __name__=='__main__':
    main()

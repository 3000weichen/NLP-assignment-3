"""Evaluate saved Project1/2 fold0 models on the frozen reviewed diagnostics."""
import csv
import gc
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent
NLP = Path(r'D:\OneDrive - UvA\Year 1\NLP\nlp1-student-tutorial2-2026')
P1 = Path(r'D:\OneDrive - UvA\Year 1\NLP\Paratical 1\assignemnt_1\NLP1-proj1\results\atheism_exp01_epoch25')
sys.path.insert(0, str(ROOT / 'runpod_robustness'))
sys.path.insert(0, str(NLP))
from run_robustness import verify_files, paired_summary
from training_core import metrics, write_json


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(4)
    protocol, _, records = verify_files()
    outer_protocol = json.loads((NLP / 'part3/project_code/runpod_outer_comparison/protocol.json').read_text())
    outer = outer_protocol['folds'][0]['outer_eval']
    output = ROOT / 'baseline_robustness_results'
    output.mkdir(exist_ok=True)
    outcomes = {}
    architectures = load_module('p1_architectures', NLP / 'part1/previous_project/architectures.py')
    reps = load_module('p1_reps', NLP / 'part1/previous_project/rep_spaces.py')
    from tokenizers import Tokenizer
    try:
        tokenizer = Tokenizer.from_file(str(P1 / 'tokenizer.json'))
        model = architectures.load(str(P1 / 'bow_mlp1/seed-0/fold-0/model'))
        encoder = reps.BagOfWords(tokenizer)

        def score_p1(items):
            probabilities = architectures.predict_probs([r['text'] for r in items], model, encoder)
            return [dict(row, predicted_label=int(p.argmax()), probabilities=p.tolist()) for row, p in zip(items, probabilities)]

        rows = score_p1(records)
        outer_rows = score_p1(outer)
        outcomes['project1_bow_mlp1'] = paired_summary(rows)
        outcomes['project1_bow_mlp1']['dev'] = metrics(score_p1(protocol['dev']))
        outcomes['project1_bow_mlp1']['outer_fold0'] = metrics(outer_rows)
        stored = list(csv.DictReader((P1 / 'fold_metrics.csv').open(encoding='utf-8-sig')))
        reference = next(r for r in stored if r['system'] == 'bow_mlp1' and int(r['fold']) == 0 and int(r['seed']) == 0)
        assert abs(float(reference['macro_f1']) - metrics(outer_rows)['macro_f1']) < 1e-8
        write_json(output / 'project1_predictions.json', rows)
        write_json(output / 'project1_outer_verification.json', outer_rows)
        print('Project1 inference and stored outer fold Macro-F1 check passed.', flush=True)
        del model
        gc.collect()
    except (OSError, RuntimeError) as error:
        outcomes['project1_unavailable'] = str(error)
        print('Project1 checkpoint unavailable:', error, flush=True)
    write_json(output / 'summary.json', outcomes)

    from part2.clslib import Vocabulary, BasicTokenizer, read_lines_from_file, EmbedAndPoolEncoder, SoftmaxRegressor, collate_sequences
    import nltk
    nltk.data.path.insert(0, str(NLP / 'part2/project_code/resources/nltk_data'))
    vocab = Vocabulary(init=['<pad>', '<unk>'], default='<unk>')
    archive = NLP / 'part2/project_code/resources/glove.2024.wikigiga.50d.zip'
    print('Reconstructing original GloVe vocabulary without allocating its unused vectors.', flush=True)
    for line in read_lines_from_file(str(archive)):
        parts = line.split()
        if len(parts) == 51:
            vocab.add(parts[0].lower())
    vocab.freeze()
    tokenizer = BasicTokenizer(lowercase=True, remove_punct=False, remove_stopwords=False, language='english', vocab=vocab)
    folder = NLP / 'part2/project_code/results/weighted_20261120_180229/pooling_finetuned/seed-0_fold-0'
    state = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    assert state['encoder.embedding.weight'].shape[0] == len(vocab)
    encoder = EmbedAndPoolEncoder(state['encoder.embedding.weight'], average_pool=True, padding_idx=0, freeze_embeddings=True)
    model = SoftmaxRegressor(hidden_size1=50, hidden_size2=50, num_classes=3, encoder=encoder, dropout=0.1)
    model.load_state_dict(state)
    del state
    model.eval()

    def score_p2(items):
        rows = []
        for start in range(0, len(items), 16):
            batch = items[start:start + 16]
            sequences = [tokenizer.ids(row['text']) or [vocab.default_index] for row in batch]
            inputs = collate_sequences(sequences, padding_value=0)
            with torch.inference_mode():
                probabilities = model(inputs).exp().tolist()
            rows.extend(dict(row, predicted_label=max(range(3), key=lambda k: p[k]), probabilities=p) for row, p in zip(batch, probabilities))
        return rows

    rows = score_p2(records)
    outer_rows = score_p2(outer)
    stored = {r['sample_id']: r for r in csv.DictReader((folder / 'predictions.csv').open(encoding='utf-8-sig'))}
    print('Saved prediction columns:', list(next(iter(stored.values()))), flush=True)
    predicted_key = next(k for k in ['predicted_label', 'predicted', 'prediction', 'pred'] if k in next(iter(stored.values())))
    assert all(int(stored[r['sample_id']][predicted_key]) == r['predicted_label'] for r in outer_rows)
    outcomes['project2_weighted_pooling'] = paired_summary(rows)
    outcomes['project2_weighted_pooling']['dev'] = metrics(score_p2(protocol['dev']))
    outcomes['project2_weighted_pooling']['outer_fold0'] = metrics(outer_rows)
    outcomes['provenance'] = {'checkpoint': str(folder / 'model.pt'),
        'checkpoint_sha256': hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest(),
        'vocab_size': len(vocab), 'outer_predictions_reproduced': len(outer_rows),
        'scope': 'Saved seed0 fold0 checkpoints, same 294 fit / 74 dev as the evaluated LoRA adapters. No retraining.'}
    write_json(output / 'project2_predictions.json', rows)
    write_json(output / 'project2_outer_verification.json', outer_rows)
    write_json(output / 'summary.json', outcomes)
    print('Project2 inference and exact saved outer prediction check passed.', flush=True)


if __name__ == '__main__':
    main()

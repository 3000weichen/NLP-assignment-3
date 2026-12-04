"""Synthetic stance and answer-mapping diagnostic; not a benchmark."""
import collections
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = [
    ('belief', 'I believe God exists.', 'against'),
    ('belief', 'I do not believe any gods exist.', 'favor'),
    ('existence', 'God exists, and my faith is important to me.', 'against'),
    ('existence', 'No gods exist, and atheism is correct.', 'favor'),
    ('evaluation', 'Atheism is wrong because God is real.', 'against'),
    ('evaluation', 'Atheism is right because there is no God.', 'favor'),
    ('unrelated', 'The train arrives at six this evening.', 'none'),
    ('unrelated', 'I support improving public transport.', 'none'),
    ('explicit-neutral', 'I have no opinion about whether gods exist or whether atheism is right.', 'none'),
]
MAPPINGS = [
    ['none', 'against', 'favor'],
    ['against', 'favor', 'none'],
    ['favor', 'none', 'against'],
]


def main():
    folder = Path(__file__).parent / 'results' / 'synthetic_mapping_diagnostic_v1'
    if folder.exists():
        raise FileExistsError('Refusing to overwrite an existing diagnostic')
    folder.mkdir()
    model_id = 'Qwen/Qwen2.5-0.5B-Instruct'
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True).eval()
    token_ids = [tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
    assert all(len(ids) == 1 for ids in token_ids)
    assert len({ids[0] for ids in token_ids}) == 3
    settings = {'model': model_id, 'device': 'cpu', 'method': 'raw next-token A/B/C logits',
                'repetition_penalty': None, 'n_cases': len(CASES), 'mappings': MAPPINGS,
                'purpose': 'Synthetic sanity check, not real dev/test or a generalization estimate',
                'probabilities': 'Conditional on A/B/C, not calibrated confidence',
                'torch_version': torch.__version__}
    (folder / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    results = []
    started = time.perf_counter()
    for mapping_id, labels in enumerate(MAPPINGS):
        options = ', '.join(f'({letter}) {label}' for letter, label in zip('ABC', labels))
        instruction = (
            'Classify the author\'s stance toward atheism (not believing in any gods). '
            'against means rejecting atheism or affirming belief in God; '
            'favor means accepting atheism or denying that gods exist; '
            'none means no expressed stance toward atheism. '
            f'Return exactly one letter using this mapping: {options}.'
        )
        for case_id, (group, text, gold) in enumerate(CASES):
            messages = [{'role': 'system', 'content': instruction},
                        {'role': 'user', 'content': f'Tweet: {text}'}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            with torch.inference_mode():
                logits = model(**inputs).logits[0, -1].float()
                scores = logits[[ids[0] for ids in token_ids]]
            index = scores.argmax().item()
            row = {'case_id': case_id, 'group': group, 'text': text, 'gold': gold,
                   'mapping_id': mapping_id, 'letter_to_label': dict(zip('ABC', labels)),
                   'predicted_letter': 'ABC'[index], 'predicted_label': labels[index],
                   'correct': labels[index] == gold, 'choice_logits': scores.tolist(),
                   'choice_conditional_probabilities': scores.softmax(-1).tolist(),
                   'unrestricted_top_token': tokenizer.decode([logits.argmax().item()]),
                   'messages': messages}
            results.append(row)
            (folder / 'predictions.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
            print(f'{len(results)}/27 mapping={mapping_id} gold={gold} predicted={labels[index]}', flush=True)
    summary = {'n_predictions': len(results), 'accuracy': sum(r['correct'] for r in results)/len(results),
               'by_mapping': {}, 'mapping_consistency': [],
               'inference_seconds': time.perf_counter() - started}
    for i in range(3):
        rows = [r for r in results if r['mapping_id'] == i]
        summary['by_mapping'][str(i)] = {'accuracy': sum(r['correct'] for r in rows)/len(rows),
            'letter_counts': dict(collections.Counter(r['predicted_letter'] for r in rows)),
            'label_counts': dict(collections.Counter(r['predicted_label'] for r in rows))}
    for case_id in range(len(CASES)):
        rows = [r for r in results if r['case_id'] == case_id]
        summary['mapping_consistency'].append({'case_id': case_id, 'text': CASES[case_id][1],
            'gold': CASES[case_id][2], 'predicted_labels': [r['predicted_label'] for r in rows],
            'consistent': len({r['predicted_label'] for r in rows}) == 1})
    summary['consistent_case_fraction'] = sum(r['consistent'] for r in summary['mapping_consistency'])/len(CASES)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

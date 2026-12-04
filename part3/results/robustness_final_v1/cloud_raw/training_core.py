"""Fixed-epoch LoRA training core; adapted from the validated first-round implementation."""
import gc
import hashlib
import json
import random
import time

def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)

def validate(protocol):
    fit, dev = protocol['fit'], protocol['dev']
    assert len(fit) == 294 and len(dev) == 74 and len(protocol['synthetic']) == 9
    assert len({r['sample_id'] for r in fit}) == 294
    assert len({r['sample_id'] for r in dev}) == 74
    assert not {r['sample_id'] for r in fit} & {r['sample_id'] for r in dev}
    data = {k: protocol[k] for k in ['fit', 'dev', 'synthetic']}
    assert hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == protocol['data_sha256']
    assert protocol['labels'] == ['none', 'against', 'favor']
    assert protocol['lora']['ranks'] == [8, 16]
    assert protocol['lora']['losses'] == ['ordinary']

def choose_examples(fit, shots, seed, reverse=False):
    rng = random.Random(seed)
    examples = []
    for label in range(3):
        examples.extend(rng.sample([r for r in fit if r['label'] == label], shots))
    return list(reversed(examples)) if reverse else examples

def messages_for(record, protocol, examples=()):
    messages = [{'role': 'system', 'content': protocol['instruction']}]
    for example in examples:
        messages.extend([{'role': 'user', 'content': 'Tweet: ' + example['text']},
                         {'role': 'assistant', 'content': 'ABC'[example['label']]}])
    messages.append({'role': 'user', 'content': 'Tweet: ' + record['text']})
    return messages

def make_batch(tokenizer, records, protocol, examples=(), device='cuda'):
    prompts = [tokenizer.apply_chat_template(messages_for(r, protocol, examples),
               tokenize=False, add_generation_prompt=True) for r in records]
    batch = tokenizer(prompts, padding=True, return_tensors='pt', add_special_tokens=False)
    if batch['input_ids'].shape[1] > 2048:
        raise ValueError('Input exceeds predeclared 2048 token budget; no silent truncation')
    assert batch['attention_mask'][:, -1].all(), 'Left padding must leave the answer position last'
    return batch.to(device)

def class_weights(fit):
    import torch
    counts = torch.bincount(torch.tensor([r['label'] for r in fit]), minlength=3).float()
    assert (counts > 0).all()
    return len(fit) / (3 * counts)

def answer_loss(logits, labels, token_ids, weights):
    import torch.nn.functional as F
    targets = token_ids[labels]
    per_example = F.cross_entropy(logits.float(), targets, reduction='none')
    return (per_example * weights[labels]).mean()

def metrics(rows):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    gold = [r['label'] for r in rows]
    pred = [r['predicted_label'] for r in rows]
    return {'n': len(rows), 'accuracy': accuracy_score(gold, pred),
            'macro_f1': f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
            'stance_f1': f1_score(gold, pred, labels=[1, 2], average='macro', zero_division=0),
            'class_report': classification_report(gold, pred, labels=[0, 1, 2],
                           target_names=['none', 'against', 'favor'], output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist()}

def score_records(model, tokenizer, token_ids, records, protocol, path, examples=()):
    import torch
    model.eval()
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for index, record in enumerate(records):
        batch = make_batch(tokenizer, [record], protocol, examples)
        with torch.inference_mode():
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1]
            scores = logits.index_select(0, token_ids).float().cpu().tolist()
        rows.append({**record, 'scores': scores,
                     'predicted_label': max(range(3), key=lambda i: scores[i]),
                     'input_tokens': int(batch['attention_mask'].sum())})
        write_json(path, rows)
        if (index + 1) % 10 == 0 or index + 1 == len(records):
            print(f'{path.stem}: {index+1}/{len(records)}', flush=True)
    torch.cuda.synchronize()
    result = metrics(rows)
    result['inference_seconds'] = time.perf_counter() - started
    return rows, result

def load_model(protocol):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = protocol['model']
    tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'])
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec['id'], revision=spec['revision'],
                                                dtype=torch.float32).to('cuda').eval()
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == 3
    token_ids = torch.tensor([t[0] for t in tokens], device='cuda')
    return tokenizer, model, token_ids

def train_one(protocol, folder, rank, weighted):
    import torch
    from peft import LoraConfig, get_peft_model
    config = protocol['lora']
    torch.manual_seed(config['training_seed'])
    random.seed(config['training_seed'])
    tokenizer, base, token_ids = load_model(protocol)
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2*rank,
        lora_dropout=config['dropout'], target_modules=config['target_modules'],
        bias='none', task_type='CAUSAL_LM'))
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all('lora_' in name for name, _ in trainable)
    weights = class_weights(protocol['fit']) if weighted else torch.ones(3)
    weights = weights.to('cuda')
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=config['learning_rate'], weight_decay=0)
    settings = {'rank': rank, 'alpha': 2*rank, 'class_weighted': weighted,
                'class_weights': weights.tolist(), 'trainable_parameters': sum(p.numel() for _, p in trainable),
                'total_parameters': sum(p.numel() for p in model.parameters()), 'config': config,
                'selection': 'fixed epoch 3, no per-seed dev checkpoint selection'}
    write_json(folder / 'settings.json', settings)
    history = []
    final = None
    batch_size = config['microbatch']
    accumulation = config['gradient_accumulation']
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config['epochs'] + 1):
        generator = torch.Generator().manual_seed(config['training_seed'] + epoch)
        order = torch.randperm(len(protocol['fit']), generator=generator).tolist()
        batches = [order[i:i+batch_size] for i in range(0, len(order), batch_size)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, total_items = 0.0, 0
        torch.cuda.synchronize()
        started = time.perf_counter()
        for index, indices in enumerate(batches):
            records = [protocol['fit'][i] for i in indices]
            batch = make_batch(tokenizer, records, protocol)
            labels = torch.tensor([r['label'] for r in records], device='cuda')
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1]
            loss = answer_loss(logits, labels, token_ids, weights)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; stop rather than save invalid results')
            group_start = (index // accumulation) * accumulation
            group_size = min(accumulation, len(batches) - group_start)
            (loss / group_size).backward()
            if epoch == 1 and index == 0:
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for _, p in trainable)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            total_loss += loss.item() * len(records)
            total_items += len(records)
            if (index + 1) % accumulation == 0 or index + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - started
        _, dev = score_records(model, tokenizer, token_ids, protocol['dev'], protocol,
                               folder / f'epoch{epoch}_dev_predictions.json')
        row = {'epoch': epoch, 'training_loss': total_loss/total_items,
               'training_seconds': training_seconds, 'dev': dev,
               'peak_allocated_gpu_gib': torch.cuda.max_memory_allocated()/2**30}
        history.append(row)
        write_json(folder / 'history.json', history)
        if epoch == config['epochs']:
            final = row
            model.save_pretrained(folder / 'final_adapter')
            tokenizer.save_pretrained(folder / 'final_adapter')
            write_json(folder / 'final_epoch.json', final)
        print(f'{folder.name} epoch={epoch} loss={row["training_loss"]:.4f} dev_macro_f1={dev["macro_f1"]:.4f}', flush=True)
    del optimizer, model, base, tokenizer, token_ids, logits, loss, batch
    gc.collect()
    torch.cuda.empty_cache()
    return final

def self_test():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(r=2, lora_alpha=4,
        target_modules=['q_proj','k_proj','v_proj','o_proj'], bias='none', task_type='CAUSAL_LM'))
    tokens = torch.tensor([3,4,5])
    labels = torch.tensor([0,2])
    weights = torch.tensor([1.0,1.0,2.0])
    batch = torch.tensor([[1,2,6],[1,8,7]])
    logits = model(input_ids=batch, logits_to_keep=1, use_cache=False).logits[:, -1]
    loss = answer_loss(logits, labels, tokens, weights)
    import torch.nn.functional as F
    expected = (F.cross_entropy(logits, tokens[labels], reduction='none') * weights[labels]).mean()
    torch.testing.assert_close(loss, expected)
    frozen = {name:p.detach().clone() for name,p in model.named_parameters() if not p.requires_grad}
    adapter_before = {name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    loss.backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    optimizer.step()
    assert any(not torch.equal(p, adapter_before[name]) for name,p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(p, frozen[name]) for name,p in model.named_parameters() if not p.requires_grad)
    print('Self-test passed: answer-only weighted objective, adapter gradients and updates, frozen base unchanged.', flush=True)

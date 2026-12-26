import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch

from evaluate import ROOT, SRC, read, resolve_paths, write
sys.path.insert(0, str(SRC))
from datasets import TACoS
from models import PCNet
from pcnetpp import _components, _windows, _update, _empty, _metrics, move_to_device

METRIC = 'R@1,mIoU'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(cpr):
    return [dict(cpr, **{'lambda': weight, 'deletion_power': p, 'boundary_alpha': i / 4})
            for p in (1, 2, 3) for weight in (0, .5, 1, 2, 4, 6, 8, 10) for i in range(5)]


@torch.no_grad()
def evaluate(cfg, checkpoint, split, options):
    data = cfg['dataset'].copy()
    annotation = data[split + '_data']
    if split == 'val':
        data['test_data'] = None
    with open(data['vocab_path'], 'rb') as f:
        ds = TACoS(annotation, pickle.load(f), data, split=split)
    if len(ds) != {'val': 4436, 'test': 4001}[split]:
        raise ValueError('Unexpected TACoS split size')
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=2,
                                         collate_fn=ds.collate_data)
    model = PCNet(dict(cfg['model']['config'], vocab_size=ds.vocab_size,
                       max_epoch=cfg['train']['max_num_epochs']))
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_parameters'])
    model.eval().cuda()
    model.use_counterfactual_utility = True
    rows = []
    original = None
    for power in sorted({c['deletion_power'] for c in options}):
        group = [c for c in options if c['deletion_power'] == power]
        model.counterfactual_deletion_power = power
        base = _empty()
        accs = [_empty() for c in group]
        for b in loader:
            out = model(epoch=0, positive_only=True, **move_to_device(b['net_input'], 'cuda'))
            x, y = _components(out, model.num_props)
            native = _windows(out, x, dict(cfg['cpr'], boundary_alpha=0))[0]
            _update(base, native, b['raw'])
            for c, acc in zip(group, accs):
                ranked = _windows(out, x - c['lambda'] * y, c)[0]
                _update(acc, ranked, b['raw'])
        if base['n'] != len(ds) or any(a['n'] != len(ds) for a in accs):
            raise RuntimeError('Incomplete evaluation')
        if original is not None and original != _metrics(base):
            raise RuntimeError('Base changed during search')
        original = _metrics(base)
        rows.extend(dict(config=c, metrics=_metrics(a)) for c, a in zip(group, accs))
        print(split, power, len(ds), original[METRIC], flush=True)
    return dict(base=original, rows=rows, count=len(ds), annotation=digest(annotation),
                checkpoint=digest(checkpoint))


def protocol(checkpoint, output, split):
    random.seed(8)
    np.random.seed(9)
    torch.manual_seed(10)
    torch.cuda.manual_seed_all(12)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    path = ROOT/'configs/tacos.json'
    cfg = read(path)
    resolve_paths(cfg)
    output.mkdir(parents=True, exist_ok=True)
    lockfile = output/'frozen.json'
    search = output/'validation.json'
    if split not in ('val', 'test'):
        raise ValueError(split)
    if lockfile.exists():
        lock = read(lockfile)
        if (digest(lockfile) != (output/'frozen.sha256').read_text() or
                lock['checkpoint'] != digest(checkpoint) or digest(search) != lock['search'] or
                digest(path) != lock['config'] or lock['best'] != read(search)['rows'][0]['config'] or
                digest(cfg['dataset']['val_data']) != read(search)['annotation']):
            raise ValueError('Validation lock mismatch. Use a new output directory.')
        if split == 'val':
            print('Reusing locked validation search', lock['best'])
            return read(search)
    elif split == 'test':
        raise FileNotFoundError('Run --split val first with the same checkpoint and output directory.')
    if split == 'val':
        result = evaluate(cfg, checkpoint, 'val', grid(cfg['cpr']))
        if not all(np.isfinite(row['metrics'][METRIC]) for row in result['rows']):
            raise ValueError('Invalid validation metrics')
        result['rows'].sort(key=lambda r: -r['metrics'][METRIC])
        write(search, result)
        lock = dict(checkpoint=digest(checkpoint), search=digest(search), config=digest(path),
                    best=result['rows'][0]['config'])
        with lockfile.open('x') as f:
            json.dump(lock, f, indent=2)
        (output/'frozen.sha256').write_text(digest(lockfile))
    else:
        result = evaluate(cfg, checkpoint, 'test', [lock['best']])
        write(output/'test.json', result)
    keys = ('R@1,IoU@0.1', 'R@1,IoU@0.3', 'R@1,IoU@0.5', METRIC)
    print('Selected CPR settings', result['rows'][0]['config'])
    for name, scores in [('PC-Net', result['base']), ('PC-Net++', result['rows'][0]['metrics'])]:
        print(name, split, ' / '.join(f'{scores[k]*100:.2f}' for k in keys))
    return result

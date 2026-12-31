import pickle
import random

import numpy as np
import torch

from datasets import TACoS
from models import PCNet
from pcnetpp import _components, _empty, _metrics, _update, _windows, move_to_device
from utils import load_json, save_json

METRIC = 'R@1,mIoU'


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
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state['model_parameters'])
    model.eval().cuda()
    model.use_counterfactual_utility = True
    rows = []
    for power in sorted({c['deletion_power'] for c in options}):
        group = [c for c in options if c['deletion_power'] == power]
        model.counterfactual_deletion_power = power
        accs = [_empty() for _ in group]
        for b in loader:
            out = model(epoch=0, positive_only=True, **move_to_device(b['net_input'], 'cuda'))
            x, y = _components(out, model.num_props)
            for c, acc in zip(group, accs):
                ranked = _windows(out, x - c['lambda'] * y, c)[0]
                _update(acc, ranked, b['raw'])
        if any(a['n'] != len(ds) for a in accs):
            raise RuntimeError('Incomplete evaluation')
        rows.extend(dict(config=c, metrics=_metrics(a)) for c, a in zip(group, accs))
        print(f'TACoS {split}: deletion power {power}, settings evaluated: {len(group)}',
              flush=True)
    return dict(rows=rows, count=len(ds), annotation=str(annotation),
                checkpoint=str(checkpoint))


def run_protocol(cfg, checkpoint, output, split):
    random.seed(8)
    np.random.seed(9)
    torch.manual_seed(10)
    torch.cuda.manual_seed_all(12)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    selection = output/'frozen.json'
    if split == 'val':
        result = evaluate(cfg, checkpoint, 'val', grid(cfg['cpr']))
        if not all(np.isfinite(row['metrics'][METRIC]) for row in result['rows']):
            raise ValueError('Invalid validation metrics')
        result['rows'].sort(key=lambda r: -r['metrics'][METRIC])
        save_json(output/'validation.json', result)
        save_json(selection, {
            'best': result['rows'][0]['config'],
            'checkpoint_path': str(checkpoint.resolve()),
        })
    elif split == 'test':
        if not selection.is_file():
            raise FileNotFoundError('Run --split val first in the same output directory.')
        selected = load_json(selection)
        if selected['checkpoint_path'] != str(checkpoint.resolve()):
            raise ValueError('Use the checkpoint selected on the validation split.')
        result = evaluate(cfg, checkpoint, 'test', [selected['best']])
        save_json(output/'test.json', result)
    else:
        raise ValueError(split)
    best = result['rows'][0]
    print('Selected CPR settings', best['config'])
    return best['metrics']

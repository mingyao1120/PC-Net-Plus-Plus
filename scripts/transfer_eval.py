"""Run one frozen external retriever on single-moment or QVHighlights data (Table 9)."""
import argparse
import importlib
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from transfer import SETTINGS, clone_tensors, transfer, interval_iou

SPLITS = {'charades': ('tt', 'nc', 'nw'), 'activitynet': ('tt', 'nc', 'nw'),
          'tacos': ('test',), 'ego4d': ('val',), 'qvhighlights': ('val',)}

def report_qv(args, rows):
    from evaluation.qv_convert import load_official_evaluator
    gt = [json.loads(line) for line in (args.data/'qvhl_val_gt.jsonl').read_text().splitlines()]
    if len(rows) != 1550 or {(r['qid'],r['vid']) for r in rows} != {(r['qid'],r['vid']) for r in gt}:
        raise ValueError('QV validation mismatch')
    result = load_official_evaluator().eval_submission(rows, gt, verbose=False)['brief']
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(result, indent=2))
    (args.output/'predictions.json').write_text(json.dumps(rows, allow_nan=False))
    print(args.model, result)



def load_shared(path, batch_power):
    from models import PCNet
    from models.loss import cal_nll_loss
    from transfer import reconstruction_losses
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = PCNet(dict(state['config']['model']['config'], use_counterfactual_utility=True,
                     counterfactual_deletion_power=batch_power, skip_negative_eval=True))
    net.load_state_dict(state['model_parameters'])
    net.cuda().eval()
    for key in list(sys.modules):
        if key.split('.')[0] in ('models', 'utils', 'datasets'):
            del sys.modules[key]

    def score(x, windows, power):
        if power != batch_power:
            raise ValueError('Unexpected deletion power')
        out = net(epoch=0, positive_only=True, proposal_windows=windows, **clone_tensors(x))
        out['center'] = out['center'].view(len(windows), 8)
        return reconstruction_losses(out, cal_nll_loss)
    return score


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=SPLITS, required=True)
    parser.add_argument('--model', choices=['cnm','cpl','qmn','ccr','pps'], required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--shared', type=Path,
                        help='Frozen PC-Net checkpoint. Required only for scorer=shared in configs/transfer.json.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--data', type=Path, default=ROOT/'data/qvhighlights', help='QVHighlights data directory')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    cfg = SETTINGS[args.dataset][args.model]
    if args.split not in SPLITS[args.dataset]:
        parser.error('Invalid evaluation split')
    scorer = cfg['scorer']
    row = f'{args.dataset}/{args.model} (scorer={scorer} in configs/transfer.json)'
    if scorer == 'shared':
        if args.shared is None:
            parser.error(f'{row} requires --shared <PC-Net checkpoint>')
    elif scorer == 'native':
        if args.shared is not None:
            parser.error(f'{row} uses its own decoder. Remove --shared.')
    else:
        parser.error(f'Unsupported scorer for {row}')
    return args, cfg


def seed_eval():
    random.seed(8)
    np.random.seed(9)
    torch.manual_seed(10)
    torch.cuda.manual_seed_all(12)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def main():
    args, cfg = parse_args()
    qv = args.dataset == 'qvhighlights'
    if qv:
        seed_eval()
    score = (load_shared(args.shared, cfg['deletion_power'])
             if cfg['scorer'] == 'shared' else None)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    spec = state['config']['model']
    sys.path.insert(0, str(args.source.resolve()))
    pps = args.model == 'pps'
    module = 'model' if pps else 'models'
    cls = getattr(importlib.import_module(module), spec['name'])
    model = cls(spec if pps else spec['config'])
    model.load_state_dict({k:v for k,v in state['model_parameters'].items()
                           if not k.endswith(('total_ops','total_params'))})
    model.eval().cuda()
    loss = importlib.import_module(module+'.loss').cal_nll_loss
    data = state['config']['dataset'].copy()

    paths = json.loads((ROOT/'configs'/f'{args.dataset}.json').read_text())['dataset']
    for key in ('feature_path','vocab_path','train_data','test_data','val_data','qid2saliency'):
        if paths.get(key):
            path = Path(paths[key])
            data[key] = str((args.data/path.name if qv else ROOT/path).resolve())
    ann = Path(data['test_data'])
    if args.split in ('nc', 'nw'):
        ann = ann.with_name('novel_comp.json' if args.split == 'nc' else 'novel_word.json')
    datasets = importlib.import_module('dataset' if pps else 'datasets')
    loader = getattr(datasets, data['name' if pps else 'dataset'])
    with open(data['vocab_path'], 'rb') as f:
        ds = loader(data_path=str(ann), vocab=pickle.load(f), args=data, split='test')

    default_bs = 128 if qv and args.model == 'cnm' else 32
    if pps and args.dataset in ('tacos', 'ego4d'):
        default_bs = 16
    bs = args.batch_size or default_bs
    if not qv:
        seed_eval()
    rows = []
    values = []
    for batch in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=ds.collate_data):
        x = {k:v.cuda() if torch.is_tensor(v) else v for k,v in batch['net_input'].items()}
        shared = (lambda windows, power: score(x, windows, power)) if score else None

        windows, saliency = transfer(args.dataset, args.model, model, loss, x, shared)
        if not torch.isfinite(windows).all():
            raise ValueError('Non-finite windows')
        if qv:
            if not torch.isfinite(saliency).all():
                raise ValueError('Non-finite saliency')
            for item, w, h in zip(batch['raw'], windows.double().cpu().numpy(), saliency.tolist()):
                pred = [pair + [8-j] for j,pair in enumerate((w*item[1]).round(2).tolist())]
                rows.append(dict(qid=int(item[4]), vid=item[0], pred_relevant_windows=pred,
                                 pred_saliency_scores=h))

        else:
            pred = windows[:, 0]
            target = pred.new_tensor([[a/r[1] for a in r[2]] for r in batch['raw']])
            values.append(interval_iou(pred, target).cpu())
        if args.smoke:
            break

    if qv:
        if args.smoke:
            if not rows:
                raise ValueError('No predictions')
            print('Batch check passed', args.model, len(rows))
            return
        return report_qv(args, rows)
    iou = torch.cat(values).double()
    if not torch.isfinite(iou).all() or (not args.smoke and len(iou) != len(ds)):
        raise ValueError('Incomplete or non-finite evaluation')
    if args.smoke:
        print('Batch check passed', args.model, len(iou))
        return
    report = dict(dataset=args.dataset, model=args.model, split=args.split, count=len(iou), batch_size=bs)
    report['cpr'] = {'mIoU': iou.mean().item()*100}
    for t in (.1,.3,.5,.7):
        report['cpr'][f'R1@{t}'] = (iou >= t).double().mean().item()*100
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()

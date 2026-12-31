#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from src.utils import load_json, save_json

ROOT = Path(__file__).resolve().parent
SRC = ROOT/'src'

SPLITS = {
    'charades': {
        'tt': None,
        'nc': 'data/charades/novel_comp.json',
        'nw': 'data/charades/novel_word.json',
    },
    'activitynet': {
        'tt': None,
        'nc': 'data/activitynet/novel_comp.json',
        'nw': 'data/activitynet/novel_word.json',
    },
    'tacos': {'val': None, 'test': None},
    'ego4d': {'val': None},
    'qvhighlights': {'val': None},
}
PATH_KEYS = ('train_data', 'test_data', 'val_data', 'vocab_path',
             'feature_path', 'sampled_feature_cache',
             'sampled_feature_index', 'qid2saliency')


def resolve_paths(config):
    values = config['dataset']
    for key in PATH_KEYS:
        path = values.get(key)
        if path and not Path(path).is_absolute():
            values[key] = str((ROOT/path).resolve())
    gt = config.get('evaluation', {}).get('qv_gt_jsonl')
    if gt and not Path(gt).is_absolute():
        config['evaluation']['qv_gt_jsonl'] = str((ROOT/gt).resolve())


def load_config(dataset):
    config = load_json(ROOT/'configs'/f'{dataset}.json')
    resolve_paths(config)
    return config


def cpr_candidate(config):
    cpr = config.get('cpr')
    if not cpr or 'family' not in cpr:
        raise ValueError('dataset config is missing its "cpr" section')
    return dict(cpr, id='pcnetpp', mode='raw', views=1)


def build_config(dataset, output, test_data=None, training=False):
    config = load_config(dataset)
    if test_data is not None:
        config['dataset']['test_data'] = str((ROOT/test_data).resolve())
        config['protocol']['selection_split'] = 'test'
    if dataset == 'tacos':
        if not training:
            raise ValueError('Use the TACoS validation and test protocol')
        config['dataset']['test_data'] = None
        config['cpr'].update({'lambda': 0, 'deletion_power': 1, 'boundary_alpha': 0})
    if dataset == 'qvhighlights' and training:
        config['cpr'].update(deletion_power=1, replace_repeats=False)
    config['train']['model_saved_path'] = str(output/'runner')
    config.setdefault('evaluation', {}).update({
        'dump_predictions': False,
        'selector_candidates': [cpr_candidate(config)],
    })
    path = output/'expanded_config.json'
    save_json(path, config)
    return path


METRIC_SCALE = {ds: 100.0 for ds in
                ('charades', 'activitynet', 'tacos', 'ego4d')}
METRIC_SCALE['qvhighlights'] = 1.0

PAPER_METRICS = {
    'charades': ('R@1,IoU@0.5', 'R@1,IoU@0.7', 'R@1,mIoU'),
    'activitynet': ('R@1,IoU@0.5', 'R@1,IoU@0.7', 'R@1,mIoU'),
    'tacos': ('R@1,IoU@0.1', 'R@1,IoU@0.3', 'R@1,IoU@0.5', 'R@1,mIoU'),
    'ego4d': ('R@1,IoU@0.1', 'R@1,IoU@0.3', 'R@1,IoU@0.5', 'R@1,mIoU'),
    'qvhighlights': ('MR-mAP@0.5', 'MR-mAP@0.75', 'MR-full-mAP',
                     'MR-full-R1@0.5', 'MR-full-R1@0.7',
                     'HD-VeryGood-HL-mAP', 'HD-VeryGood-HL-Hit1'),
}


def report(dataset, split, metrics, details):
    scale = METRIC_SCALE[dataset]
    values = {key: scale * float(metrics[key]) for key in PAPER_METRICS[dataset]}
    print('\nPC-Net++ (%s, split=%s):  ' % (dataset, split)
          + ' / '.join('%.2f' % value for value in values.values()))
    print('  Full metrics: %s' % details)
    return values


def run_eval(dataset, split, checkpoint, output, gpu='0',
             limit_eval_batches=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise SystemExit('model not found: %s' % checkpoint)
    if dataset == 'tacos':
        if limit_eval_batches is not None:
            raise ValueError('TACoS search requires the complete validation split')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        from evaluation.tacos_protocol import run_protocol
        metrics = run_protocol(load_config(dataset), checkpoint, output, split)
        details = output/('validation.json' if split == 'val' else 'test.json')
        return report(dataset, split, metrics, details)
    config = build_config(dataset, output, SPLITS[dataset][split])
    command = [sys.executable, str(SRC/'train.py'),
               '--config-path', str(config), '--protocol', 'unified_paper',
               '--output-root', str(output/'runner'),
               '--tag', f'pcnetpp_{dataset}_{split}',
               '--init-from', str(checkpoint), '--eval',
               '--top1-selector-output', str(output/'selector')]
    if limit_eval_batches is not None:
        command.extend(['--limit-eval-batches', str(limit_eval_batches)])
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': gpu, 'PYTHONPATH': str(SRC),
                'PYTHONUNBUFFERED': '1',
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    save_json(output/'command.json', {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'dataset': dataset, 'split': split,
        'checkpoint': str(checkpoint), 'command': command,
    })
    subprocess.run(command, cwd=SRC, env=env, check=True)
    details = output/'selector'/'summary.json'
    return report(dataset, split, load_json(details)['best']['metrics'], details)


def latest_checkpoint(output):
    runs = (output/'runner').glob('*/model-best.pt')
    checkpoint = max(runs, key=lambda path: path.stat().st_mtime, default=None)
    if checkpoint is None:
        raise SystemExit('No trained checkpoint under %s. Run training first.' % (output/'runner'))
    return checkpoint


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Evaluate a trained PC-Net++ model with full CPR inference.\n"
            "\n"
            "Use the checkpoint selected during training. On TACoS run validation\n"
            "first to freeze the CPR settings, then evaluate on test.\n"
        )
    )
    parser.add_argument('--dataset', choices=SPLITS, required=True)
    parser.add_argument('--split', default=None,
                        help='charades/activitynet: tt|nc|nw, tacos: val then test, '
                             'ego4d/qvhighlights: val')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--checkpoint', type=Path, default=None,
                        help='model-best.pt of a run.py training run '
                             '(default: latest run under outputs/<dataset>/)')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--limit-eval-batches', type=int, default=None)
    args = parser.parse_args()
    splits = SPLITS[args.dataset]
    split = args.split or next(iter(splits))
    if args.dataset == 'ego4d' and split == 'test':
        split = 'val'
    if split not in splits:
        raise SystemExit('unknown split %r for %s' % (split, args.dataset))
    output = (args.output.resolve() if args.output else
              ROOT/'outputs'/('tacos/paired' if args.dataset == 'tacos' else f'{args.dataset}_{split}'))
    checkpoint = args.checkpoint or latest_checkpoint(ROOT/'outputs'/args.dataset)
    run_eval(args.dataset, split, checkpoint, output, args.gpu,
             args.limit_eval_batches)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from evaluate import ROOT, SRC, SPLITS, build_config, latest_checkpoint, run_eval
from src.utils import save_json


def train(dataset, output, gpu, limit_train_batches=None,
          limit_eval_batches=None):
    config = build_config(dataset, output, training=True)
    command = [sys.executable, str(SRC/'train.py'),
               '--config-path', str(config), '--protocol', 'unified_paper',
               '--output-root', str(output/'runner'),
               '--tag', f'pcnetpp_{dataset}']
    if limit_train_batches is not None:
        command.extend(['--limit-train-batches', str(limit_train_batches)])
    if limit_eval_batches is not None:
        command.extend(['--limit-eval-batches', str(limit_eval_batches)])
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': gpu, 'PYTHONPATH': str(SRC),
                'PYTHONUNBUFFERED': '1',
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    save_json(output/'train_command.json', {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'dataset': dataset, 'command': command,
    })
    subprocess.run(command, cwd=SRC, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Train PC-Net++ and evaluate the selected checkpoint.\n"
            "\n"
            "    python run.py --dataset charades          # TT / NC / NW\n"
            "    python run.py --dataset activitynet       # TT / NC / NW\n"
            "    python run.py --dataset tacos\n"
            "    python run.py --dataset ego4d\n"
            "    python run.py --dataset qvhighlights\n"
            "\n"
            "See data/README.md for the required features. Results are saved in outputs/<dataset>/."
        )
    )
    parser.add_argument('--dataset', choices=SPLITS, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--output-root', type=Path, default=None,
                        help='default: outputs/<dataset>')
    parser.add_argument('--eval-only', action='store_true',
                        help='skip training and re-evaluate the stored run')
    parser.add_argument('--limit-train-batches', type=int, default=None)
    parser.add_argument('--limit-eval-batches', type=int, default=None)
    args = parser.parse_args()

    if args.dataset == 'tacos' and (args.limit_train_batches or args.limit_eval_batches):
        parser.error('The TACoS protocol requires full epochs and complete splits.')
    output = (args.output_root.resolve() if args.output_root else
              ROOT/'outputs'/args.dataset)
    output.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        train(args.dataset, output, args.gpu,
              args.limit_train_batches, args.limit_eval_batches)
    checkpoint = latest_checkpoint(output)
    print('\nEvaluating PC-Net++ with %s' % checkpoint)
    results = {}
    paired = output/'paired'/checkpoint.parent.name
    for split in SPLITS[args.dataset]:
        results[split] = run_eval(
            args.dataset, split, checkpoint,
            paired if args.dataset == 'tacos' else output/f'final_{split}',
            args.gpu, args.limit_eval_batches)
    save_json(output/'pcnetpp_results.json', {
        'dataset': args.dataset, 'model': str(checkpoint),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'splits': results,
    })
    print('\nAll PC-Net++ results written to %s' %
          (output/'pcnetpp_results.json'))


if __name__ == '__main__':
    main()

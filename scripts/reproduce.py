"""Replay one local benchmark per upstream task. Each run has a separate log."""
import argparse
import os
import shlex
from pathlib import Path
import subprocess

from run_script import ROOT, extract_runs, get, apply_overrides, to_argv


def jobs():
    for model in ('TimesNet', 'Informer', 'Nonstationary_Transformer', 'MambaSingleLayer'):
        script = {'MambaSingleLayer': 'MambaSL', 'Nonstationary_Transformer': 'TimesNet'}.get(model, model)
        yield model, f'classification/{script}.sh', 'JapaneseVowels'
    for model in ('TimesNet', 'Nonstationary_Transformer', 'FEDformer'):
        yield model, f'short_term_forecast/{model}_M4.sh', 'm4_Weekly'
    for model in ('TimeXer', 'TimeMixer', 'PatchTST'):
        yield model, f'long_term_forecast/ETT_script/{model}_ETTh1.sh', None
    for model in ('TimesNet', 'Nonstationary_Transformer', 'Autoformer'):
        yield model, f'imputation/ETT_script/{model}_ETTh1.sh', None
    for model in ('TimesNet', 'FEDformer', 'Autoformer', 'KANAD'):
        yield model, f'anomaly_detection/MSL/{model}.sh', None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', help='task or model names')
    parser.add_argument('--out', type=Path, default=Path('results/replay'))
    parser.add_argument('--epochs', type=int, help='override training budget for a separate pilot')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    failures = []
    for model, file, mid in jobs():
        task = file.split('/')[0]
        if args.only and not set(args.only).intersection([task, model]):
            continue
        runs = extract_runs(str(Path(ROOT, 'scripts', file)))
        run = next(r for r in runs if mid is None or get(r, 'model_id') == mid)
        tag = f'{task}_{model}' + (f'_ep{args.epochs}' if args.epochs else '')
        overrides = dict(model=model, is_training='1', num_workers='0', gpu='0', des=tag)
        if args.epochs:
            overrides['train_epochs'] = str(args.epochs)
        apply_overrides(run, overrides.items(), ['checkpoints'])
        command = to_argv(run)
        print(tag, flush=True)
        out = args.out
        if task == 'classification' and args.out == Path('results/replay'):
            out = args.out.parent / 'holdout'
            out.mkdir(exist_ok=True)
        with (out / (tag + '.log')).open('w') as log:
            print(shlex.join(command), file=log, flush=True)
            result = subprocess.run(command, cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS': '2'},
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            failures.append(tag)
            print('Failed', tag, flush=True)
    if failures:
        raise SystemExit(', '.join(failures))


if __name__ == '__main__':
    main()

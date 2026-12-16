"""Replay local, reviewed foundation models, offline. Run from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'dataset/weights'
MODELS = json.loads(Path(__file__).with_name('weights.json').read_text())


def command(model):
    folder = WEIGHTS / MODELS[model]['repo'].split('/')[-1]
    source = folder / 'model.ckpt' if model == 'TiRex' else folder
    env = '.venv/moirai' if model in ('Sundial', 'Moirai', 'TimeMoE') else '.venv'
    return [env + '/bin/python', '-u', 'run.py', '--task_name', 'zero_shot_forecast',
            '--is_training', '0', '--model', model, '--model_id', 'ETTh1_512_96_OT',
            '--data', 'ETTh1', '--data_path', 'ETTh1.csv', '--root_path', './dataset/ETT-small/',
            '--features', 'S', '--target', 'OT', '--enc_in', '1', '--dec_in', '1', '--c_out', '1',
            '--seq_len', '512', '--pred_len', '96', '--num_workers', '0', '--batch_size', '16',
            '--pretrained_path', str(source.relative_to(ROOT))]


def verify(model):
    manifest = MODELS[model]
    path = WEIGHTS / manifest['repo'].split('/')[-1]
    if {p.name for p in path.glob('*.py')} != {n for n in manifest['sha256'] if n.endswith('.py')}:
        raise ValueError(f'Unexpected source files in {path}')
    for name, expected in manifest['sha256'].items():
        with (path / name).open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
                raise ValueError(f'Checksum mismatch for {path / name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    folder = ROOT / 'results/zero'
    folder.mkdir(exist_ok=True, parents=True)
    for model in args.models:
        verify(model)
        print(model, flush=True)
        if args.verify_only:
            continue
        cmd = command(model)
        with (folder / (model + '.log')).open('w') as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, 'HF_HOME': str(folder / 'hf'), 'HF_HUB_OFFLINE': '1',
                                'OMP_NUM_THREADS': '2'})

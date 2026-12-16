"""Single-seed paper checks. Do not combine with the project experiment matrix."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'DLinear': ('ETTh1', 336, '--batch_size 32 --learning_rate 0.005'),
    'iTransformer': ('ETTh1', 96, '--e_layers 2 --d_model 256 --d_ff 256'),
    'TSMixer': ('ETTm2', 512, '--e_layers 2 --d_model 64 --dropout 0.9 --learning_rate 0.001 '
                '--lradj constant --train_epochs 100 --patience 5 --batch_size 32'),
    'SegRNN': ('ETTh1', 720, '--seg_len 48 --d_model 512 --dropout 0.5 --learning_rate 0.001 '
               '--lradj segrnn --loss MAE --train_epochs 30 --patience 10 --batch_size 256'),
    'FreTS': ('ETTh1', 96, '--etth_protocol frets --channel_independence 0 --batch_size 32'),
    'TimeFilter': ('ETTh1', 96, '--patch_len 2 --e_layers 2 --d_model 128 --d_ff 256 '
                   '--learning_rate 0.0001 --batch_size 8 --train_epochs 10'),
    'PatchTST': ('ETTh1', 336, '--e_layers 3 --n_heads 4 --d_model 16 --d_ff 128 '
                 '--dropout 0.3 --patch_len 16 --train_epochs 100 --batch_size 128 '
                 '--learning_rate 0.0001 --lradj type3 --patience 100 --head_dropout 0'),
}


def command(model):
    data, length, params = CASES[model]
    return [sys.executable, '-u', 'run.py', '--task_name', 'long_term_forecast', '--is_training', '1',
            '--root_path', './dataset/ETT-small/', '--data_path', data + '.csv',
            '--model_id', f'paper_{data}_{length}_96', '--model', model, '--data', data,
            '--features', 'M', '--seq_len', str(length), '--pred_len', '96', '--enc_in', '7',
            '--dec_in', '7', '--c_out', '7', '--itr', '1', '--num_workers', '0',
            '--seed', '0' if model == 'TSMixer' else '2021', *shlex.split(params)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=CASES, default=list(CASES))
    args = parser.parse_args()
    folder = ROOT / 'results/paper'
    folder.mkdir(exist_ok=True, parents=True)
    failed = []
    for model in args.models:
        cmd = command(model)
        print(model, flush=True)
        with (folder / (model + '.log')).open('w') as log:
            print(shlex.join(cmd), file=log, flush=True)
            run = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'OMP_NUM_THREADS': '2'})
        if run.returncode:
            failed.append(model)
    if failed:
        raise SystemExit('Failed ' + ', '.join(failed))

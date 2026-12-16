"""Supplement the six leaderboard columns with the other predictors on ETTh1."""
import argparse
import os
import shlex
import subprocess
from pathlib import Path

from run_script import ROOT, extract_runs, get, apply_overrides, to_argv

MODELS = """SegRNN LightTS TiDE Koopa PAttn FreTS TimeFilter SCINet MSGNet Mamba
MambaSimple TemporalFusionTransformer Transformer Crossformer MultiPatchFormer
Pyraformer MICN ETSformer Reformer FiLM WPMixer""".split()


def build(model):
    base = Path(ROOT, 'scripts/long_term_forecast/ETT_script')
    script = base / f'{model}_ETTh1.sh'
    overrides = dict(root_path='./dataset/ETT-small/', num_workers='0', gpu='0', des='replay')
    if not script.exists():
        # No ETTh1 example: use the upstream multivariate input contract.
        script = base / 'DLinear_ETTh1.sh'
        overrides.update(model=model, d_model='64', d_ff='128', n_heads='4')
        if model == 'FreTS':
            overrides['channel_independence'] = '0'
    if model == 'WPMixer':
        overrides.update(dwt_level='2', wp_dfactor='8', wp_tfactor='5', wp_embed_dropout='0.1',
                         batch_size='64', features='M')
    run = extract_runs(str(script))[0]
    overrides['model_id'] = f"replay_ETTh1_{get(run, 'seq_len')}_{get(run, 'pred_len')}"
    apply_overrides(run, overrides.items(), [])
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--out', type=Path, default=Path('results/forecast'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    failures = []
    for model in args.models:
        run = build(model)
        log = args.out / f'{model}.log'
        if args.resume and log.exists() and any(l.startswith('mse:') for l in log.read_text().splitlines()):
            continue
        while True:
            cmd = to_argv(run)
            print(model, get(run, 'batch_size', '32'), flush=True)
            with log.open('w') as out:
                print(shlex.join(cmd), file=out, flush=True)
                result = subprocess.run(cmd, env={**os.environ, 'OMP_NUM_THREADS': '2'},
                                        cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            report = log.read_text()
            if result.returncode == 0 and 'mse:' in report:
                break
            batch = int(get(run, 'batch_size', '32'))
            if 'out of memory' not in report.lower() or batch <= 1:
                failures.append(model)
                print(report[-300:], flush=True)
                break
            log.replace(log.with_suffix(f'.oom-{batch}'))
            apply_overrides(run, [('batch_size', str(batch // 2))], [])
    if failures:
        raise SystemExit('Failed ' + ', '.join(failures))


if __name__ == '__main__':
    main()

"""Compare 96 and 336 using validation MSE, with fixed parameters within a model."""
import os
import shlex
import subprocess
from paper_forecasts import ROOT, command
from run_script import extract_runs, apply_overrides, to_argv


def candidate(model, length):
    if model == 'TimeMixer':
        run = extract_runs(str(ROOT / 'scripts/long_term_forecast/ETT_script/TimeMixer_ETTh1.sh'))[0]
        apply_overrides(run, [('num_workers', '0')], [])
        cmd = to_argv(run)
    else:
        cmd = command(model)
    cmd[cmd.index('--seq_len') + 1] = str(length)
    cmd[cmd.index('--model_id') + 1] = f'search_ETTh1_{length}_96'
    return cmd


if __name__ == '__main__':
    folder = ROOT / 'results/lookback'
    folder.mkdir(exist_ok=True, parents=True)
    # The other two candidates already exist in results/paper and results/replay.
    for model, length in [('DLinear', 96), ('TimeMixer', 336), ('PatchTST', 96), ('PatchTST', 336)]:
        cmd = candidate(model, length)
        print(model, length, flush=True)
        with (folder / f'{model}_{length}.log').open('w') as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, 'OMP_NUM_THREADS': '2'}, cwd=ROOT)

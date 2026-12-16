"""Run TSLib's example shell scripts without editing them.

The upstream scripts under scripts/<task>/ hard-code CUDA_VISIBLE_DEVICES
(often 2-7, which breaks a one-GPU machine), repeat the whole command per
horizon, and give no way to pick a subset, change a flag, skip finished runs
or keep going after a failure. This launcher sources each script in bash with
`python` stubbed out, collects the run.py calls it would make, and then runs
them itself.

Examples:
  python scripts/run_script.py scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh --list
  python scripts/run_script.py scripts/long_term_forecast/ETT_script --only 'ETTh1_96_(96|192)$'
  python scripts/run_script.py scripts/long_term_forecast/ILI_script/Autoformer.sh \\
      --set train_epochs=3 --set batch_size=16 --pred_len 24 36 --skip_done
  python scripts/run_script.py 'scripts/long_term_forecast/*/PatchTST*.sh' --cpu --dry_run
"""
import argparse
import glob
import os
import re
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Each stubbed call prints: cwd, CUDA_VISIBLE_DEVICES, argv..., separated by
# \x1f and terminated by \x1e, on fd 3. The stubs are exported so scripts that
# call other scripts (Mamba_ETT_all.sh) are stubbed too; `tee` is stubbed so no
# log files get created. Everything else runs as written, stdout discarded.
SHIM = r'''
__mc_rec(){ printf '%s\037' "$PWD" "${CUDA_VISIBLE_DEVICES-}" "$@" >&3; printf '\036' >&3; }
python(){ __mc_rec "$@"; }
python3(){ __mc_rec "$@"; }
tee(){ cat >/dev/null; }
export -f __mc_rec python python3 tee
exec 3>&1 1>/dev/null
cd "$2"
source "$1"
'''


def find_scripts(targets):
    out = []
    for t in targets:
        hits = sorted(glob.glob(t, recursive=True)) or [t]
        for h in hits:
            if os.path.isdir(h):
                out += sorted(glob.glob(os.path.join(h, '**', '*.sh'), recursive=True))
            elif os.path.isfile(h):
                out.append(h)
            else:
                sys.exit(f'not found: {t}')
    return list(dict.fromkeys(os.path.abspath(p) for p in out))


def parse_args_list(tokens):
    """['--a', '1', '--flag', '--b', 'x', 'y'] -> [('a', ['1']), ('flag', []), ('b', ['x', 'y'])]"""
    items = []
    for tok in tokens:
        if tok.startswith('--'):
            items.append([tok[2:], []])
        elif items:
            items[-1][1].append(tok)
        else:
            raise ValueError(f'unexpected argument before any option: {tok!r}')
    return [(k, v) for k, v in items]


def extract_runs(script):
    res = subprocess.run(['bash', '-c', SHIM, 'shim', script, ROOT],
                         capture_output=True, text=True)
    runs = []
    for rec in res.stdout.split('\x1e'):
        if '\x1f' not in rec:
            continue
        fields = rec.split('\x1f')[:-1]
        cwd, cuda, argv = fields[0], fields[1], fields[2:]
        argv = [a for a in argv if a != '-u']
        if not argv or os.path.basename(argv[0]) != 'run.py':
            continue
        runs.append({'script': script, 'cwd': cwd, 'cuda': cuda, 'args': parse_args_list(argv[1:])})
    if not runs and res.returncode:
        print(f'warning: {os.path.relpath(script, ROOT)} failed to source: {res.stderr.strip()[:200]}', file=sys.stderr)
    return runs


def get(run, key, default=None):
    for k, v in run['args']:
        if k == key:
            return v[0] if v else True
    return default


def apply_overrides(run, sets, unsets):
    args = [(k, v) for k, v in run['args'] if k not in unsets]
    for key, val in sets:
        vals = shlex.split(val) if val else []
        for i, (k, _) in enumerate(args):
            if k == key:
                args[i] = (key, vals)
                break
        else:
            args.append((key, vals))
    run['args'] = args


def to_argv(run):
    argv = [sys.executable, '-u', 'run.py']
    for k, v in run['args']:
        argv += ['--' + k] + list(v)
    return argv


def done_settings():
    lines = set()
    for f in glob.glob(os.path.join(ROOT, 'result_*.txt')):
        with open(f, encoding='utf-8', errors='replace') as fh:
            lines.update(l.strip() for l in fh if l.strip())
    return lines


def is_done(run, lines):
    prefix = '{}_{}_{}_{}_'.format(get(run, 'task_name', 'long_term_forecast'), get(run, 'model_id', 'test'),
                                   get(run, 'model', 'Autoformer'), get(run, 'data', 'ETTh1'))
    return any(l.startswith(prefix) for l in lines)


def label(run):
    return '{} | {} | {} | pred {}'.format(get(run, 'model', '?'), get(run, 'data', '?'),
                                           get(run, 'model_id', '?'), get(run, 'pred_len', '-'))


def cuda_available():
    try:
        import torch
        return torch.cuda.is_available() or (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('targets', nargs='+', help='.sh files, directories or globs')
    ap.add_argument('--list', action='store_true', help='list the runs and exit')
    ap.add_argument('--dry_run', action='store_true', help='print the commands instead of running them')
    ap.add_argument('--only', help='regex matched against model_id')
    ap.add_argument('--model', nargs='+', help='keep only these --model values')
    ap.add_argument('--pred_len', nargs='+', help='keep only these horizons')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override or add a run.py option (KEY= for a bare flag); repeatable')
    ap.add_argument('--unset', action='append', default=[], metavar='KEY', help='drop a run.py option; repeatable')
    dev = ap.add_mutually_exclusive_group()
    dev.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES for every run (default: $CUDA_VISIBLE_DEVICES or 0, '
                                   'ignoring the value hard-coded in the script)')
    dev.add_argument('--cpu', action='store_true', help='run on CPU (adds --no_use_gpu); automatic when no GPU is found')
    dev.add_argument('--keep_script_gpu', action='store_true', help='use the CUDA_VISIBLE_DEVICES the script sets')
    ap.add_argument('--skip_done', action='store_true', help='skip runs already listed in result_*.txt')
    ap.add_argument('--keep_going', action='store_true', help='continue after a failed run')
    ap.add_argument('--log_dir', default=None, help='also write each run\'s output to <log_dir>/<model_id>.log')
    a = ap.parse_args()

    sets = []
    for s in a.set:
        if '=' not in s:
            ap.error(f'--set needs KEY=VALUE, got {s!r}')
        k, v = s.split('=', 1)
        sets.append((k.lstrip('-'), v))
    unsets = {u.lstrip('-') for u in a.unset}

    runs, seen = [], set()
    for s in find_scripts(a.targets):
        for r in extract_runs(s):
            key = repr(r['args'])
            if key not in seen:  # a wrapper script and the scripts it calls give the same run
                seen.add(key)
                runs.append(r)
    if a.only:
        runs = [r for r in runs if re.search(a.only, str(get(r, 'model_id', '')))]
    if a.model:
        runs = [r for r in runs if get(r, 'model') in a.model]
    if a.pred_len:
        runs = [r for r in runs if str(get(r, 'pred_len')) in a.pred_len]
    for r in runs:
        apply_overrides(r, sets, unsets)
    if not runs:
        sys.exit('no runs matched')

    if a.list:
        for i, r in enumerate(runs, 1):
            print(f'{i:3d}  {label(r)}   [{os.path.relpath(r["script"], ROOT)}]')
        print(f'{len(runs)} runs')
        return

    cpu = a.cpu
    if not (cpu or a.gpu or a.keep_script_gpu or a.dry_run) and not cuda_available():
        print('no GPU found: running on CPU (--no_use_gpu)')
        cpu = True

    lines = done_settings() if a.skip_done else set()
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)
    results = []
    for i, r in enumerate(runs, 1):
        if cpu and get(r, 'no_use_gpu') is None:
            r['args'].append(('no_use_gpu', []))
        env = dict(os.environ)
        if cpu:
            env['CUDA_VISIBLE_DEVICES'] = ''
        elif a.keep_script_gpu:
            env['CUDA_VISIBLE_DEVICES'] = r['cuda']
        else:
            env['CUDA_VISIBLE_DEVICES'] = a.gpu or os.environ.get('CUDA_VISIBLE_DEVICES') or '0'
        head = f'[{i}/{len(runs)}] {label(r)}'
        if a.skip_done and is_done(r, lines):
            print(head, '-> already done, skipped')
            results.append((r, 'skip', 0))
            continue
        argv = to_argv(r)
        if a.dry_run:
            print(f'# {head}\nCUDA_VISIBLE_DEVICES={env["CUDA_VISIBLE_DEVICES"]} python ' + shlex.join(argv[1:]))
            continue
        print('=' * 80 + '\n' + head, flush=True)
        t0 = time.time()
        log = open(os.path.join(a.log_dir, f'{get(r, "model_id", i)}.log'), 'w') if a.log_dir else None
        try:
            p = subprocess.Popen(argv, cwd=r['cwd'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                if log:
                    log.write(line)
            code = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            print('\ninterrupted')
            results.append((r, 'interrupted', time.time() - t0))
            break
        finally:
            if log:
                log.close()
        results.append((r, 'ok' if code == 0 else f'exit {code}', time.time() - t0))
        if code and not a.keep_going:
            print(f'run failed (exit {code}); stopping. Use --keep_going to continue.')
            break

    if results:
        print('=' * 80 + '\nsummary')
        for r, st, dt in results:
            print(f'  {st:12s} {dt / 60:6.1f} min  {label(r)}')
        bad = [x for x in results if x[1] not in ('ok', 'skip')]
        print(f'{len(results) - len(bad)} ok/skipped, {len(bad)} failed or interrupted, {len(runs) - len(results)} not started')
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

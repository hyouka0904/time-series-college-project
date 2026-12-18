#!/usr/bin/env python3
"""Run an experiment exported from the GUI (匯出 → <name>.tsgui.json) without the GUI.

  python scripts/run_experiment.py my_exp.tsgui.json --dry_run      # list the runs and commands
  python scripts/run_experiment.py my_exp.tsgui.json [--no_gpu] [--keep_going]

The file's `cfg` goes through the same validation as the GUI server (gui/runs.py:normalize), so the commands
and model_ids are exactly the ones the scheduler would use. Runs already in result_long_term_forecast.txt are
skipped; finished runs' checkpoints and pred/true arrays are deleted unless --keep_artifacts.
An uploaded dataset must exist locally under the same name; its SHA-256 is compared with the one in the file.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'gui'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import runs  # noqa: E402
from artifacts import prune  # noqa: E402

FORMAT, VERSION = 'tsgui-experiment', 1


def load(path):
    with open(path, encoding='utf-8') as f:
        o = json.load(f)
    if not isinstance(o, dict) or o.get('format') != FORMAT:
        raise SystemExit(f'{path}: not a GUI export (format {o.get("format") if isinstance(o, dict) else None!r})')
    if not isinstance(o.get('version'), int) or o['version'] > VERSION:
        raise SystemExit(f'{path}: version {o.get("version")} is newer than this script ({VERSION})')
    return o


def check_dataset(o):
    d = o.get('dataset') or {}
    if d.get('user') and d.get('sha256'):
        local = runs.dataset_table.user().get(d['name'], {}).get('sha256')
        if local is None:
            raise SystemExit(f'dataset {d["name"]} was uploaded on the exporting machine; upload the same CSV here first')
        if local != d['sha256']:
            print(f'warning: dataset {d["name"]} differs from the exported one (SHA-256 mismatch)', file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--no_gpu', action='store_true')
    p.add_argument('--keep_going', action='store_true')
    p.add_argument('--keep_artifacts', action='store_true')
    p.add_argument('--graph_dir', default=os.path.join(ROOT, 'gui_state', 'graphs'))
    a = p.parse_args(argv)
    o = load(a.file)
    check_dataset(o)
    try:
        n = runs.normalize(o.get('cfg'))
    except runs.ConfigError as e:
        raise SystemExit(f'{a.file}: {e}')
    if n['variant'] == 'graph' and not a.dry_run:
        runs.write_spec(n, a.graph_dir)
    done = runs.finished(ROOT)
    todo = [r for r in runs.build_runs(n, a.no_gpu, a.graph_dir) if not runs.lookup(r['mid'], done)]
    print(f'{len(todo)} runs to do')
    failed = []
    for i, r in enumerate(todo, 1):
        cmd = [sys.executable] + r['argv']
        print(f'[{i}/{len(todo)}] {r["mid"]}', flush=True)
        if a.dry_run:
            print('  ' + ' '.join(cmd[1:]))
            continue
        code = subprocess.run(cmd, cwd=ROOT).returncode
        if code == 0 and not a.keep_artifacts:
            prune(r['argv'])
        if code:
            failed.append(r['mid'])
            if not a.keep_going:
                raise SystemExit(f'failed: {r["mid"]}')
    if failed:
        print('failed runs:\n  ' + '\n  '.join(failed))
    return len(todo)


if __name__ == '__main__':
    main()

"""Disk housekeeping for batch runs: after a run has finished, its checkpoint and its pred/true arrays are not
read again (scores live in result_long_term_forecast.txt and results/<setting>/metrics.npy). The GUI keeps
its own runs' pred/true for the forecast view and does not use this.
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setting_prefix(cmd):
    """`<task>_<model_id>_<model>_<data>_` from a run.py argv: the start of TSLib's setting name."""
    get = lambda flag: cmd[cmd.index(flag) + 1]
    return f"{get('--task_name')}_{get('--model_id')}_{get('--model')}_{get('--data')}_"


def prune(cmd, root=ROOT, keep_preds=False):
    """Delete checkpoints/<setting>/ and (unless keep_preds) results/<setting>/{pred,true,q_lo,q_hi}.npy (the last
    two from models/Prob.py). Returns bytes freed."""
    prefix, freed = setting_prefix(cmd), 0
    for folder in Path(root, 'checkpoints').glob(prefix + '*'):
        freed += sum(f.stat().st_size for f in folder.rglob('*') if f.is_file())
        shutil.rmtree(folder)
    if not keep_preds:
        for folder in Path(root, 'results').glob(prefix + '*'):
            for name in ('pred.npy', 'true.npy', 'q_lo.npy', 'q_hi.npy'):
                f = folder / name
                if f.exists():
                    freed += f.stat().st_size
                    os.remove(f)
    return freed

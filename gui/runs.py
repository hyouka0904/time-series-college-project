"""What the GUI runs: graph config -> run.py arguments, log parsing, result lookup.

Kept free of torch so the GUI and its tests start without the training stack.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'dwt_vs_cnn'))
sys.path.insert(1, os.path.join(ROOT, 'scripts'))
sys.path.insert(2, ROOT)
from run_matrix import BACKBONES, VARIANTS  # noqa: E402
import dataset_table  # noqa: E402  (built-in + uploaded datasets)
from layers import graph_spec  # noqa: E402  (pure Python)

RESULT_FILE = 'result_long_term_forecast.txt'
WAVELETS = ('db2', 'haar', 'db4', 'sym4')
DEFAULTS = dict(d_model=512, e_layers=2, wavelet='db2', cnn_kernel=4, cnn_freeze=False)
# training settings of the experiment matrix (scripts/dwt_vs_cnn/run_matrix.py); other values get a tag, or a quick
# 1-epoch GUI test would share its model_id with the real run (and be counted as it, or block it)
TRAIN_DEFAULTS = dict(epochs=10, batch_size=32, lr=1e-4, patience=3)

EPOCH_RE = re.compile(r'Epoch: (\d+), Steps: \d+ \| Train Loss: ([-\d.eE]+) Vali Loss: ([-\d.eE]+) Test Loss: ([-\d.eE]+)')
ITER_RE = re.compile(r'iters: (\d+), epoch: (\d+)')
METRIC_RE = re.compile(r'mse:([-\d.eE]+), mae:([-\d.eE]+)')
PROB_RE = re.compile(r'crps:([-\d.eE]+), cov(\d+):([-\d.eE]+)')   # models/Prob.py runs
PROB_HEADS = {'quantile': 'q', 'gaussian': 'g', 'student_t': 't'}  # --prob_head -> tag letter
POINT = '點預測'
SETTING_RE = re.compile(r'>>>>>>>testing : (\S+?)<{3,}')


class ConfigError(ValueError):
    """The graph asks for something run.py cannot do (yet)."""


def _num(v, name, kind=int, lo=None, hi=None):
    try:
        x = kind(v)
    except (TypeError, ValueError):
        raise ConfigError(f'{name} 要是數字，收到 {v!r}')
    if kind is int and isinstance(v, float) and v != int(v):
        raise ConfigError(f'{name} 要是整數，收到 {v!r}')
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ConfigError(f'{name} 超出範圍 {lo}…{hi}：{v!r}')
    return x


def meta():
    """Dataset / backbone tables for the frontend."""
    ds = {}
    for k in dataset_table.table():
        s = dataset_table.spec(k)
        ds[k] = {'channels': s['channels'], 'seq_len': s['seq_len'], 'pred_lens': s['pred_lens'], 'user': s['user'],
                 'period': s['period'], 'rows': s['rows'], 'target': s['target'] if s['user'] else None,
                 'sha256': dataset_table.user()[k].get('sha256') if s['user'] else None,
                 'available': os.path.exists(dataset_table.path(k))}
    return {
        'datasets': ds,
        'backbones': BACKBONES,
        'variants': list(VARIANTS),
        'wavelets': list(WAVELETS),
    }


def normalize(cfg):
    """Validate the config the frontend derives from a graph and return a flat, safe dict.

    Only values checked here reach the command line, so nothing the browser sends is passed through raw.
    With cfg['graph'] (the node graph) the structure comes from the graph itself (layers/graph_spec.py):
    graphs that match a fixed wrapper run as that wrapper, everything else runs as models/Graph.py.
    Without it, the older flat fields (variant, models, dwt, cnn, bb) are used.
    """
    if not isinstance(cfg, dict):
        raise ConfigError('缺少設定')
    ds, tr, bb = cfg.get('ds') or {}, cfg.get('tr') or {}, cfg.get('bb') or {}
    if ds.get('data') not in dataset_table.table():
        raise ConfigError(f'不認得的資料集：{ds.get("data")!r}')
    if cfg.get('graph') is not None:
        return _from_graph(cfg, ds, tr)
    variant = cfg.get('variant')
    if variant not in VARIANTS:
        raise ConfigError(f'不認得的變體：{variant!r}')
    models = cfg.get('models') or []
    if len(set(models)) != 1:
        raise ConfigError('各頻段使用不同 backbone 要連同圖形（graph）一起送')
    if models[0] not in BACKBONES:
        raise ConfigError(f'不支援的 backbone：{models[0]!r}')
    if cfg.get('tools'):
        raise ConfigError('有形狀工具節點時要連同圖形（graph）一起送')
    if str(bb.get('out', 'auto')).strip() != 'auto':
        raise ConfigError('backbone 輸出長度不是 auto 時要連同圖形（graph）一起送')
    n = dict(_common(ds, tr), variant=variant, backbone=models[0],
             d_model=_num(bb.get('d_model', 512), 'd_model', int, 1, 8192),
             e_layers=_num(bb.get('e_layers', 2), 'e_layers', int, 1, 64),
             wavelet='db2', cnn_kernel=4, cnn_freeze=False)
    if variant.startswith('dwt'):
        dwt = cfg.get('dwt') or {}
        if dwt.get('wavelet', 'db2') not in WAVELETS:
            raise ConfigError(f'不支援的 wavelet：{dwt.get("wavelet")!r}')
        if _num(dwt.get('level', 1), 'level', int) != 1:
            raise ConfigError('多層分解尚未支援')
        n['wavelet'] = dwt.get('wavelet', 'db2')
    if variant.startswith('cnn'):
        cnn = cfg.get('cnn') or {}
        n['cnn_kernel'] = _num(cnn.get('kernel', 4), 'kernel', int, 2, 64)
        if n['cnn_kernel'] % 2:
            raise ConfigError('CNN kernel 必須是偶數')
        n['cnn_freeze'] = cnn.get('freeze') in ('是', True, 1, '1')
        if cnn.get('init', 'db2') == 'db2' and n['cnn_kernel'] != 4:
            raise ConfigError('從 db2 初始化時 CNN kernel 必須是 4；其他 kernel 請用 random')
    return n


def _common(ds, tr):
    preds = ds.get('pred') or []
    if not preds:
        raise ConfigError('至少要勾一個預測長度')
    seeds = str(tr.get('seeds', '')).split()
    if not seeds:
        raise ConfigError('至少要一個 seed')
    if ds.get('features', 'M') not in ('M', 'MS'):
        raise ConfigError('features 只能是 M 或 MS')
    prob = tr.get('prob', POINT) or POINT
    if prob != POINT and prob not in PROB_HEADS:
        raise ConfigError(f'不認得的預測型式：{prob!r}')
    n = dict(
        ds=ds['data'], features=ds.get('features', 'M'),
        seq_len=_num(ds.get('seq_len'), 'seq_len', int, 4, 10000),
        preds=sorted({_num(p, 'pred_len', int, 1, 10000) for p in preds}),
        epochs=_num(tr.get('epochs', 10), 'epochs', int, 1, 1000),
        batch_size=_num(tr.get('bs', 32), 'batch size', int, 1, 4096),
        lr=_num(tr.get('lr', 1e-4), 'learning rate', float, 1e-8, 1.0),
        patience=_num(tr.get('patience', 3), 'patience', int, 1, 1000),
        seeds=[_num(s, 'seed', int, 0, 2**31 - 1) for s in seeds],
        prob=None if prob == POINT else prob,
    )
    rows = dataset_table.spec(n['ds'])['rows']
    if rows:  # uploaded data: TSLib's 70/10/20 split must leave a window in every split
        train, test = int(rows * 0.7), int(rows * 0.2)
        for pl in n['preds']:
            if train - n['seq_len'] - pl < 1 or test - pl < 1:
                raise ConfigError(f'{n["ds"]} 只有 {rows} 列：seq_len={n["seq_len"]}、pred_len={pl} 切 70/10/20 後沒有完整視窗')
    return n


def _from_graph(cfg, ds, tr):
    n = _common(ds, tr)
    try:
        spec = graph_spec.clean(cfg['graph'])
        graph_spec.check(spec, n['seq_len'], dataset_table.spec(n['ds'])['channels'], n['preds'], n['features'] == 'MS')
    except graph_spec.SpecError as e:
        raise ConfigError(str(e))
    st = graph_spec.standard(spec)
    if st:
        n.update(st)
        return n
    models = sorted({x['p']['model'] for x in spec['nodes'] if x['type'] == 'backbone'})
    n.update(variant='graph', backbone=models[0] if len(models) == 1 else 'Mixed', d_model=DEFAULTS['d_model'],
             e_layers=DEFAULTS['e_layers'], wavelet='db2', cnn_kernel=4, cnn_freeze=False,
             spec=spec, spec_hash=graph_spec.spec_hash(spec))
    return n


def spec_path(n, graph_dir):
    return os.path.join(os.path.abspath(graph_dir), n['spec_hash'] + '.json')


def write_spec(n, graph_dir):
    """Store the spec of a graph-model config where run.py will read it; returns the path."""
    path = spec_path(n, graph_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(n['spec'], f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    return path


def tag(n):
    """Short label for settings that differ from the experiment matrix defaults; '' when none."""
    parts = [f'g{n["spec_hash"][:8]}'] if n['variant'] == 'graph' else []
    if n['wavelet'] != DEFAULTS['wavelet']:
        parts.append(n['wavelet'])
    if n['cnn_kernel'] != DEFAULTS['cnn_kernel']:
        parts.append(f'k{n["cnn_kernel"]}')
    if n['cnn_freeze']:
        parts.append('frz')
    if n['d_model'] != DEFAULTS['d_model']:
        parts.append(f'dm{n["d_model"]}')
    if n['e_layers'] != DEFAULTS['e_layers']:
        parts.append(f'el{n["e_layers"]}')
    if n['features'] != 'M':
        parts.append(n['features'].lower())
    if n['epochs'] != TRAIN_DEFAULTS['epochs']:
        parts.append(f'ep{n["epochs"]}')
    if n['batch_size'] != TRAIN_DEFAULTS['batch_size']:
        parts.append(f'bs{n["batch_size"]}')
    if n['lr'] != TRAIN_DEFAULTS['lr']:
        parts.append('lr' + f'{n["lr"]:.10f}'.rstrip('0'))  # no exponent: '-' separates tags
    if n['patience'] != TRAIN_DEFAULTS['patience']:
        parts.append(f'pat{n["patience"]}')
    if n.get('prob'):
        parts.append('p' + PROB_HEADS[n['prob']])
    return '-'.join(parts)


# DataLoader workers per run, as run_matrix.py: run.py's default 10 runs out of RAM with several slots
NUM_WORKERS = 4


def build_runs(n, no_gpu=False, graph_dir=None):
    """One entry per (pred_len, seed): model_id and the run.py arguments (without the interpreter).

    Graph-model configs point at <graph_dir>/<spec hash>.json; write it with write_spec() before running.
    """
    d = dataset_table.spec(n['ds'])
    root, file, data, ch = d['root'], d['file'], d['data'], d['channels']
    t = tag(n)
    out = []
    for seed in n['seeds']:
        for pl in n['preds']:
            mid = f'{n["ds"]}_{n["seq_len"]}_{pl}_{n["backbone"]}_{n["variant"]}_s{seed}' + (f'_cfg-{t}' if t else '')
            argv = ['-u', 'run.py', '--task_name', 'long_term_forecast', '--is_training', '1',
                    '--root_path', root, '--data_path', file, '--data', data, '--features', n['features'],
                    '--model_id', mid, '--seq_len', str(n['seq_len']), '--label_len', str(n['seq_len'] // 2),
                    '--pred_len', str(pl), '--enc_in', str(ch), '--dec_in', str(ch),
                    '--c_out', str(1 if n['features'] == 'MS' else ch),
                    '--d_model', str(n['d_model']), '--e_layers', str(n['e_layers']), '--d_layers', '1', '--factor', '3',
                    '--batch_size', str(n['batch_size']), '--train_epochs', str(n['epochs']),
                    '--patience', str(n['patience']), '--learning_rate', str(n['lr']),
                    '--seed', str(seed), '--des', 'Exp', '--itr', '1', '--num_workers', str(NUM_WORKERS)]
            if n['variant'] == 'graph':
                argv += ['--model', 'Graph', '--graph_spec', spec_path(n, graph_dir or os.path.join(ROOT, 'gui_state', 'graphs'))]
            else:
                extra = VARIANTS[n['variant']]
                argv += ['--model', n['backbone']] if extra is None else extra + ['--backbone_model', n['backbone']]
            if n.get('prob'):  # the same model inside models/Prob.py's distribution head
                i = argv.index('--model') + 1
                argv[i:i + 1] = ['Prob', '--prob_model', argv[i], '--prob_head', n['prob']]
            if n['wavelet'] != 'db2':
                argv += ['--wavelet', n['wavelet']]
            if n['variant'].startswith('cnn'):
                argv += ['--cnn_kernel', str(n['cnn_kernel'])] + (['--cnn_freeze', '1'] if n['cnn_freeze'] else [])
            if d['user']:  # built-in custom sets use run.py's defaults (target OT, freq h)
                # one token: a column named like '-x' must not look like an option to argparse
                argv += [f'--target={d["target"]}', '--freq', d['freq']]
            if no_gpu:
                argv.append('--no_use_gpu')
            out.append({'mid': mid, 'pl': pl, 's': seed, 'argv': argv})
    return out


def baseline_runs(names, no_gpu=False):
    """One scripts/baselines.py run per dataset (Naive / SNaive / Mean on every standard horizon)."""
    table = dataset_table.table()
    out = []
    for name in dict.fromkeys(names):  # drop duplicates, keep order
        if name not in table:
            raise ConfigError(f'不認得的資料集：{name!r}')
        out.append({'mid': f'baselines_{name}', 'pl': 0, 's': 0, 'argv': ['-u', 'scripts/baselines.py', '--datasets', name]})
    return out


def finished(root=ROOT):
    """model_id -> (mse, mae) for every run in the result file."""
    path = os.path.join(root, RESULT_FILE)
    res, current = {}, None
    if not os.path.exists(path):
        return res
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('long_term_forecast_'):
                current = line
                continue
            m = METRIC_RE.search(line)
            if m and current:
                res[current] = (float(m[1]), float(m[2]))
                current = None
    return res


def lookup(mid, done):
    """Result of model_id `mid` in finished() output, or None. Matches the setting prefix exactly."""
    prefix = f'long_term_forecast_{mid}_'
    hit = None
    for setting, metrics in done.items():
        if setting.startswith(prefix) and not setting[len(prefix):].startswith('cfg-'):
            hit = (setting, metrics)
    return hit


def summary(root=ROOT):
    """Mean test MSE per dataset / backbone / variant over horizons and seeds (untagged runs only)."""
    # baselines.py runs (Naive / SNaive / Mean, variant base, seed 0) come out as their own backbones
    pat = re.compile(r'^long_term_forecast_([A-Za-z0-9]+)_\d+_\d+_([A-Za-z]+)_(dwt_nonorm|cnn_rand|plain|base|norm|dwt|cnn)_s\d+_(?!cfg-)')
    acc = {}
    for setting, (mse, _) in finished(root).items():
        m = pat.match(setting)
        if m:
            acc.setdefault(m[1], {}).setdefault(m[2], {}).setdefault(m[3], []).append(mse)
    return {ds: {bb: {v: round(sum(x) / len(x), 4) for v, x in vs.items()} for bb, vs in bbs.items()} for ds, bbs in acc.items()}


RECORD_RE = re.compile(r'^long_term_forecast_([A-Za-z0-9]+)_(\d+)_(\d+)_([A-Za-z]+)_'
                       r'(dwt_nonorm|cnn_rand|plain|base|norm|dwt|cnn)_s(\d+)_(?!cfg-)')
BASELINE_BBS = ('Naive', 'SNaive', 'Mean')


def compare(a, b, root=ROOT):
    """Mean test MSE of variant `a` and of reference `b` per dataset / backbone, over matched runs only.

    b is a variant (pairs share dataset, seq_len, pred_len, backbone and seed) or 'SNaive' (pairs share dataset,
    seq_len and pred_len with the SNaive baseline). Returns {dataset: {backbone: [mean_b, mean_a, pairs]}};
    Naive / Mean appear as backbones against SNaive. Averaging each side over different horizons would make a
    model that only ran the short horizons look better than it is.
    """
    recs = []
    for setting, (mse, _) in finished(root).items():
        m = RECORD_RE.match(setting)
        if m:
            recs.append((m[1], int(m[2]), int(m[3]), m[4], m[5], int(m[6]), mse))
    acc = {}
    if b == 'SNaive':
        ref = {(ds, sl, pl): mse for ds, sl, pl, bb, v, _, mse in recs if bb == 'SNaive' and v == 'base'}
        for ds, sl, pl, bb, v, seed, mse in recs:
            want = 'base' if bb in BASELINE_BBS else a
            if bb != 'SNaive' and v == want and (ds, sl, pl) in ref:
                acc.setdefault(ds, {}).setdefault(bb, []).append((ref[(ds, sl, pl)], mse))
    else:
        idx = {(ds, sl, pl, bb, seed, v): mse for ds, sl, pl, bb, v, seed, mse in recs if bb not in BASELINE_BBS}
        for (ds, sl, pl, bb, seed, v), mse in idx.items():
            if v == a and (ds, sl, pl, bb, seed, b) in idx:
                acc.setdefault(ds, {}).setdefault(bb, []).append((idx[(ds, sl, pl, bb, seed, b)], mse))
    return {ds: {bb: [round(sum(p[0] for p in ps) / len(ps), 4), round(sum(p[1] for p in ps) / len(ps), 4), len(ps)]
                 for bb, ps in bbs.items()} for ds, bbs in acc.items()}


def forecast(setting, sample, channel, root=ROOT):
    """pred / true of one test window from results/<setting>/."""
    import numpy as np
    d = os.path.join(root, 'results', setting)
    if os.path.sep in setting or setting.startswith('.') or not os.path.isdir(d):
        raise FileNotFoundError(setting)
    pred = np.load(os.path.join(d, 'pred.npy'), mmap_mode='r')
    true = np.load(os.path.join(d, 'true.npy'), mmap_mode='r')
    sample = max(0, min(int(sample), pred.shape[0] - 1))
    channel = max(0, min(int(channel), pred.shape[2] - 1))
    out = {'pred': [round(float(v), 5) for v in pred[sample, :, channel]],
           'true': [round(float(v), 5) for v in true[sample, :, channel]],
           'samples': int(pred.shape[0]), 'channels': int(pred.shape[2]), 'sample': sample, 'channel': channel}
    if os.path.exists(os.path.join(d, 'q_lo.npy')):  # probabilistic run: central interval
        lo = np.load(os.path.join(d, 'q_lo.npy'), mmap_mode='r')
        hi = np.load(os.path.join(d, 'q_hi.npy'), mmap_mode='r')
        out['lo'] = [round(float(v), 5) for v in lo[sample, :, channel]]
        out['hi'] = [round(float(v), 5) for v in hi[sample, :, channel]]
        pm = os.path.join(d, 'prob_metrics.npy')
        if os.path.exists(pm):
            m = np.load(pm)
            out['interval'] = [float(m[3]), float(m[4])]
    return out


def traits(name, cache_dir):
    """scripts/data_traits.py characteristics of one dataset, cached under cache_dir by file size and time."""
    if name not in dataset_table.table():
        raise KeyError(name)
    path = dataset_table.path(name)
    st = os.stat(path)  # FileNotFoundError when the dataset is not downloaded
    key = f'{name}-{st.st_size}-{int(st.st_mtime)}'
    cache = os.path.join(cache_dir, key + '.json')
    if os.path.exists(cache):
        with open(cache, encoding='utf-8') as f:
            return json.load(f)
    import data_traits  # numpy / pandas, loaded on first use
    t = data_traits.traits(name)
    os.makedirs(cache_dir, exist_ok=True)
    import threading
    tmp = f'{cache}.{os.getpid()}-{threading.get_ident()}.tmp'  # two requests for one dataset must not share it
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(t, f)
    os.replace(tmp, cache)
    return t


def dataset_sample(name, column, start, length, root=ROOT):
    """A slice of one column of a dataset CSV (for the wavelet view)."""
    import csv
    if name not in dataset_table.table():
        raise KeyError(name)
    s = dataset_table.spec(name)
    path = os.path.join(root, s['root'], s['file'])
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    start, length = max(0, int(start)), max(8, min(int(length), 4096))
    with open(path, newline='', encoding='utf-8') as f:
        rd = csv.reader(f)
        header = next(rd)
        cols = header[1:]
        col = column if column in cols else cols[-1]
        idx = header.index(col)
        vals = []
        for i, row in enumerate(rd):
            if i < start:
                continue
            if len(vals) >= length:
                break
            try:
                vals.append(float(row[idx]))
            except (ValueError, IndexError):
                vals.append(vals[-1] if vals else 0.0)
    return {'columns': cols, 'column': col, 'start': start, 'values': vals}

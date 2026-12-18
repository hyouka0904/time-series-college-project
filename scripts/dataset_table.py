"""Dataset table shared by run_matrix.py, baselines.py, data_traits.py and the GUI.

Built-in datasets come from run_matrix.DATASETS. User datasets are CSV files uploaded through the GUI (or
copied by hand) into dataset/user/ and listed in dataset/user/index.json; they run as TSLib's `custom` data
(70/10/20 split, first column `date`, target = the column named in the index, last column by default).

Pure Python apart from pandas (loaded only to check an uploaded CSV), so the GUI starts without torch.
"""
import io
import json
import os
import re
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'dwt_vs_cnn'))
from run_matrix import DATASETS as BUILTIN  # noqa: E402

USER_DIR = os.path.join(ROOT, 'dataset', 'user')   # tests point this at a temporary folder
NAME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9]{0,31}$')  # goes into model_id, which collect_results.py parses
MAX_ROWS, MAX_COLS = 2_000_000, 2000
# TSLib time-feature frequency codes (utils/timefeatures.py) by sampling interval in seconds
FREQS = [(1, 's'), (60, 't'), (3600, 'h'), (86400, 'd'), (7 * 86400, 'w'), (28 * 86400, 'm'), (365 * 86400, 'a')]


_LOCK = threading.Lock()  # the GUI server is threaded: index.json is read-modify-written


class DatasetError(ValueError):
    """An uploaded file or name that cannot be used."""


def _index_path():
    return os.path.join(USER_DIR, 'index.json')


def _read_index():
    try:
        with open(_index_path(), encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_index(idx):
    os.makedirs(USER_DIR, exist_ok=True)
    tmp = _index_path() + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _index_path())


def user():
    """name -> entry of every user dataset (see add())."""
    return {k: v for k, v in _read_index().items() if k != '_removed'}


def spec(name):
    """Everything a run needs to know about dataset `name` as a dict; KeyError if unknown."""
    if name in BUILTIN:
        root, file, data, ch, sl, ll, pls = BUILTIN[name]
        period = BUILTIN_PERIODS.get(name)
        return dict(name=name, root=root, file=file, data=data, channels=ch, seq_len=sl, label_len=ll,
                    pred_lens=list(pls), target='OT', freq='h' if data == 'custom' else None, period=period,
                    rows=None, user=False)
    e = user()[name]
    return dict(name=name, root=os.path.abspath(USER_DIR) + os.sep, file=e['file'], data='custom',
                channels=e['channels'], seq_len=e['seq_len'], label_len=e['seq_len'] // 2, pred_lens=e['pred_lens'],
                target=e['target'], freq=e['freq'], period=e['period'], rows=e['rows'], user=True)


def table():
    """name -> (root, file, --data, channels, seq_len, label_len, pred_lens), built-in and user datasets."""
    out = dict(BUILTIN)
    for name in user():
        s = spec(name)
        out[name] = (s['root'], s['file'], 'custom', s['channels'], s['seq_len'], s['label_len'], s['pred_lens'])
    return out


def path(name):
    s = spec(name)
    return os.path.join(ROOT, s['root'], s['file'])


# Seasonal period in steps (the daily cycle below a day, else week / year). ILI is weekly: 52 > seq_len 36.
BUILTIN_PERIODS = {'ETTh1': 24, 'ETTh2': 24, 'ETTm1': 96, 'ETTm2': 96, 'Exchange': 7, 'Weather': 144,
                   'ILI': 52, 'ECL': 24, 'Traffic': 24}


def infer_freq(seconds):
    """TSLib freq code and seasonal period (in steps) for a sampling interval in seconds."""
    code = 's'
    for s, c in FREQS:
        if seconds >= s * 0.9:
            code = c
    if seconds < 86400 * 0.9:
        period = max(2, round(86400 / seconds))      # one day
    elif seconds < 7 * 86400 * 0.9:
        period = 7                                    # one week of days
    elif seconds < 28 * 86400 * 0.9:
        period = 52                                   # one year of weeks
    else:
        period = 12                                   # one year of months
    return code, period


def default_pred_lens(train_rows, test_rows, seq_len):
    """The usual horizons that leave at least one test window and one training window."""
    ok = [p for p in (96, 192, 336, 720) if test_rows - p >= 1 and train_rows - seq_len - p >= 1]
    return ok or sorted(p for p in (6, 12, 24, 36, 48, 60) if test_rows - p >= 1 and train_rows - seq_len - p >= 1)[-4:]


def add(name, text, target=None, seq_len=None):
    """Check CSV text and store it as dataset `name`; returns its index entry.

    The file must have a first column `date` that parses as timestamps in increasing order and at least one
    numeric column; non-numeric columns are refused rather than dropped so nothing changes silently.
    """
    import pandas as pd
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise DatasetError('名稱只能用英文字母開頭，後面接英數字，最多 32 字（會出現在 model_id 裡）')
    if name in BUILTIN:
        raise DatasetError(f'{name} 是內建資料集的名稱')
    if not isinstance(text, str) or not text.strip():
        raise DatasetError('檔案是空的')
    text = text.lstrip('\ufeff')  # Excel writes a BOM, which would rename the first column
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as e:  # pandas raises several parser errors
        raise DatasetError(f'讀不了 CSV：{e}')
    if df.shape[1] < 2 or df.columns[0] != 'date':
        raise DatasetError('第一欄要叫 date，後面至少一欄數值')
    if len(df) > MAX_ROWS or df.shape[1] - 1 > MAX_COLS:
        raise DatasetError(f'太大：最多 {MAX_ROWS} 列、{MAX_COLS} 欄')
    if df.columns.duplicated().any():
        raise DatasetError('欄名重複')
    try:
        import warnings
        with warnings.catch_warnings():  # dateutil fallback warning for unusual formats
            warnings.simplefilter('ignore', UserWarning)
            dates = pd.to_datetime(df['date'])
    except Exception:
        raise DatasetError('date 欄有無法解析的時間')
    if dates.isna().any():
        raise DatasetError('date 欄有空值')
    steps = dates.diff().dt.total_seconds().iloc[1:]
    if len(steps) == 0 or (steps <= 0).any():
        raise DatasetError('date 要嚴格遞增（沒有重複時間）')
    values = df.iloc[:, 1:]
    bad = [c for c in values.columns if not pd.api.types.is_numeric_dtype(values[c])]
    if bad:
        raise DatasetError(f'這些欄不是數值：{", ".join(map(str, bad[:5]))}')
    if values.isna().any().any():
        raise DatasetError('數值欄有空值，請先補值')
    target = target or str(values.columns[-1])
    if target not in values.columns:
        raise DatasetError(f'找不到目標欄 {target!r}')
    if target == 'date':
        raise DatasetError('目標欄不能叫 date')
    freq, period = infer_freq(float(steps.median()))
    rows = len(df)
    train, test = int(rows * 0.7), int(rows * 0.2)
    seq_len = int(seq_len or (96 if train >= 96 * 4 else max(8, train // 8)))
    if not 4 <= seq_len <= 10000:
        raise DatasetError("seq_len 要在 4…10000")
    pls = default_pred_lens(train, test, seq_len)
    if not pls:
        raise DatasetError(f'資料太短：{rows} 列切 70/10/20 後放不下 seq_len={seq_len} 加任何預測長度')
    import hashlib
    body = text if text.endswith('\n') else text + '\n'
    digest = hashlib.sha256(body.encode('utf-8')).hexdigest()
    entry = dict(file=f'{name}.csv', sha256=digest,
                 channels=int(values.shape[1]), rows=rows, target=target, freq=freq,
                 period=period, seq_len=seq_len, pred_lens=pls, start=str(dates.iloc[0]), end=str(dates.iloc[-1]),
                 interval_s=float(steps.median()), columns=[str(c) for c in values.columns[:50]])
    with _LOCK:
        return _store(name, body, entry)


def _store(name, body, entry):
    idx = _read_index()
    old = idx.get(name) or idx.get('_removed', {}).get(name) and {'sha256': idx['_removed'][name]}
    if old and old.get('sha256') != entry['sha256']:
        # runs are matched by model_id, which holds only the name: new data under an old name would be
        # shown with the old data's results
        raise DatasetError(f'已經有叫 {name} 的資料集，內容不同；請換一個名稱（同名的結果會被當成這份資料的結果）')
    os.makedirs(USER_DIR, exist_ok=True)
    tmp = os.path.join(USER_DIR, f'.{name}.csv.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        f.write(body)
    os.replace(tmp, os.path.join(USER_DIR, entry['file']))
    idx[name] = entry
    idx.get('_removed', {}).pop(name, None)
    _write_index(idx)
    return entry


def remove(name):
    """Delete a user dataset. Its hash stays in index.json (`_removed`), so the name cannot come back with other
    data while the result file still holds runs of the old one; the same file can be uploaded again."""
    with _LOCK:
        _remove_locked(name)


def _remove_locked(name):
    idx = _read_index()
    if name not in idx or name == '_removed':
        raise KeyError(name)
    e = idx.pop(name)
    idx.setdefault('_removed', {})[name] = e.get('sha256')
    try:
        os.remove(os.path.join(USER_DIR, e['file']))
    except FileNotFoundError:
        pass
    _write_index(idx)

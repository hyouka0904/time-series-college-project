"""Generate the local benchmark tables from completed runs, not intermediate test losses."""
import argparse
import csv
import math
import re
import shlex
from pathlib import Path

from paper_forecasts import CASES, command as paper_command
from replay_forecasts import MODELS
from zero_shot_replay import MODELS as ZERO, command as zero_command

ROOT = Path(__file__).resolve().parents[1]
# Dataset, history, horizon, MSE, MAE. Different tasks and normalizations stay separate.
REFERENCES = {
    'DLinear': ('ETTh1', 336, 96, .375, .399),
    'iTransformer': ('ETTh1', 96, 96, .386, .405),
    'TSMixer': ('ETTm2', 512, 96, .163, .252),
    'TimeXer': ('ETTh1', 96, 96, .382, .403),
    'TimeMixer': ('ETTh1', 96, 96, .375, .400),
    'SegRNN': ('ETTh1', 720, 96, .341, .376),
    'Koopa': ('ETTh1', 96, 48, .336, .377),
    'MultiPatchFormer': ('ETTh1', 96, 96, .378, .389),
    'WPMixer': ('ETTh1', 512, 96, .347, .383),
    'MSGNet': ('ETTh1', 96, 96, .390, .411),
    'TimeFilter': ('ETTh1', 96, 96, .370, .394),
    'PatchTST': ('ETTh1', 336, 96, .375, .399),
}
TASKS = {
    'long_term_forecast': ['TimeXer', 'TimeMixer', 'PatchTST'],
    'short_term_forecast': ['TimesNet', 'Nonstationary_Transformer', 'FEDformer'],
    'imputation': ['TimesNet', 'Nonstationary_Transformer', 'Autoformer'],
    'classification': ['TimesNet', 'Nonstationary_Transformer', 'Informer', 'MambaSingleLayer'],
    'anomaly_detection': ['TimesNet', 'FEDformer', 'Autoformer', 'KANAD'],
}
TITLES = {
    'long_term_forecast': '長期預測 · ETTh1 多變量 96 → 96',
    'short_term_forecast': '短期預測 · M4 Weekly 26 → 13',
    'imputation': '填補 · ETTh1 長度 96，遮罩率 12.5%',
    'classification': '分類 · JapaneseVowels',
    'anomaly_detection': '異常偵測 · MSL',
    'zero': '零樣本預測 · ETTh1 油溫單變量 512 → 96',
    'paper': '個別論文設定',
    'forecast': '其餘上游模型 · ETTh1 多變量',
    'lookback': '回看視窗搜尋 · ETTh1 多變量，預測 96 步',
}


def targets():
    for task, names in TASKS.items():
        for model in names:
            folder = 'holdout' if task == 'classification' else 'replay'
            yield task, model, f'{folder}/{task}_{model}'
    for group, models in [('zero', ZERO), ('paper', CASES), ('forecast', MODELS)]:
        for model in models:
            if group == 'paper' and model == 'PatchTST':
                continue
            yield group, model, f'{group}/{model}'
    for model, lens in [('DLinear', [96]), ('TimeMixer', [336]), ('PatchTST', [96, 336])]:
        for length in lens:
            yield 'lookback', model, f'lookback/{model}_{length}'


def read_result(path, group, model):
    if not path.exists():
        return None
    log = path.read_text(errors='replace')
    # Exclude legacy classification results selected on TEST.
    if group == 'classification' and 'Test Acc:' in log:
        raise ValueError(f'Legacy TEST selection in {path}')
    if 'Traceback (most recent call last)' in log:
        return None
    fields = {
        'classification': {'accuracy': r'^accuracy:'},
        'short_term_forecast': {'smape': r'^sMAPE: '},
        'anomaly_detection': {'adjusted_f1': r'F-score : ', 'raw_f1': r'raw F1: '},
    }.get(group, {'mse': r'^mse:', 'mae': r', mae:'})
    result = dict(group=group, model=model)
    for key, marker in fields.items():
        values = re.findall(marker + r'([0-9.eE+-]+)', log, re.M)
        if not values:
            return None
        result[key] = float(values[-1])
        if not math.isfinite(result[key]):
            raise ValueError(f'Invalid metric in {path}')
    first = shlex.split(log.splitlines()[0])
    if len(first) >= 3 and Path(first[2]).name == 'run.py':
        cmd = first[3:]
    elif group == 'paper':
        cmd = paper_command(model)[3:]
    elif group == 'zero':
        cmd = zero_command(model)[3:]
    else:
        raise ValueError(f'Missing command in {path}')
    if '--model' not in cmd or cmd[cmd.index('--model') + 1] != model:
        raise ValueError(f'Unexpected model in {path}')
    result['arguments'] = shlex.join(cmd)
    for key, default in [('seq_len', 96), ('pred_len', 96), ('seed', 2021), ('batch_size', 32)]:
        flag = '--' + key
        result[key] = int(cmd[cmd.index(flag) + 1]) if flag in cmd else default
    if group == 'classification':
        result.update(seq_len=29, pred_len=0)
    if group == 'short_term_forecast':
        result.update(seq_len=26, pred_len=13)
    if group == 'anomaly_detection':
        result['pred_len'] = 0
    vals = re.findall(r'Vali Loss: ([0-9.eE+-]+)', log)
    if vals and 'mse' in result and group != 'imputation' and model != 'SegRNN':
        result['validation'] = min(map(float, vals))
    return result


def table(headers, rows):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in [headers, ['---'] * len(headers), *rows])


def generate(src, dest):
    rows, missing = [], []
    for group, model, key in targets():
        row = read_result(src / (key + '.log'), group, model)
        if row is None:
            missing.append(key)
        else:
            rows.append(row)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / 'scores.csv').open('w', newline='') as stream:
        keys = 'group model seq_len pred_len seed batch_size mse mae validation smape accuracy adjusted_f1 raw_f1 arguments'.split()
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    count = len({r['model'] for r in rows})
    text = ['# 論文與上游評測紀錄', f'已取得 **{count}/41** 個上游模型的有效測試分數。'
            '每列為一次執行。[完整參數和數值](scores.csv) · [論文及元件索引](model_audit.md) · [重跑方法](replay_guide.md)',
            '## 同資料集、輸入和輸出長度的論文對照',
            '欄位依序為 MSE / MAE。差值為本機減論文，負值表示本機誤差較低。'
            '僅比較同一目標與尺度，尚未控制所有作者環境、隨機種子及訓練細節。']
    compare = []
    for model, (ds, length, horizon, ref, mae) in REFERENCES.items():
        matches = [r for r in rows if r['model'] == model and r['seq_len'] == length and
                   r['pred_len'] == horizon and r['group'] in ('paper', 'forecast', 'long_term_forecast', 'lookback')]
        if model == 'TimeFilter':
            matches = [r for r in matches if r['group'] == 'paper']
        if matches:
            r = matches[0]
            compare.append([model, f'{ds} {length}→{horizon}', f'{ref:.3f} / {mae:.3f}',
                            f"{r['mse']:.6f} / {r['mae']:.6f}",
                            f"{r['mse']-ref:+.6f} / {r['mae']-mae:+.6f}"])
    text.append(table(['模型', '條件', '論文', '本機', '差值'], compare))
    wp = next((r for r in rows if r['model'] == 'WPMixer'), None)
    if wp:
        text.append(f"WPMixer 使用論文的 mixer dropout 0.4 與嵌入 dropout 0.1。原批次 256 超出顯存，實測批次為 {wp['batch_size']}。")
    frets = next((r for r in rows if r['group'] == 'paper' and r['model'] == 'FreTS'), None)
    if frets:
        text.append(f"FreTS 表 2 使用 min-max，ETTh1 96→96 的論文 MAE / RMSE 為 0.061 / 0.087，"
                    f"本機為 {frets['mae']:.6f} / {math.sqrt(frets['mse']):.6f}。分開列出以免混入標準化 MSE。")
    text += ['## 上游排行榜的本機子集',
             '各欄取顯卡可負擔的單一資料集與預測長度。此處排名只涵蓋所列條件，不能當作上游跨資料集的平均排名。']
    for group in ['long_term_forecast', 'lookback', 'short_term_forecast', 'imputation',
                  'classification', 'anomaly_detection', 'zero', 'forecast', 'paper']:
        items = [r for r in rows if r['group'] == group]
        if group == 'lookback':
            text.append('### ' + TITLES[group])
            choices = []
            for model in ('DLinear', 'TimeMixer', 'PatchTST'):
                pool = [r for r in rows if r['model'] == model and (r['group'] == 'lookback'
                        or (model == 'DLinear' and r['group'] == 'paper')
                        or (model == 'TimeMixer' and r['group'] == 'long_term_forecast'))]
                if {r['seq_len'] for r in pool} == {96, 336}:
                    best = min(pool, key=lambda r: r['validation'])
                    choices.append([model, best['seq_len'], f"{best['validation']:.6f}",
                                    f"{best['mse']:.6f}", f"{best['mae']:.6f}"])
            text.append(table(['模型', '選定視窗', '最低驗證 MSE', '測試 MSE', '測試 MAE'],
                              sorted(choices, key=lambda r: float(r[3]))) if choices else '等待候選視窗完成。')
            continue
        if not items:
            continue
        if group == 'paper':
            continue
        text.append('### ' + TITLES[group])
        metrics = {'classification': [('accuracy', 'Accuracy ↑')],
                   'short_term_forecast': [('smape', 'sMAPE (%) ↓')],
                   'anomaly_detection': [('adjusted_f1', '調整後 F1 ↑'), ('raw_f1', '原始 F1 ↑')]}
        cols = metrics.get(group, [('mse', 'MSE ↓'), ('mae', 'MAE ↓')])
        if group == 'forecast':
            items.sort(key=lambda r: r['model'])
        else:
            items.sort(key=lambda r: r[cols[0][0]], reverse=group in ('classification', 'anomaly_detection'))
        data = [[r['model'], *([f"{r['seq_len']}→{r['pred_len']}"] if group == 'forecast' else []),
                 *[f'{r[k]:.6f}' for k, _ in cols]] for r in items]
        text.append(table(['模型', *(['視窗'] if group == 'forecast' else []), *[s for _, s in cols]], data))
        if group == 'classification':
            text.append('從 TRAIN 分層切出 216 筆訓練、54 筆驗證。370 筆 TEST 只用於最終評估。')
        if group == 'anomaly_detection':
            text.append('MSL 前 80% 訓練、後 20% 驗證。調整後 F1 沿用上游的訓練與測試合併閾值及真實異常區間調整。'
                        '原始 F1 只用驗證誤差定閾值，沒有區間調整。兩者都按上游重疊視窗展平計分。')
    if missing:
        text += ['## 尚無有效測試結果', '、'.join(f'`{m}`' for m in missing)]
    (dest / 'reproduction.md').write_text('\n\n'.join(text) + '\n')
    print(len(rows), 'runs,', count, 'models,', len(missing), 'pending')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=ROOT / 'results')
    parser.add_argument('--dest', type=Path, default=ROOT / 'doc')
    args = parser.parse_args()
    generate(args.src, args.dest)

"""Paper checks that doc/reproduction.md does not cover: the project backbones Transformer and Autoformer,
FEDformer-f/-w, and the paper settings that were missing for PatchTST and WPMixer.

Single seed unless a paper says otherwise. Logs go to results/paper_checks/<case>.log; a case whose log already
has a final score is skipped. `--summary` writes doc/paper_checks.md. Do not mix with the DWT/CNN matrix.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from artifacts import prune

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'results/paper_checks'
ETT = '--root_path ./dataset/ETT-small/ --features M --enc_in 7 --dec_in 7 --c_out 7'
EXCHANGE = '--root_path ./dataset/exchange_rate/ --data_path exchange_rate.csv --data custom --features M --enc_in 8 --dec_in 8 --c_out 8'
HORIZONS = (96, 192, 336, 720)

# (source, {pred_len: (mse, mae)}) for per-horizon references
AUTOFORMER_ETTM2 = {96: (.255, .339), 192: (.281, .340), 336: (.339, .372), 720: (.422, .419)}
FED_F_ETTM2 = {96: (.203, .287), 192: (.269, .328), 336: (.325, .366), 720: (.421, .415)}
FED_W_ETTM2 = {96: (.204, .288), 192: (.316, .363), 336: (.359, .387), 720: (.433, .432)}
# Non-stationary Transformers, Table 4: vanilla Transformer, average over the four horizons
TRANSFORMER_AVG = {'ETTm2': (1.501, .869), 'Exchange': (1.425, .915)}


def cases():
    """name -> (group, reference, arguments after run.py)"""
    out = {}
    for h in HORIZONS:
        common = f'--seq_len 96 --label_len 48 --pred_len {h} --e_layers 2 --d_layers 1'
        out[f'Autoformer_ETTm2_{h}'] = ('Autoformer · ETTm2 (Autoformer 表 1 / FEDformer 表 2)', AUTOFORMER_ETTM2[h],
            f'--model Autoformer --data ETTm2 --data_path ETTm2.csv {ETT} {common} --factor 1')
        for version, ref in (('Fourier', FED_F_ETTM2), ('Wavelets', FED_W_ETTM2)):
            out[f'FEDformer-{version[0].lower()}_ETTm2_{h}'] = (
                f'FEDformer-{version[0].lower()} · ETTm2 (FEDformer 表 2)', ref[h],
                f'--model FEDformer --fed_version {version} --data ETTm2 --data_path ETTm2.csv {ETT} {common} --factor 1')
        out[f'Transformer_ETTm2_{h}'] = ('Transformer · ETTm2 四個長度平均 (Non-stationary Transformers 表 4)',
            TRANSFORMER_AVG['ETTm2'], f'--model Transformer --data ETTm2 --data_path ETTm2.csv {ETT} {common} --factor 1')
        out[f'Transformer_Exchange_{h}'] = ('Transformer · Exchange 四個長度平均 (Non-stationary Transformers 表 4)',
            TRANSFORMER_AVG['Exchange'], f'--model Transformer {EXCHANGE} {common} --factor 3')
    # Crossformer appendix Table 6 (the only settings with T and L_seg stated); A.3.1: c = 10, d_model 256, 4 heads,
    # 3 encoder layers, batch 32, 20 epochs, patience 3. lr was grid-searched and not reported: authors' default 1e-4.
    for (t, h, seg), ref in {(288, 48, 6): (.300, .352), (672, 288, 24): (.404, .427)}.items():
        out[f'Crossformer_ETTm1_{t}_{h}'] = (f'Crossformer · ETTm1 {t}→{h}，L_seg {seg} (Crossformer 附錄表 6)', ref,
            f'--model Crossformer --data ETTm1 --data_path ETTm1.csv {ETT} --seq_len {t} --label_len 48 --pred_len {h} '
            f'--cf_seg_len {seg} --factor 10 --d_model 256 --n_heads 4 --e_layers 3 --d_ff 512 --dropout 0.2 '
            '--batch_size 32 --train_epochs 20 --patience 3 --learning_rate 0.0001')
    # MICN Table 1 (input 96) with A.2: lr 1e-3, batch 32, patience 3, i in {12, 16} (the default), one MIC layer
    for mode, ref in (('regre', (.179, .275)), ('mean', (.203, .287))):
        out[f'MICN-{mode}_ETTm2_96'] = (f'MICN-{mode} · ETTm2 96→96 (MICN 表 1)', ref,
            f'--model MICN --micn_mode {mode} --data ETTm2 --data_path ETTm2.csv {ETT} --seq_len 96 --label_len 96 '
            '--pred_len 96 --d_layers 1 --learning_rate 0.001 --batch_size 32 --patience 3')
    out['PatchTST_ETTh1_336_96'] = ('PatchTST/42 · ETTh1 336→96 (PatchTST 表 3)', (.375, .399),
        f'--model PatchTST --data ETTh1 --data_path ETTh1.csv {ETT} --seq_len 336 --pred_len 96 '
        '--e_layers 3 --n_heads 4 --d_model 16 --d_ff 128 --dropout 0.3 --patch_len 16 --train_epochs 100 '
        '--batch_size 128 --learning_rate 0.0001 --lradj type3 --patience 100 --head_dropout 0 --patchtst_paper 1')
    out['WPMixer_ETTh1_512_96'] = ('WPMixer · ETTh1 512→96 (WPMixer 表 2、附錄表 7)', (.347, .383),
        f'--model WPMixer --data ETTh1 --data_path ETTh1.csv {ETT} --seq_len 512 --pred_len 96 --label_len 0 '
        '--d_model 256 --patch_len 16 --batch_size 64 --learning_rate 0.000242438 --lradj type3 --dropout 0.4 '
        '--patience 12 --train_epochs 30 --use_amp --dwt_level 2 --wp_dfactor 8 --wp_tfactor 5 '
        '--wp_embed_dropout 0.1 --loss SmoothL1 --seed 42')
    out.update(added_cases())
    return out


def added_cases():
    """Models ported from their authors' code: ETTh1 -> 96 with the authors' ETTh1 script settings.
    Reference (mse, mae); mae None when the paper reports MSE only. DUET is left out: its paper numbers come
    from TFB (6:2:2 split on the whole file, rolling evaluation, searched look-back), not TSLib's protocol."""
    h1 = f'--data ETTh1 --data_path ETTh1.csv {ETT} --pred_len 96'
    lin = '--lradj type3 --train_epochs 30 --patience 5 --seed 2024'  # Lin et al. repos: type3, seeds 2024-2028
    spec = {
        # CycleNet Table 7 (L = 96), scripts/CycleNet/Linear-Input-96/etth1.sh
        'CycleNet_ETTh1_96_96': ('CycleNet/Linear · ETTh1 96→96 (CycleNet 表 7)', (.378, .391),
            f'--model CycleNet {h1} --seq_len 96 --label_len 0 --cycle 24 --model_type linear --batch_size 256 '
            f'--learning_rate 0.01 --dropout 0 {lin}'),
        # TQNet Table 5 (L = 96), scripts/TQNet/etth1.sh
        'TQNet_ETTh1_96_96': ('TQNet · ETTh1 96→96 (TQNet 表 5)', (.371, .393),
            f'--model TQNet {h1} --seq_len 96 --label_len 0 --cycle 24 --d_model 512 --dropout 0.5 --batch_size 256 '
            f'--learning_rate 0.001 {lin}'),
        # SparseTSF Table 11 (results after the drop_last fix; the paper gives MSE only), scripts/SparseTSF/linear/etth1.sh
        'SparseTSF_ETTh1_720_96': ('SparseTSF · ETTh1 720→96 (SparseTSF 表 11，修正後)', (.362, None),
            f'--model SparseTSF {h1} --seq_len 720 --period_len 24 --model_type linear --batch_size 256 '
            f'--learning_rate 0.02 --dropout 0.05 {lin}'),
        # FITS Table 1 = Table 12 at look-back 360, 6th harmonic, forecast-only loss; scripts/FITS/etth1_best.sh
        'FITS_ETTh1_360_96': ('FITS · ETTh1 360→96 (FITS 表 1／附錄表 12)', (.372, None),
            f'--model FITS {h1} --seq_len 360 --base_T 24 --H_order 6 --batch_size 64 --learning_rate 0.0005 '
            '--train_epochs 50 --patience 20 --lradj type3 --seed 514'),
        # TimeBase Table 10 (input 720), scripts/etth1.sh
        'TimeBase_ETTh1_720_96': ('TimeBase · ETTh1 720→96 (TimeBase 表 10)', (.349, .384),
            f'--model TimeBase {h1} --seq_len 720 --period_len 24 --basis_num 6 --orthogonal_weight 0.16 '
            '--batch_size 64 --learning_rate 0.1 --train_epochs 30 --patience 5 --lradj type3 --seed 2023'),
        # SOFTS Table 6 (L = 96), scripts/long_term_forecast/ETT_script/SOFTS_ETTh1.sh
        'SOFTS_ETTh1_96_96': ('SOFTS · ETTh1 96→96 (SOFTS 表 6)', (.381, .399),
            f'--model SOFTS {h1} --seq_len 96 --e_layers 1 --d_model 256 --d_core 256 --d_ff 256 --dropout 0 '
            '--learning_rate 0.0003 --lradj cosine --train_epochs 20 --patience 3 --batch_size 32'),
        # xPatch Table 7 (unified L = 96), scripts/xPatch_unified.sh; arctan-weighted MAE, sigmoid schedule
        'xPatch_ETTh1_96_96': ('xPatch · ETTh1 96→96 (xPatch 表 7，統一設定)', (.385, .390),
            f'--model xPatch {h1} --seq_len 96 --patch_len 16 --stride 8 --ma_type ema --xp_alpha 0.3 '
            '--batch_size 2048 --learning_rate 0.0005 --lradj sigmoid --train_epochs 100 --patience 10 '
            '--loss MAE --loss_weight arctan'),
        # TimeKAN Table 1 (L = 96), scripts/ETTh1/ETTh1_96.sh; one-cycle schedule with pct_start 0.2
        'TimeKAN_ETTh1_96_96': ('TimeKAN · ETTh1 96→96 (TimeKAN 表 1)', (.367, .395),
            f'--model TimeKAN {h1} --seq_len 96 --label_len 0 --e_layers 2 --down_sampling_layers 2 '
            '--down_sampling_window 2 --d_model 16 --d_ff 32 --begin_order 0 --learning_rate 0.01 --batch_size 128 '
            '--train_epochs 10 --patience 10 --lradj TST --pct_start 0.2'),
        # TimeBridge Table 9 (input 720), scripts/TimeBridge.sh; time + frequency MAE, MSE for validation
        'TimeBridge_ETTh1_720_96': ('TimeBridge · ETTh1 720→96 (TimeBridge 表 9)', (.350, .389),
            f'--model TimeBridge {h1} --seq_len 720 --label_len 48 --ia_layers 3 --pd_layers 1 --ca_layers 0 '
            '--d_model 128 --d_ff 128 --n_heads 8 --dropout 0 --batch_size 64 --learning_rate 0.0002 '
            '--train_epochs 100 --patience 10 --lradj type1 --loss TFMAE --tf_alpha 0.35 --vali_loss MSE --seed 2023'),
    }
    return spec


def command(name, args):
    argv = shlex.split(args)
    if '--seed' not in argv:
        argv += ['--seed', '2021']
    return [sys.executable, '-u', 'run.py', '--task_name', 'long_term_forecast', '--is_training', '1',
            '--model_id', 'check_' + name, '--des', 'paper_check', '--itr', '1', '--num_workers', '0', *argv]


def score(name):
    path = LOGS / (name + '.log')
    if not path.exists():
        return None
    text = path.read_text(errors='replace')
    if 'Traceback (most recent call last)' in text:
        return 'failed'
    m = re.findall(r'^mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)', text, re.M)
    return tuple(map(float, m[-1])) if m else None


def run(names, all_cases):
    LOGS.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        if isinstance(score(name), tuple):
            print('skip', name, flush=True)
            continue
        cmd = command(name, all_cases[name][2])
        print(name, flush=True)
        with (LOGS / (name + '.log')).open('w') as log:
            print(shlex.join(cmd), file=log, flush=True)
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'OMP_NUM_THREADS': '2'})
        if proc.returncode:
            failed.append(name)
        else:
            prune(cmd)  # checkpoint and pred/true are not needed once the score is in the log
    return failed


def summary(all_cases):
    rows, groups = [], {}
    for name, (group, ref, args) in all_cases.items():
        groups.setdefault(group, []).append((name, ref, score(name)))
    for group, items in groups.items():
        if group.startswith('Transformer'):
            done = [s for _, _, s in items if isinstance(s, tuple)]
            ref = items[0][1]
            if len(done) == len(items):
                mse, mae = (sum(s[i] for s in done) / len(done) for i in (0, 1))
                rows.append([group, '平均', f'{ref[0]:.3f} / {ref[1]:.3f}', f'{mse:.3f} / {mae:.3f}',
                             f'{mse - ref[0]:+.3f} / {mae - ref[1]:+.3f}'])
            else:
                rows.append([group, '平均', f'{ref[0]:.3f} / {ref[1]:.3f}', f'{len(done)}/{len(items)} 完成', ''])
            continue
        for name, ref, s in items:
            horizon = name.rsplit('_', 1)[1]
            paper = f'{ref[0]:.3f} / ' + ('—' if ref[1] is None else f'{ref[1]:.3f}')
            if isinstance(s, tuple):
                diff = f'{s[0] - ref[0]:+.3f} / ' + ('—' if ref[1] is None else f'{s[1] - ref[1]:+.3f}')
                rows.append([group, horizon, paper, f'{s[0]:.3f} / {s[1]:.3f}', diff])
            else:
                rows.append([group, horizon, paper, s or '未跑', ''])
    table = ['| 模型與來源 | 預測長度 | 論文 MSE / MAE | 本機 | 差值 |', '|---|---|---|---|---|']
    table += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    text = ['# 論文補充對照', '`python scripts/paper_checks.py` 產生。補 [reproduction.md](reproduction.md) 沒有涵蓋的模型與設定；'
            '差值為本機減論文。單次執行（seed 2021，WPMixer 依論文用 42），除非另外註明。程式審查見 [model_audit.md](model_audit.md)。',
            '\n'.join(table)]
    (ROOT / 'doc/paper_checks.md').write_text('\n\n'.join(text) + '\n')
    print('\n'.join(table))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    all_cases = cases()
    parser.add_argument('--cases', nargs='+', default=list(all_cases), help='names or prefixes, e.g. Transformer_ETTm2')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--summary', action='store_true', help='only write doc/paper_checks.md')
    a = parser.parse_args()
    names = [n for n in all_cases if any(n == c or n.startswith(c) for c in a.cases)]
    if a.list:
        for n in names:
            print(n, '\n  ', shlex.join(command(n, all_cases[n][2])))
    elif a.summary:
        summary(all_cases)
    else:
        failed = run(names, all_cases)
        summary(all_cases)
        if failed:
            raise SystemExit('Failed ' + ', '.join(failed))

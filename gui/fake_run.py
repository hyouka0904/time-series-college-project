"""Stand-in for run.py used by `server.py --fake` and the GUI tests.

Prints the same progress lines as exp_long_term_forecasting.py so the scheduler's
parsing is exercised, but trains nothing and writes no result files.
"""
import argparse
import math
import os
import random
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--model_id', required=True)
p.add_argument('--epochs', type=int, default=10)
p.add_argument('--delay', type=float, default=0.3, help='seconds per epoch')
p.add_argument('--fail_at', type=int, default=0, help='exit with an error after this epoch (0 = never)')
p.add_argument('--prob', action='store_true', help='print CRPS / coverage like a models/Prob.py run')
a = p.parse_args()

rnd = random.Random(a.model_id)
setting = f'long_term_forecast_{a.model_id}_fake'
target = 0.3 + rnd.random() * 0.3
stop = max(2, a.epochs - rnd.randint(0, 3))
print(f'Use GPU: cuda:0 (CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "")})', flush=True)
print(f'>>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>', flush=True)
for e in range(1, stop + 1):
    for it in (100, 200):
        print(f'\titers: {it}, epoch: {e} | loss: {target * (1 + math.exp(-e)):.7f}', flush=True)
        time.sleep(a.delay / 2)
    tl = target * (0.8 + 0.9 * math.exp(-e / 2.2))
    vl = target * (0.95 + 0.8 * math.exp(-e / 2.8))
    print(f'Epoch: {e} cost time: {a.delay:.3f}')
    print(f'Epoch: {e}, Steps: 200 | Train Loss: {tl:.7f} Vali Loss: {vl:.7f} Test Loss: {vl * 1.02:.7f}', flush=True)
    if a.fail_at and e >= a.fail_at:
        print('RuntimeError: fake failure', file=sys.stderr, flush=True)
        sys.exit(3)
if stop < a.epochs:
    print('Early stopping')
print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<', flush=True)
extra = f', crps:{math.sqrt(target) * 0.65:.6f}, cov80:{0.78 + rnd.random() * 0.04:.4f}, width80:1.3' if a.prob else ''
print(f'mse:{target:.6f}, mae:{math.sqrt(target) * 0.82:.6f}, dtw:Not calculated{extra}', flush=True)

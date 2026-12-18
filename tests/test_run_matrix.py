"""run_matrix.py's parallel runner.  python -m pytest tests/test_run_matrix.py"""
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'dwt_vs_cnn'))
import run_matrix  # noqa: E402

CHILD = ("import os, sys, time; open(sys.argv[1], 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', '-') + ' %f' % time.time());"
         "time.sleep(0.4); sys.exit(int(sys.argv[2]))")


def jobs(tmp, codes):
    return [(f'r{i}', [sys.executable, '-c', CHILD, str(tmp / f'r{i}'), str(c)]) for i, c in enumerate(codes)]


def args(tmp, keep_going=True):
    return SimpleNamespace(keep_artifacts=True, keep_going=keep_going, log_dir=str(tmp / 'logs'))


def test_parallel_pins_gpus(tmp_path):
    t0 = time.time()
    failed = run_matrix.run_all(jobs(tmp_path, [0, 0, 0, 0]), [0, 1], args(tmp_path))
    assert failed == [] and time.time() - t0 < 1.5  # 4 x 0.4 s on 2 slots
    devs = sorted((tmp_path / f'r{i}').read_text().split()[0] for i in range(4))
    assert devs == ['0', '0', '1', '1']
    assert sorted(os.listdir(tmp_path / 'logs')) == ['r0.log', 'r1.log', 'r2.log', 'r3.log']


def test_failure_stops_new_runs_unless_keep_going(tmp_path):
    failed = run_matrix.run_all(jobs(tmp_path, [3, 0, 0]), [None], args(tmp_path, keep_going=False))
    assert failed == ['r0'] and not (tmp_path / 'r1').exists()
    failed = run_matrix.run_all(jobs(tmp_path, [3, 0, 4]), [None], args(tmp_path))
    assert failed == ['r0', 'r2'] and (tmp_path / 'r1').exists()


def test_tagged_runs_do_not_count_as_the_plain_run():
    done = {'long_term_forecast_ETTh1_96_96_DLinear_base_s1_cfg-pq_Prob_ETTh1_x'}
    assert not run_matrix.is_done('ETTh1_96_96_DLinear_base_s1', done)
    assert run_matrix.is_done('ETTh1_96_96_DLinear_base_s1_cfg-pq', done)
    assert run_matrix.is_done('ETTh1_96_96_DLinear_base_s1', done | {'long_term_forecast_ETTh1_96_96_DLinear_base_s1_DLinear_x'})

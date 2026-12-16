"""Tests for scripts/run_script.py: script parsing, filters and overrides (no training)."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_script as rs  # noqa: E402

SCRIPT = """export CUDA_VISIBLE_DEVICES=5
model_name=DLinear
echo "this line must not reach the parser"
for pred_len in 96 192
do
python -u run.py \\
  --task_name long_term_forecast \\
  --model_id toy_96_$pred_len \\
  --model $model_name \\
  --data custom \\
  --pred_len $pred_len \\
  --des 'Exp run' \\
  --itr 1
done
"""


class RunScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'toy.sh')
        with open(self.path, 'w') as f:
            f.write(SCRIPT)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract(self):
        runs = rs.extract_runs(self.path)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]['cuda'], '5')
        self.assertEqual(rs.get(runs[1], 'pred_len'), '192')
        self.assertEqual(rs.get(runs[0], 'model'), 'DLinear')
        self.assertEqual(rs.get(runs[0], 'des'), 'Exp run')

    def test_overrides(self):
        run = rs.extract_runs(self.path)[0]
        rs.apply_overrides(run, [('itr', '3'), ('use_amp', '')], {'des'})
        argv = rs.to_argv(run)
        self.assertNotIn('--des', argv)
        self.assertEqual(argv[argv.index('--itr') + 1], '3')
        self.assertEqual(argv[-1], '--use_amp')

    def test_is_done(self):
        run = rs.extract_runs(self.path)[0]
        line = 'long_term_forecast_toy_96_96_DLinear_custom_ftM_sl96_ll48_pl96_dm512'
        self.assertTrue(rs.is_done(run, {line}))
        self.assertFalse(rs.is_done(rs.extract_runs(self.path)[1], {line}))

    def test_cli_dry_run(self):
        out = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_script.py'), self.path,
                              '--pred_len', '192', '--cpu', '--dry_run'], capture_output=True, text=True, check=True).stdout
        self.assertIn('--model_id toy_96_192', out)
        self.assertNotIn('toy_96_96 ', out)
        self.assertIn('CUDA_VISIBLE_DEVICES= python -u run.py', out)
        self.assertIn('--no_use_gpu', out)


if __name__ == '__main__':
    unittest.main()

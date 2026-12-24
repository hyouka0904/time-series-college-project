"""GUI backend tests: config validation, command building, result lookup, scheduler, HTTP API.

No torch needed; the scheduler runs gui/fake_run.py instead of run.py.
    python -m pytest tests/test_gui.py
"""
import copy
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'gui'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from graphs import bb, line, split  # noqa: E402
import runs  # noqa: E402
import server  # noqa: E402
from scheduler import Scheduler  # noqa: E402

CFG = {'ds': {'data': 'ETTh1', 'seq_len': 96, 'pred': [96, 192], 'features': 'M'},
       'tr': {'epochs': 10, 'bs': 32, 'lr': 0.0001, 'patience': 3, 'seeds': '2021 2022'},
       'variant': 'dwt', 'models': ['DLinear'], 'bb': {'d_model': 512, 'e_layers': 2, 'out': 'auto'},
       'dwt': {'wavelet': 'db2', 'level': 1}, 'tools': 0}


def cfg(**changes):
    c = copy.deepcopy(CFG)
    for path, v in changes.items():
        *head, last = path.split('__')
        d = c
        for h in head:
            d = d[h]
        d[last] = v
    return c


def wait_for(pred, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return False


class ConfigTest(unittest.TestCase):
    def test_runs_match_run_matrix(self):
        rs = runs.build_runs(runs.normalize(CFG))
        self.assertEqual([r['mid'] for r in rs], ['ETTh1_96_96_DLinear_dwt_s2021', 'ETTh1_96_192_DLinear_dwt_s2021',
                                                  'ETTh1_96_96_DLinear_dwt_s2022', 'ETTh1_96_192_DLinear_dwt_s2022'])
        a = rs[0]['argv']
        self.assertEqual(a[a.index('--model') + 1], 'DWT')
        self.assertEqual(a[a.index('--backbone_model') + 1], 'DLinear')
        self.assertEqual(a[a.index('--label_len') + 1], '48')
        self.assertNotIn('--wavelet', a)
        self.assertEqual(a[a.index('--num_workers') + 1], '4')  # not run.py's default 10

    def test_non_default_settings_are_tagged(self):
        r = runs.build_runs(runs.normalize(cfg(dwt__wavelet='haar', bb__d_model=256)))[0]
        self.assertEqual(r['mid'], 'ETTh1_96_96_DLinear_dwt_s2021_cfg-haar-dm256')
        self.assertIn('haar', r['argv'])
        r = runs.build_runs(runs.normalize(cfg(variant='cnn_rand', cnn={'kernel': 6, 'init': 'random', 'freeze': '是'})), no_gpu=True)[0]
        self.assertTrue(r['mid'].endswith('_cfg-k6-frz'))
        self.assertEqual(r['argv'][-1], '--no_use_gpu')
        self.assertIn('--cnn_freeze', r['argv'])
        r = runs.build_runs(runs.normalize(cfg(ds__features='MS')))[0]
        self.assertEqual(r['argv'][r['argv'].index('--c_out') + 1], '1')

    def test_graph_configs(self):
        # a graph that matches a fixed wrapper runs as that wrapper, with the same model_id as without the graph
        legacy = [r['mid'] for r in runs.build_runs(runs.normalize(CFG))]
        self.assertEqual([r['mid'] for r in runs.build_runs(runs.normalize(cfg(graph=split())))], legacy)
        r = runs.build_runs(runs.normalize(cfg(graph=split('cnn', op_p={'kernel': 6, 'init': 'random', 'freeze': '是'}))))[0]
        self.assertTrue(r['mid'].endswith('_cnn_rand_s2021_cfg-k6-frz'))
        # anything else runs as models/Graph.py
        n = runs.normalize(cfg(graph=split(models=('DLinear', 'TSMixer'))))
        self.assertEqual((n['variant'], n['backbone']), ('graph', 'Mixed'))
        with tempfile.TemporaryDirectory() as d:
            r = runs.build_runs(n, graph_dir=d)[0]
            self.assertRegex(r['mid'], r'^ETTh1_96_96_Mixed_graph_s2021_cfg-g[0-9a-f]{8}$')
            a = r['argv']
            self.assertEqual(a[a.index('--model') + 1], 'Graph')
            path = a[a.index('--graph_spec') + 1]
            self.assertFalse(os.path.exists(path))
            self.assertEqual(runs.write_spec(n, d), path)
            with open(path) as f:
                self.assertEqual(json.load(f), n['spec'])
        n = runs.normalize(cfg(graph=line(('crop', {'n': 48}), bb('iTransformer')), ds__features='MS'))
        self.assertRegex(runs.build_runs(n)[0]['mid'], r'_iTransformer_graph_s2021_cfg-g[0-9a-f]{8}-ms$')
        for g in [line(bb(out=96)), line('norm', bb()), line(bb(), ('patch', {'len': 16, 'stride': 8})), {'nodes': 1}]:
            with self.assertRaises(runs.ConfigError, msg=str(g)[:60]):
                runs.normalize(cfg(graph=g))
        with self.assertRaisesRegex(runs.ConfigError, 'pred_len=192'):
            runs.normalize(cfg(graph=line(bb(out=96))))

    def test_rejects(self):
        bad = [cfg(models=['DLinear', 'TSMixer']), cfg(tools=2), cfg(variant='nope'), cfg(ds__data='../etc'),
               cfg(ds__seq_len='96; rm -rf /'), cfg(ds__pred=[]), cfg(tr__seeds=''), cfg(dwt__level=2),
               cfg(dwt__wavelet='bad'), cfg(variant='cnn', cnn={'kernel': 5}), cfg(bb__out='48'), cfg(models=['Evil'])]
        for c in bad:
            with self.assertRaises(runs.ConfigError, msg=c):
                runs.normalize(c)

    def test_results_lookup_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            tail = '_DWT_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0'
            with open(os.path.join(d, runs.RESULT_FILE), 'w') as f:
                for mid, m in [('ETTh1_96_96_DLinear_dwt_s2021', .4), ('ETTh1_96_96_DLinear_dwt_s2021_cfg-haar', .9),
                               ('ETTh1_96_96_DLinear_base_s2021', .5)]:
                    f.write(f'long_term_forecast_{mid}{tail}  \nmse:{m}, mae:0.3, dtw:Not calculated\n\n')
            done = runs.finished(d)
            self.assertEqual(runs.lookup('ETTh1_96_96_DLinear_dwt_s2021', done)[1], (.4, .3))
            self.assertEqual(runs.lookup('ETTh1_96_96_DLinear_dwt_s2021_cfg-haar', done)[1], (.9, .3))
            self.assertIsNone(runs.lookup('ETTh1_96_96_DLinear_dwt_s2022', done))
            self.assertEqual(runs.summary(d), {'ETTh1': {'DLinear': {'dwt': .4, 'base': .5}}})

    def test_training_settings_are_tagged(self):
        base = runs.build_runs(runs.normalize(cfg(tr__seeds='1', ds__pred=[96])))[0]['mid']
        self.assertNotIn('_cfg-', base)  # the matrix defaults keep the plain id
        quick = runs.build_runs(runs.normalize(cfg(tr__seeds='1', ds__pred=[96], tr__epochs=1, tr__bs=16,
                                                   tr__lr=0.0005, tr__patience=5)))[0]['mid']
        self.assertTrue(quick.startswith(base + '_cfg-'))
        self.assertTrue(quick.endswith('ep1-bs16-lr0.0005-pat5'), quick)
        sys.path.insert(0, os.path.join(ROOT, 'scripts', 'dwt_vs_cnn'))
        import collect_results
        m = collect_results.ID_RE.match(f'long_term_forecast_{quick}_DLinear_ETTh1_x')
        self.assertEqual(collect_results.ident(m)['variant'], 'dwt+ep1-bs16-lr0.0005-pat5')

    def test_run_experiment_refuses_non_exports(self):
        sys.path.insert(0, os.path.join(ROOT, 'scripts'))
        import run_experiment
        with tempfile.TemporaryDirectory() as d:
            for body in ('[1, 2]', '{"format": "x"}', '{"format": "tsgui-experiment", "version": 99}'):
                path = os.path.join(d, 'e.json')
                with open(path, 'w') as f:
                    f.write(body)
                with self.assertRaises(SystemExit):
                    run_experiment.load(path)

    def test_compare_uses_matched_runs_only(self):
        with tempfile.TemporaryDirectory() as d:
            lines = []
            for mid, m in [('ETTh1_96_96_SNaive_base_s0', 0.5), ('ETTh1_96_720_SNaive_base_s0', 1.5),
                           ('ETTh1_96_96_Naive_base_s0', 1.0),
                           ('ETTh1_96_96_DLinear_dwt_s1', 0.4),       # only the short horizon
                           ('ETTh1_96_96_DLinear_base_s1', 0.45), ('ETTh1_96_720_DLinear_base_s1', 9.0),
                           ('ETTh1_96_96_DLinear_dwt_s1_cfg-pq', 0.1)]:  # tagged: left out
                lines.append(f'long_term_forecast_{mid}_X_ETTh1_x  \nmse:{m}, mae:0.3\n\n')
            with open(os.path.join(d, runs.RESULT_FILE), 'w') as f:
                f.write(''.join(lines))
            rel = runs.compare('dwt', 'SNaive', d)
            self.assertEqual(rel['ETTh1']['DLinear'], [0.5, 0.4, 1])   # not SNaive's mean over 96 and 720
            self.assertEqual(rel['ETTh1']['Naive'], [0.5, 1.0, 1])
            pair = runs.compare('dwt', 'base', d)
            self.assertEqual(pair['ETTh1']['DLinear'], [0.45, 0.4, 1])  # base's 720 run has no dwt partner

    def test_dataset_sample(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'dataset', 'ETT-small'))
            with open(os.path.join(d, 'dataset', 'ETT-small', 'ETTh1.csv'), 'w') as f:
                f.write('date,A,OT\n' + ''.join(f'2020-01-01 {i:02d}:00:00,{i},{-i}\n' for i in range(20)))
            s = runs.dataset_sample('ETTh1', 'A', 5, 8, d)
            self.assertEqual(s['values'], [float(i) for i in range(5, 13)])
            self.assertEqual(runs.dataset_sample('ETTh1', 'nope', 0, 8, d)['column'], 'OT')
            with self.assertRaises(KeyError):
                runs.dataset_sample('../../x', 'A', 0, 8, d)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Scheduler(self.tmp.name, root=self.tmp.name, fake=True, fake_delay=0.05, autostart=False)

    def tearDown(self):
        self.s.stop()
        self.tmp.cleanup()

    def run_all(self, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.s.step()
            with self.s.lock:
                if not self.s.busy and not self.s._next():
                    return
            time.sleep(0.05)
        self.fail('scheduler did not finish')

    def test_runs_in_order_and_parses_progress(self):
        a = self.s.add_job('a', '', cfg(tr__seeds='1'))
        b = self.s.add_job('b', '', cfg(tr__seeds='2'))
        self.s.move_job(b['id'], 0)
        self.s.step()
        self.assertIs(self.s.active[0][1], b)
        self.run_all()
        for j in (a, b):
            for r in j['runs']:
                self.assertEqual(r['st'], 'done')
                self.assertGreater(r['ep'], 0)
                self.assertEqual(len(r['tl']), r['ep'])
                self.assertIsNotNone(r['mse'])
                self.assertTrue(r['setting'].endswith('_fake'))
                self.assertTrue(os.path.exists(self.s.log_path(r)))

    def test_pause_job_stops_current_run(self):
        j = self.s.add_job('a', '', cfg(tr__epochs=50))
        self.s.step()
        self.assertTrue(wait_for(lambda: j['runs'][0]['ep'] >= 1))
        self.s.pause_job(j['id'])
        self.assertEqual(j['runs'][0]['st'], 'wait')
        self.assertEqual(j['runs'][0]['ep'], 0)
        self.assertFalse(self.s.step())  # paused job is not picked
        time.sleep(0.3)  # the stopped process must not write into the run any more
        self.assertEqual(j['runs'][0]['ep'], 0)
        self.s.pause_job(j['id'], False)
        self.assertTrue(self.s.step())

    def test_delete_running_job(self):
        j = self.s.add_job('a', '', cfg(tr__epochs=50))
        self.assertTrue(self.s.step())
        self.s.delete_job(j['id'])
        self.assertEqual(self.s.jobs, [])
        self.assertFalse(self.s.busy)

    def test_retry_and_persistence(self):
        j = self.s.add_job('a', '', cfg())
        j['runs'][0]['st'] = 'fail'
        self.s.retry_job(j['id'])
        self.assertEqual(j['runs'][0]['st'], 'wait')
        j['runs'][1]['st'] = 'run'  # as if the server died mid-run
        self.s._save()
        again = Scheduler(self.tmp.name, root=self.tmp.name, fake=True, autostart=False)
        self.assertEqual([r['st'] for r in again.jobs[0]['runs']], ['wait'] * 4)

    def test_parallel_slots_pin_gpus(self):
        self.s.set_slots([0, 1], 2)
        self.assertEqual(self.s.slots, [0, 0, 1, 1])
        a = self.s.add_job('a', '', cfg(tr__epochs=30, tr__seeds='1 2 3'))  # 6 runs
        self.assertEqual(self.s.step(), 4)
        self.assertEqual(self.s.step(), 0)  # all slots busy
        snap = self.s.snapshot()
        self.assertEqual([c['slot'] for c in snap['current']], ['GPU 0', 'GPU 0', 'GPU 1', 'GPU 1'])
        self.assertEqual(snap['slots']['names'], ['GPU 0', 'GPU 0', 'GPU 1', 'GPU 1'])
        self.assertTrue(wait_for(lambda: all(os.path.exists(self.s.log_path(r)) and 'CUDA_VISIBLE_DEVICES='
                                             in open(self.s.log_path(r)).read() for r in a['runs'][:4])))
        devs = [open(self.s.log_path(r)).read().split('CUDA_VISIBLE_DEVICES=')[1][0] for r in a['runs'][:4]]
        self.assertEqual(sorted(devs), ['0', '0', '1', '1'])
        # fewer slots: running runs go on, nothing new starts until a kept slot frees up
        self.s.set_slots([0], 1)
        self.assertEqual(len(self.s.active), 4)
        self.s.pause_job(a['id'])  # stops all four
        self.assertFalse(self.s.busy)
        self.s.pause_job(a['id'], False)
        self.assertEqual(self.s.step(), 1)
        again = Scheduler(self.tmp.name, root=self.tmp.name, fake=True, autostart=False)
        self.assertEqual((again.gpus, again.per_gpu), ([0], 1))  # the setting is saved
        with self.assertRaises(ValueError):
            self.s.set_slots([0, 0], 1)
        with self.assertRaises(ValueError):
            self.s.set_slots([0], 99)
        cpu = Scheduler(self.tmp.name + '/cpu', root=self.tmp.name, fake=True, autostart=False, no_gpu=True)
        with self.assertRaises(ValueError):
            cpu.set_slots([0], 1)
        cpu.set_slots([], 3)
        self.assertEqual(cpu.slots, [None, None, None])

    def test_same_model_id_never_runs_twice_at_once(self):
        self.s.set_slots([0], 2)
        a = self.s.add_job('a', '', cfg(tr__epochs=30, tr__seeds='1', ds__pred=[96]))
        b = self.s.add_job('b', '', cfg(tr__epochs=30, tr__seeds='1', ds__pred=[96]))  # same model_id
        self.assertEqual(self.s.step(), 1)
        self.assertEqual((a['runs'][0]['st'], b['runs'][0]['st']), ('run', 'wait'))

    def test_runs_finish_in_parallel(self):
        self.s.set_slots([], 3)
        j = self.s.add_job('a', '', cfg(tr__epochs=3, tr__seeds='1 2 3'))
        self.run_all()
        self.assertTrue(all(r['st'] == 'done' and r['mse'] is not None for r in j['runs']))

    def test_finished_runs_are_not_rerun(self):
        with open(os.path.join(self.tmp.name, runs.RESULT_FILE), 'w') as f:
            f.write('long_term_forecast_ETTh1_96_96_DLinear_dwt_s2021_DWT_x\nmse:0.5, mae:0.4, dtw:Not calculated\n')
        j = self.s.add_job('a', '', cfg(tr__seeds='2021'))
        self.assertEqual([r['st'] for r in j['runs']], ['done', 'wait'])
        self.assertEqual(j['runs'][0]['mse'], 0.5)


def hourly_csv(rows=2000, cols=('a', 'b', 'y')):
    import math
    lines = ['date,' + ','.join(cols)]
    for i in range(rows):
        d = f'2020-01-{1 + i // 24 % 28:02d} {i % 24:02d}:00:00' if rows <= 24 * 28 else None
        d = d or time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(1577836800 + 3600 * i))
        lines.append(d + ',' + ','.join(f'{math.sin(i / 24 * 6.28 + k):.4f}' for k in range(len(cols))))
    return '\n'.join(lines) + '\n'


class DatasetTest(unittest.TestCase):
    """Uploaded CSV datasets (scripts/dataset_table.py) and the baseline job."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved, runs.dataset_table.USER_DIR = runs.dataset_table.USER_DIR, self.tmp.name

    def tearDown(self):
        runs.dataset_table.USER_DIR = self.saved
        self.tmp.cleanup()

    def test_upload_and_run(self):
        dt = runs.dataset_table
        e = dt.add('Mine', hourly_csv(3000))
        self.assertEqual((e['channels'], e['target'], e['freq'], e['period'], e['seq_len']), (3, 'y', 'h', 24, 96))
        self.assertEqual(e['pred_lens'], [96, 192, 336])  # 720 does not fit the 600-row test split
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, 'Mine.csv')))
        self.assertIn('Mine', runs.meta()['datasets'])
        n = runs.normalize(cfg(ds__data='Mine', ds__pred=[96]))
        argv = runs.build_runs(n)[0]['argv']
        self.assertEqual(argv[argv.index('--data') + 1], 'custom')
        self.assertIn('--target=y', argv)
        self.assertEqual(argv[argv.index('--enc_in') + 1], '3')
        self.assertTrue(argv[argv.index('--root_path') + 1].startswith('..') or 'Mine.csv' in argv)
        with self.assertRaisesRegex(runs.ConfigError, '沒有完整視窗'):
            runs.normalize(cfg(ds__data='Mine', ds__pred=[720]))
        self.assertEqual(runs.dataset_sample('Mine', 'b', 0, 10, root=runs.ROOT)['column'], 'b')
        dt.add('Mine', hourly_csv(3000))  # the same file again is fine
        with self.assertRaisesRegex(dt.DatasetError, '換一個名稱'):
            dt.add('Mine', hourly_csv(3001))  # other data under a name the results already use
        dt.remove('Mine')
        self.assertNotIn('Mine', runs.meta()['datasets'])
        with self.assertRaisesRegex(dt.DatasetError, '換一個名稱'):
            dt.add('Mine', hourly_csv(3001))  # not even after deleting it
        dt.add('Mine', hourly_csv(3000))
        self.assertTrue(runs.meta()['datasets']['Mine']['available'])

    def test_upload_rejects(self):
        dt = runs.dataset_table
        for name, text, msg in [('ETTh1', hourly_csv(), '內建'), ('1x', hourly_csv(), '英文字母'), ('a/b', hourly_csv(), '英文字母'),
                                ('X', 'time,a\n1,2\n', 'date'), ('X', hourly_csv().replace(',0.', ',abc', 1), '不是數值'),
                                ('X', 'date,a\n2020-01-02,1\n2020-01-01,2\n', '遞增'), ('X', hourly_csv(20), '太短'),
                                ('X', 'date,a\nnot a date,1\n2020-01-01,2\n', 'date'), ('X', '', '空')]:
            with self.assertRaisesRegex(dt.DatasetError, msg, msg=name):
                dt.add(name, text)
        self.assertEqual(dt.user(), {})

    def test_short_data_horizons_sorted(self):
        e = runs.dataset_table.add('Short', hourly_csv(400))
        self.assertEqual(e['pred_lens'], sorted(e['pred_lens']))

    def test_bom_odd_target_and_concurrent_uploads(self):
        import threading
        sys.path.insert(0, ROOT)
        from run import build_parser
        dt = runs.dataset_table
        text = hourly_csv(1500, cols=('a', '-x'))
        e = dt.add('Bom', '\ufeff' + text)  # Excel's byte-order mark
        self.assertEqual(e['target'], '-x')
        argv = runs.build_runs(runs.normalize(cfg(ds__data='Bom', ds__pred=[96], tr__seeds='1')))[0]['argv']
        self.assertEqual(build_parser().parse_args(argv[2:]).target, '-x')  # not mistaken for an option
        with open(os.path.join(self.tmp.name, 'Bom.csv'), encoding='utf-8') as f:
            self.assertTrue(f.read().startswith('date,'))
        errs = []

        def up(i):
            try:
                dt.add(f'Par{i}', hourly_csv(600 + i))
            except Exception as ex:  # noqa: BLE001
                errs.append(ex)
        ts = [threading.Thread(target=up, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errs, [])
        self.assertEqual(sorted(k for k in dt.user() if k.startswith('Par')), [f'Par{i}' for i in range(8)])

    def test_failed_launch_marks_the_run_failed(self):
        with tempfile.TemporaryDirectory() as d:
            s = Scheduler(d, root=os.path.join(d, 'missing'), fake=True, autostart=False)
            j = s.add_job('a', '', cfg(tr__seeds='1', ds__pred=[96]))
            s.step()
            self.assertEqual(j['runs'][0]['st'], 'fail')
            self.assertIn('could not start', j['runs'][0]['err'])
            self.assertFalse(s.busy)
            s.stop()

    def test_frequency_inference(self):
        self.assertEqual(runs.dataset_table.infer_freq(900), ('t', 96))
        self.assertEqual(runs.dataset_table.infer_freq(600), ('t', 144))
        self.assertEqual(runs.dataset_table.infer_freq(86400), ('d', 7))
        self.assertEqual(runs.dataset_table.infer_freq(7 * 86400), ('w', 52))
        self.assertEqual(runs.dataset_table.infer_freq(30 * 86400), ('m', 12))

    def test_baseline_job(self):
        with tempfile.TemporaryDirectory() as d:
            s = Scheduler(d, root=d, fake=True, fake_delay=0.02, autostart=False)
            j = s.add_baselines(['ETTh1', 'ILI'])
            self.assertEqual([r['argv'][-1] for r in j['runs']], ['ETTh1', 'ILI'])
            self.assertEqual(j['runs'][0]['argv'][1], 'scripts/baselines.py')
            with self.assertRaises(runs.ConfigError):
                s.add_baselines(['nope'])
            s.stop()


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.httpd, cls.sched = server.serve(port=0, state_dir=cls.tmp.name, fake=True, autostart=False)
        cls.base = f'http://127.0.0.1:{cls.httpd.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.sched.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def call(self, path, body=None, headers=None, ctype='application/json'):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        if data is not None and ctype:
            req.add_header('Content-Type', ctype)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read() or b'{}') if 'json' in r.headers['Content-Type'] else r.read()
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b'{}')

    def test_page_and_meta(self):
        code, page = self.call('/')
        self.assertEqual(code, 200)
        self.assertIn(b'<title>', page)
        code, meta = self.call('/api/meta')
        self.assertTrue(meta['live'] and meta['fake'])
        self.assertIn('ETTh1', meta['datasets'])

    def test_preview_and_jobs(self):
        code, pv = self.call('/api/preview', {'cfg': CFG})
        self.assertEqual(code, 200)
        self.assertEqual(len(pv['runs']), 4)
        self.assertTrue(pv['runs'][0]['cmd'].startswith('python -u run.py'))
        code, err = self.call('/api/preview', {'cfg': cfg(tools=1)})
        self.assertEqual(code, 400)
        self.assertIn('形狀工具', err['error'])
        code, err = self.call('/api/preview', {'cfg': cfg(graph=line(bb(), 'denorm'))})
        self.assertEqual(code, 400)
        self.assertIn('反正規化', err['error'])
        code, pv = self.call('/api/preview', {'cfg': cfg(graph=split(models=('DLinear', 'TSMixer')))})
        self.assertIn('--model Graph --graph_spec', pv['runs'][0]['cmd'])
        code, gj = self.call('/api/jobs', {'name': 'g', 'graph': '{}', 'cfg': cfg(graph=split(models=('DLinear', 'TSMixer')))})
        self.assertEqual(code, 201)
        self.assertEqual(len(os.listdir(os.path.join(self.tmp.name, 'graphs'))), 1)
        self.call(f'/api/jobs/{gj["id"]}/delete', {})
        code, job = self.call('/api/jobs', {'name': 'x', 'graph': '{}', 'cfg': CFG})
        self.assertEqual(code, 201)
        code, st = self.call('/api/state')
        self.assertIn(job['id'], [j['id'] for j in st['jobs']])
        self.assertNotIn('argv', st['jobs'][0]['runs'][0])
        self.assertEqual(self.call(f'/api/jobs/{job["id"]}/pause', {})[0], 200)
        self.assertTrue(self.sched.find(job['id'])['paused'])
        self.assertEqual(self.call('/api/jobs/ffffffff/pause', {})[0], 404)
        self.assertNotIn('paused', self.call('/api/state')[1])  # no global pause any more
        self.assertEqual(self.call('/api/scheduler', {'paused': True})[0], 404)
        self.assertEqual(self.call(f'/api/jobs/{job["id"]}/delete', {})[0], 200)

    def test_dataset_upload_and_baselines(self):
        saved, runs.dataset_table.USER_DIR = runs.dataset_table.USER_DIR, os.path.join(self.tmp.name, 'user')
        try:
            code, e = self.call('/api/datasets', {'name': 'Up', 'csv': hourly_csv(3000)})
            self.assertEqual(code, 201)
            self.assertEqual(e['channels'], 3)
            self.assertIn('Up', self.call('/api/meta')[1]['datasets'])
            code, err = self.call('/api/datasets', {'name': '../x', 'csv': hourly_csv()})
            self.assertEqual(code, 400)
            code, j = self.call('/api/baselines', {'datasets': ['Up']})
            self.assertEqual((code, j['runs']), (201, 1))
            self.assertEqual(self.call('/api/baselines', {'datasets': 'Up'})[0], 400)
            code, t = self.call('/api/traits?ds=Up')
            self.assertEqual((code, t['period'], t['channels']), (200, 24, 3))
            self.assertTrue(os.listdir(os.path.join(self.tmp.name, 'traits')))  # cached
            self.assertEqual(self.call('/api/traits?ds=Nope')[0], 404)
            self.call(f'/api/jobs/{j["id"]}/delete', {})
            self.assertEqual(self.call('/api/datasets/Up/delete', {})[0], 200)
            code, sl = self.call('/api/slots', {'gpus': [0, 1], 'per_gpu': 2})
            self.assertEqual((code, sl['names']), (200, ['GPU 0', 'GPU 0', 'GPU 1', 'GPU 1']))
            self.assertEqual(self.call('/api/state')[1]['slots']['per_gpu'], 2)
            self.assertEqual(self.call('/api/slots', {'gpus': 'all', 'per_gpu': 1})[0], 400)
            self.assertEqual(self.call('/api/slots', {'gpus': [], 'per_gpu': 1})[0], 200)
            self.assertEqual(self.call('/api/datasets/Up/delete', {})[0], 404)
        finally:
            runs.dataset_table.USER_DIR = saved

    def test_request_guards(self):
        self.assertEqual(self.call('/api/jobs', {'cfg': CFG}, ctype='text/plain')[0], 400)  # no cross-site form posts
        self.assertEqual(self.call('/api/jobs', [1, 2])[0], 400)  # not an object
        self.assertEqual(self.call('/api/slots', ['x'])[0], 400)
        self.assertEqual(self.call('/api/slots', {'gpus': [], 'per_gpu': None})[0], 400)
        self.assertEqual(self.call('/api/meta', headers={'Host': 'evil.example'})[0], 403)
        self.assertEqual(self.call('/api/forecast?job=zz&run=0')[0], 404)
        self.assertEqual(self.call('/nope')[0], 404)


if __name__ == '__main__':
    unittest.main()

"""Experiment scheduler for the GUI: run.py processes in job order, one per slot.

Slots: `per_gpu` processes on each GPU in `gpus` (each pinned with CUDA_VISIBLE_DEVICES, so run.py sees
its card as cuda:0), or `per_gpu` CPU processes when `gpus` is empty. Defaults: every visible GPU, one run each.
State lives in <state_dir>/jobs.json so a restart keeps the queue and the slot setting; a run that was
in progress when the server stopped goes back to waiting (TSLib cannot resume a run).
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

from runs import (EPOCH_RE, ITER_RE, METRIC_RE, PROB_RE, ROOT, SETTING_RE, baseline_runs, build_runs, finished, lookup, normalize,
                  write_spec)

POSIX = os.name == 'posix'
FAKE_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_run.py')


class Scheduler:
    def __init__(self, state_dir, root=ROOT, no_gpu=False, fake=False, fake_delay=0.3, autostart=True, gpus=None,
                 per_gpu=None, default_gpus=()):
        self.root, self.no_gpu, self.fake, self.fake_delay = root, no_gpu, fake, fake_delay
        self.state_dir = state_dir
        self.log_dir = os.path.join(state_dir, 'logs')
        self.graph_dir = os.path.join(state_dir, 'graphs')  # specs for models/Graph.py
        os.makedirs(self.log_dir, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = []
        self.active = {}                 # slot index -> (process, job, run)
        self.gpus, self.per_gpu = [] if no_gpu else list(default_gpus), 1   # used when nothing is saved
        self._stop = threading.Event()
        self._load()
        if gpus is not None or per_gpu is not None:  # command line wins over the saved setting
            self.set_slots(self.gpus if gpus is None else gpus, per_gpu or self.per_gpu, save=False)
        self.thread = None
        if autostart:
            self.start()

    # ---------- persistence ----------
    @property
    def _state_file(self):
        return os.path.join(self.state_dir, 'jobs.json')

    def _load(self):
        if not os.path.exists(self._state_file):
            return
        with open(self._state_file, encoding='utf-8') as f:
            d = json.load(f)
        self.jobs = d.get('jobs', [])
        sl = d.get('slots')
        if sl:
            self.gpus = [] if self.no_gpu else [int(g) for g in sl.get('gpus', [])]
            self.per_gpu = int(sl.get('per_gpu', 1))
        for j in self.jobs:
            for r in j['runs']:
                if r['st'] == 'run':
                    self._reset(r)

    def _save(self):
        tmp = self._state_file + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'jobs': self.jobs, 'slots': {'gpus': self.gpus, 'per_gpu': self.per_gpu}}, f, ensure_ascii=False)
        os.replace(tmp, self._state_file)

    # ---------- queries ----------
    def snapshot(self):
        with self.lock:
            jobs = [{**j, 'runs': [{k: v for k, v in r.items() if k not in ('argv', 'token')} for r in j['runs']]}
                    for j in self.jobs]
            cur = [{'job': j['id'], 'run': j['runs'].index(r), 'slot': self.slot_name(i)}
                   for i, (_, j, r) in sorted(self.active.items())]
            return {'jobs': jobs, 'current': cur,
                    'slots': {'gpus': self.gpus, 'per_gpu': self.per_gpu, 'names': [self.slot_name(i) for i in range(len(self.slots))]}}

    # ---------- slots ----------
    @property
    def slots(self):
        """Device of each slot: a GPU index, or None for CPU."""
        return [g for g in self.gpus for _ in range(self.per_gpu)] if self.gpus else [None] * self.per_gpu

    def slot_name(self, i):
        sl = self.slots
        dev = sl[i] if i < len(sl) else 'old'  # a slot removed while its run goes on
        return f'CPU #{i + 1}' if dev is None else f'GPU {dev}' if dev != 'old' else f'#{i + 1}'

    def set_slots(self, gpus, per_gpu, save=True):
        """Change the slots. Runs already going keep running; new runs start only in the new slots."""
        if not isinstance(gpus, (list, tuple)) or len(gpus) > 64:
            raise ValueError('gpus 要是 GPU 編號的清單')
        gpus = [int(g) for g in gpus]
        if any(g < 0 or g > 255 for g in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError('GPU 編號要是 0…255、不重複')
        if gpus and self.no_gpu:
            raise ValueError('伺服器以 CPU 模式執行（--no_gpu 或沒有 CUDA），不能指定 GPU')
        per_gpu = int(per_gpu)
        if not 1 <= per_gpu <= 16:
            raise ValueError('每張卡的同時 run 數要在 1…16')
        with self.lock:
            self.gpus, self.per_gpu = gpus, per_gpu
            if save:
                self._save()

    def find(self, job_id):
        for j in self.jobs:
            if j['id'] == job_id:
                return j
        raise KeyError(job_id)

    def log_path(self, run):
        return os.path.join(self.log_dir, run['mid'] + '.log')

    # ---------- commands ----------
    def add_job(self, name, graph, cfg):
        n = normalize(cfg)
        if n['variant'] == 'graph':
            write_spec(n, self.graph_dir)
        runs = build_runs(n, self.no_gpu, self.graph_dir)
        done = finished(self.root)
        for r in runs:
            r.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='', crps=None, cov=None)
            hit = lookup(r['mid'], done)
            if hit:
                r.update(st='done', setting=hit[0], mse=round(hit[1][0], 4), mae=round(hit[1][1], 4))
        job = {'id': uuid.uuid4().hex[:8], 'name': str(name or '')[:80] or f'{n["ds"]} · {n["backbone"]} · {n["variant"]}',
               'g': graph if isinstance(graph, str) and len(graph) < 500_000 else '',
               'ds': n['ds'], 'seq': n['seq_len'], 'bb': n['backbone'], 'variant': n['variant'],
               'epochs': n['epochs'], 'paused': False, 'runs': runs, 'added': time.time()}
        with self.lock:
            self.jobs.append(job)
            self._save()
        return job

    def add_baselines(self, names):
        """A job that scores Naive / SNaive / Mean (scripts/baselines.py) on each dataset; no training."""
        runs = baseline_runs(names, self.no_gpu)
        for r in runs:
            r.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='', crps=None, cov=None)
        job = {'id': uuid.uuid4().hex[:8], 'name': '基準：' + '、'.join(names)[:70], 'g': '', 'ds': names[0], 'seq': 0,
               'bb': 'Naive/SNaive/Mean', 'variant': 'baseline', 'epochs': 1, 'paused': False, 'runs': runs,
               'added': time.time()}
        with self.lock:
            self.jobs.append(job)
            self._save()
        return job

    def pause_job(self, job_id, paused=True):
        with self.lock:
            j = self.find(job_id)
            j['paused'] = bool(paused)
            if paused:
                self._kill_job(j)
            self._save()

    def delete_job(self, job_id):
        with self.lock:
            j = self.find(job_id)
            self._kill_job(j)
            self.jobs.remove(j)
            self._save()

    def move_job(self, job_id, to):
        with self.lock:
            j = self.find(job_id)
            self.jobs.remove(j)
            self.jobs.insert(max(0, min(int(to), len(self.jobs))), j)
            self._save()

    def retry_job(self, job_id):
        with self.lock:
            for r in self.find(job_id)['runs']:
                if r['st'] == 'fail':
                    self._reset(r)
            self._save()

    # ---------- worker ----------
    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()
        with self.lock:
            for i in list(self.active):
                self._kill(i)
            self._save()

    def _loop(self):
        while not self._stop.is_set():
            self.step()
            self._stop.wait(0.5)

    def step(self):
        """Start waiting runs in free slots. Returns how many were started."""
        started = 0
        with self.lock:
            for i, dev in enumerate(self.slots):
                if i in self.active:
                    continue
                nxt = self._next()
                if not nxt:
                    break
                self._launch(*nxt, slot=i, device=dev)
                started += 1
        return started

    @property
    def busy(self):
        return bool(self.active)

    def _next(self):
        # the same model_id queued twice must not run at once: both would write one checkpoint / results folder
        busy = {r['mid'] for _, _, r in self.active.values()}
        for j in self.jobs:
            if j['paused']:
                continue
            for r in j['runs']:
                if r['st'] == 'wait' and r['mid'] not in busy:
                    return j, r
        return None

    def _launch(self, job, run, slot=0, device=None):
        if self.fake:
            cmd = [sys.executable, '-u', FAKE_RUN, '--model_id', run['mid'], '--epochs', str(job['epochs']),
                   '--delay', str(self.fake_delay)] + (['--prob'] if '--prob_head' in run['argv'] else [])
        else:
            cmd = [sys.executable] + run['argv']
        self._reset(run)
        token = uuid.uuid4().hex
        run.update(st='run', token=token, slot=self.slot_name(slot))
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if device is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(device)
        log = open(self.log_path(run), 'w', encoding='utf-8')
        log.write('$ ' + ' '.join(cmd[1:]) + '\n')
        try:
            proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1, start_new_session=POSIX)
        except OSError as e:  # otherwise the run would stay 'run' with no process behind it
            log.write(f'could not start: {e}\n')
            log.close()
            run.update(st='fail', err=f'could not start: {e}', token=None)
            self._save()
            return
        self.active[slot] = (proc, job, run)
        threading.Thread(target=self._read, args=(proc, run, token, log, slot), daemon=True).start()
        self._save()

    def _read(self, proc, run, token, log, slot=0):
        # `token` ties this reader to one launch: once the run is stopped (and maybe relaunched),
        # output of the old process must not touch it.
        tail = []
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail = (tail + [line.rstrip()])[-20:]
            with self.lock:
                if run.get('token') == token:
                    self._parse(run, line)
        code = proc.wait()
        log.close()
        with self.lock:
            if self.active.get(slot, (None,))[0] is proc:
                del self.active[slot]
            if run.get('token') != token:
                return
            run['token'] = None
            if code == 0:
                run['st'] = 'done'
                if run['setting'] is None:
                    hit = lookup(run['mid'], finished(self.root))
                    if hit:
                        run['setting'] = hit[0]
            else:
                run['st'], run['err'] = 'fail', f'exit {code}\n' + '\n'.join(tail)
            self._save()

    @staticmethod
    def _parse(run, line):
        m = EPOCH_RE.search(line)
        if m:
            run['ep'] = int(m[1])
            run['tl'].append(float(m[2]))
            run['vl'].append(float(m[3]))
            return
        m = ITER_RE.search(line)
        if m:
            run['it'] = int(m[1])
            return
        m = SETTING_RE.search(line)
        if m:
            run['setting'] = m[1]
            return
        m = METRIC_RE.search(line)
        if m:
            run['mse'], run['mae'] = round(float(m[1]), 4), round(float(m[2]), 4)
            p = PROB_RE.search(line)
            if p:
                run['crps'], run['cov'] = round(float(p[1]), 4), {'nominal': int(p[2]), 'value': round(float(p[3]), 3)}

    @staticmethod
    def _reset(run):
        run.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='', token=None, slot=None,
                   crps=None, cov=None)

    @staticmethod
    def _signal(proc, sig):
        try:
            if POSIX:
                os.killpg(proc.pid, sig)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass

    def _kill(self, slot):
        """Stop the run in `slot`; it goes back to waiting and restarts from scratch later."""
        proc, _, run = self.active.pop(slot)
        self._signal(proc, signal.SIGTERM)
        self._reset(run)
        threading.Thread(target=self._reap, args=(proc,), daemon=True).start()

    def _kill_job(self, job):
        for i, (_, j, _) in list(self.active.items()):
            if j is job:
                self._kill(i)

    @staticmethod
    def _reap(proc):
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
